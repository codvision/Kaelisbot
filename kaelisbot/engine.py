"""Motor de execução: um Engine por exchange, cada um em sua thread."""
from __future__ import annotations

import dataclasses
import logging
import os
import queue
import signal
import urllib.request
import threading
import time

from . import adaptive as ad
from . import indicators as ind
from .config import Config
from .exchange import BaseExchange, Fill, build_exchange, new_client_id, tf_seconds
from .control import TelegramControl
from .ml.runtime import MLRuntime
from .notify import Notifier
from .risk import RiskManager, utc_day
from .store import Position, Store
from .strategy import EntrySignal, build_strategies

log = logging.getLogger("kaelisbot.engine")


class Engine:
    def __init__(self, name: str, cfg: Config, ex: BaseExchange, store: Store, notifier: Notifier | None = None):
        self.name, self.cfg, self.ex, self.store = name, cfg, ex, store
        self.xcfg = cfg.exchanges[name]
        self.notify = notifier or Notifier()
        self.strategies = build_strategies(cfg)
        self.strategy = self.strategies.get("trend") or next(iter(self.strategies.values()))  # compat
        self.risk = RiskManager(cfg.risk, cfg.costs)
        self.tf = cfg.strategy.timeframe
        self.halt_file = cfg.data_path / f"HALT.{name}"
        self._sell_fail: dict[str, int] = {}
        self._last_snapshot = 0.0
        self._last_reason = ""
        self._started = False
        self._warned: dict[str, bool] = {}
        self._slip_alert = 0.0
        self._rets: dict = {}  # retornos recentes por par (correlação)
        self._ref_df = None
        self._ml: dict[str, MLRuntime] = {}
        self.commands: queue.Queue[str] = queue.Queue()  # comandos externos (Telegram), executados na thread do engine
        self.last_ok = time.time()

    # ---------- inicialização ----------
    def start(self) -> None:
        self.ex.load()
        bad = [s for s in self.xcfg.symbols if not self.ex.tradable(s)]
        if bad:
            raise RuntimeError(f"{self.name}: pares inexistentes/inativos: {bad}")
        if self.store.get("start_capital") is None:
            cap = min(self.xcfg.capital, self.ex.free_quote())
            if cap <= 0:
                raise RuntimeError(f"{self.name}: sem saldo {self.xcfg.quote} disponível")
            self.store.set("start_capital", cap)
            log.info("%s: capital do bot = %.2f %s", self.name, cap, self.xcfg.quote)
        self._sync_fees()
        self._resolve_intents()
        self._reconcile()
        self._started = True
        self.notify.send(f"{self.name} iniciado ({self.cfg.mode}) | pares: {', '.join(self.xcfg.symbols)}")

    def _sync_fees(self) -> None:
        """Usa a taxa REAL da conta se for maior que a configurada (sizing e relatórios ficam honestos)."""
        try:
            real = self.ex.fee_rate(self.xcfg.symbols[0])
        except Exception:  # noqa: BLE001
            real = None
        if real is not None and real * 100 > self.cfg.costs.fee_pct + 1e-9:
            log.warning("%s: taxa real %.3f%% > configurada %.3f%%; usando a real", self.name, real * 100, self.cfg.costs.fee_pct)
            self.risk = RiskManager(self.cfg.risk, dataclasses.replace(self.cfg.costs, fee_pct=real * 100))

    def _reconcile(self) -> None:
        """Confere posições gravadas com o saldo real (ex.: você vendeu manualmente)."""
        for sym, pos in self.store.positions().items():
            have = self.ex.held_base(sym)
            if have >= pos.amount * 0.97:
                continue
            px = self.ex.ticker(sym).last
            if have * px < max(self.ex.min_cost(sym), 1.0):
                self.store.delete_position(sym)
                self.notify.send(f"{sym}: posição não existe mais na exchange; removida do estado")
            else:
                pos.amount = have
                self.store.save_position(pos)
                self.notify.send(f"{sym}: quantidade ajustada ao saldo real ({have})")

    # ---------- contabilidade ----------
    def equity(self, prices: dict[str, float]) -> float:
        pos = self.store.positions()
        unreal = sum(p.amount * prices.get(s, p.entry_price) - p.entry_cost for s, p in pos.items())
        return float(self.store.get("start_capital")) + self.store.realized_pnl() + unreal

    def available(self) -> float:
        invested = sum(p.entry_cost for p in self.store.positions().values())
        budget = float(self.store.get("start_capital")) + self.store.realized_pnl() - invested
        return max(0.0, min(self.ex.free_quote(), budget))

    # ---------- ciclo ----------
    def tick(self, now: float | None = None) -> None:
        if not self._started:
            self.start()
        now = now or time.time()
        t_start = time.time()
        self._drain_commands()
        if self.store.get("halted"):
            self._manage_open(now)  # mesmo travado, posições abertas continuam protegidas
            return

        prices = self._manage_open(now)
        equity = self.equity(prices)

        if self.store.get("reset_peak") or self.store.get("peak") is None:
            self.store.set("peak", equity)
            self.store.delete("reset_peak")
        peak = max(float(self.store.get("peak")), equity)
        self.store.set("peak", peak)
        today = utc_day(now)
        if self.store.get("day") != today:
            self.store.set("day", today)
            self.store.set("day_equity", equity)
        verdict = self.risk.evaluate(equity, peak, float(self.store.get("day_equity")))

        if verdict.halt:
            self.store.set("halted", verdict.reason)
            self.notify.send(f"🛑 TRAVA DE SEGURANÇA {self.name}: {verdict.reason}. Use `kaelisbot resume` após revisar.")
            if self.cfg.risk.flatten_on_halt:
                for sym in list(self.store.positions()):
                    self._close(sym, "halt")
            return
        if not verdict.allow_entries and verdict.reason != self._last_reason:
            self.notify.send(f"⏸ {self.name}: entradas pausadas — {verdict.reason}")
        self._last_reason = verdict.reason
        allow = verdict.allow_entries and not self.halt_file.exists()

        for sym in self.xcfg.symbols:
            try:
                self._analyze(sym, now, allow)
            except Exception as e:  # noqa: BLE001
                log.exception("%s %s: erro na análise: %s", self.name, sym, e)

        if now - self._last_snapshot > 300:
            self.store.add_equity(now, equity)
            self._last_snapshot = now
        lat = self.store.get("tick_ms", [])[-199:]
        self.store.set("tick_ms", lat + [round((time.time() - t_start) * 1000)])
        self._daily(now, equity)

    def ml(self, strategy: str) -> MLRuntime:
        if strategy not in self._ml:
            self._ml[strategy] = MLRuntime(self.cfg, self.store, strategy)
        return self._ml[strategy]

    def _skip(self, sym: str, strategy: str, reason: str, level: int = logging.INFO, **detail) -> None:
        """Registra por que um sinal NÃO virou operação (trilha de auditoria + log)."""
        log.log(level, "%s %s: sinal descartado — %s", self.name, sym, reason)
        self.store.add_decision(time.time(), sym, strategy, "skip", reason, detail)

    def _daily(self, now: float, equity: float) -> None:
        from . import ops
        ops.daily_tasks(self, now)

    def _strat(self, pos: Position):
        return self.strategies.get(pos.strategy) or self.strategy

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                return
            if cmd in ("halt", "flatten"):
                self.halt_file.write_text(cmd)
            if cmd == "resume":
                self.halt_file.unlink(missing_ok=True)
                self.store.delete("halted")
                self.store.set("reset_peak", True)
            if cmd == "flatten":
                for sym in list(self.store.positions()):
                    self._close(sym, "flatten_manual")
            self.notify.send(f"{self.name}: comando '{cmd}' executado")

    def status_text(self) -> str:
        pos = self.store.positions()
        lines = [f"{self.name}: halted={self.store.get('halted') or ('HALT' if self.halt_file.exists() else 'não')} "
                 f"pnl={self.store.realized_pnl():+.2f} posições={len(pos)}"]
        lines += [f"  {s}: qtd={p.amount:.6g} entrada={p.entry_price:.6g} stop={p.stop:.6g}" for s, p in pos.items()]
        return "\n".join(lines)

    def _manage_open(self, now: float) -> dict[str, float]:
        prices: dict[str, float] = {}
        e = self.cfg.execution
        for sym, pos in self.store.positions().items():
            try:
                tk = self.ex.ticker(sym)
            except Exception as ex_:  # noqa: BLE001
                log.warning("%s %s: sem preço (%s)", self.name, sym, type(ex_).__name__)
                continue
            prices[sym] = tk.last
            pos.highest = max(pos.highest, tk.last)
            pos.stop = self._strat(pos).trail(pos.stop, pos.highest, pos.atr)
            self.store.save_position(pos)
            try:
                if e.native_stops and self._sync_native_stop(sym, pos, now):
                    continue  # stop nativo executou e a posição foi encerrada
            except Exception as ex_:  # noqa: BLE001
                log.error("%s %s: erro no stop nativo: %s", self.name, sym, ex_)
            # stop por software: é o único se não há ordem nativa; senão é "backstop" (gap / limite não executado)
            trigger = pos.stop * (1 - e.backstop_gap_pct / 100) if pos.stop_order_id else pos.stop
            if tk.bid <= trigger:
                self._close(sym, "stop" if not pos.stop_order_id else "stop_backstop")
        return prices

    def _sync_native_stop(self, sym: str, pos: Position, now: float) -> bool:
        """Mantém o stop na exchange alinhado ao stop do bot. True se o stop executou (posição fechada)."""
        e = self.cfg.execution
        if pos.stop_order_id:
            state, fill = self.ex.stop_status(sym, pos.stop_order_id)
            if state == "filled" and fill:
                self._record_exit(sym, pos, fill, "native_stop")
                return True
            if state == "gone":
                log.warning("%s %s: stop nativo sumiu; recriando", self.name, sym)
                pos.stop_order_id = ""
                self.store.save_position(pos)
        moved = pos.stop >= pos.stop_order_price * (1 + e.stop_min_step_pct / 100)
        if pos.stop_order_id and not (moved and now - pos.stop_order_ts >= e.stop_update_seconds):
            return False
        if pos.stop_order_id:  # trailing: cancela o antigo e cria o novo
            fill = self.ex.cancel_stop(sym, pos.stop_order_id)
            if fill:
                self._record_exit(sym, pos, fill, "native_stop")
                return True
            pos.stop_order_id = ""
            self.store.save_position(pos)
        if now - pos.stop_order_ts < 10:  # evita martelar a API se a criação estiver falhando
            return False
        pos.stop_order_ts = now
        try:
            pos.stop_order_id = self.ex.place_stop(sym, pos.amount, pos.stop)
            pos.stop_order_price = pos.stop
        except Exception as ex_:  # noqa: BLE001
            self.store.save_position(pos)
            log.error("%s %s: falha ao criar stop nativo: %s", self.name, sym, ex_)
            if not self._warned.get(sym):
                self._warned[sym] = True
                self.notify.send(f"⚠️ {self.name} {sym}: stop NATIVO não criado ({type(ex_).__name__}); só stop por software ativo")
            return False
        self._warned.pop(sym, None)
        self.store.save_position(pos)
        return False

    def _analyze(self, sym: str, now: float, allow_entries: bool) -> None:
        tfs = tf_seconds(self.tf)
        expected_ms = (int(now // tfs) * tfs - tfs) * 1000  # início do último candle fechado
        if (self.store.get(f"last_candle:{sym}") or 0) >= expected_ms:
            return
        df = self.ex.closed_candles(sym, self.tf, limit=300)
        warm = max(getattr(st, "warmup", 0) for st in self.strategies.values()) if self.strategies else 0
        if df.empty or len(df) < max(warm, self.strategy.warmup):
            log.warning("%s %s: histórico insuficiente (%d)", self.name, sym, len(df))
            return
        last_ts = int(df["ts"].iloc[-1])
        if last_ts <= (self.store.get(f"last_candle:{sym}") or 0):
            return
        self.store.set(f"last_candle:{sym}", last_ts)

        self._rets[sym] = ad.log_returns(df["close"].to_numpy())
        pos = self.store.positions().get(sym)
        if pos:
            st = self._strat(pos)
            row = st.prepare(df).iloc[-1]
            pos.atr = float(row["atr"])
            pos.highest = max(pos.highest, float(row["high"]))
            pos.stop = st.trail(pos.stop, pos.highest, pos.atr)
            self.store.save_position(pos)
            held = int((last_ts / 1000 + tf_seconds(self.tf) - pos.opened_at) // tf_seconds(self.tf))
            why = st.exit_reason(row, held)
            if why:
                self._close(sym, why)
        elif allow_entries and self._data_ok(df, sym):
            for st in self.strategies.values():
                if self.store.get(f"strategy_off:{st.name}"):
                    continue  # desligada pela revisão periódica de desempenho   # regimes disjuntos: normalmente só uma dispara
                row = st.prepare(df).iloc[-1]
                sig = st.entry(row)
                if sig:
                    self._enter(sym, float(row["close"]), sig, now, df)
                    break

    def _data_ok(self, df, sym: str) -> bool:
        """Barra entradas com dados suspeitos: buracos nos candles ou preço ao vivo muito longe do último fechamento."""
        step = tf_seconds(self.tf) * 1000
        tail = df["ts"].iloc[-60:]
        if not (tail.diff().dropna() == step).all():
            log.warning("%s %s: candles com buracos; sem novas entradas neste ciclo", self.name, sym)
            return False
        last, close = self.ex.ticker(sym).last, float(df["close"].iloc[-1])
        if close <= 0 or abs(last / close - 1) > 0.2:
            log.warning("%s %s: preço %.6g incoerente com candle %.6g; ignorando", self.name, sym, last, close)
            return False
        return True

    # ---------- ordens ----------
    def _risk_context(self, sym: str, df) -> tuple[float, str]:
        """(multiplicador de risco, motivo de bloqueio). Referência = BTC por padrão. Falha de dados => sem ajuste."""
        r = self.cfg.risk
        self._ref_df = None
        try:
            ref = df if r.reference_symbol == sym else self.ex.closed_candles(r.reference_symbol, self.tf, 300)
            self._ref_df = ref
            close = ref["close"]
            bpy = ad.bars_per_year(tf_seconds(self.tf))
            vol = float(ad.vol_series(close, ad.VOL_WIN, bpy).iloc[-1])
            vol_s = float(ad.vol_series(close, ad.VOL_SHORT, bpy).iloc[-1])
            ema_t = float(ind.ema(close, self.cfg.strategy.ema_trend).iloc[-1])
        except Exception as e:  # noqa: BLE001
            log.warning("%s: sem contexto de mercado (%s); risco sem ajuste", self.name, type(e).__name__)
            return 1.0, ""
        if ad.vol_spike(vol_s, vol, r):
            return 0.0, f"volatilidade explosiva ({vol_s:.0f}% vs {vol:.0f}%)"
        pnls = self.store.recent_pnls()
        mult = (ad.vol_mult(vol, r) * ad.regime_mult(float(close.iloc[-1]), ema_t, r)
                * ad.streak_mult(pnls, r) * ad.kelly_mult(pnls, r))
        return mult, ""

    def _cluster_risk(self, sym: str, equity: float) -> float:
        """Risco aberto (% do capital) das posições correlacionadas com `sym`."""
        r, me, total = self.cfg.risk, self._rets.get(sym), 0.0
        if me is None or equity <= 0:
            return 0.0
        for s2, p in self.store.positions().items():
            other = self._rets.get(s2)
            if other is not None and ad.corr(me, other) >= r.corr_threshold:
                total += max(0.0, (p.entry_price - p.stop) * p.amount) / equity * 100
        return total

    def _enter(self, sym: str, signal_close: float, sig: EntrySignal, now: float, df=None) -> None:
        r = self.cfg.risk
        positions = self.store.positions()
        if len(positions) >= r.max_open_positions:
            self._skip(sym, sig.strategy, f"máximo de {r.max_open_positions} posições abertas")
            return
        if now - self.store.last_loss_ts(sym) < r.cooldown_minutes * 60:
            self._skip(sym, sig.strategy, "cooldown pós-perda")
            return
        t0 = time.time()
        tk = self.ex.ticker(sym)
        if time.time() - t0 > r.max_api_latency_s:
            self._skip(sym, sig.strategy, f"API lenta ({time.time() - t0:.1f}s)", logging.WARNING)
            return
        spread = (tk.ask - tk.bid) / tk.ask * 100 if tk.ask else 99
        if spread > r.max_spread_pct:
            self._skip(sym, sig.strategy, f"spread {spread:.3f}% acima do limite", spread=spread)
            return
        if tk.ask > signal_close * (1 + r.max_chase_pct / 100):
            self._skip(sym, sig.strategy, "preço já fugiu do fechamento do sinal", ask=tk.ask, close=signal_close)
            return
        e = self.cfg.execution
        if tk.quote_volume and tk.quote_volume < e.min_24h_volume_quote:
            self._skip(sym, sig.strategy, f"liquidez baixa ({tk.quote_volume:.0f}/24h)")
            return
        stop = tk.ask - self.strategies[sig.strategy].stop_mult * sig.atr
        equity = self.equity({s: self.ex.ticker(s).last for s in positions})
        mult, block = self._risk_context(sym, df) if df is not None else (1.0, "")
        mult *= ad.strategy_weight(sig.strategy, self.store.recent_pnls(50, sig.strategy), self.cfg.risk)
        if block:
            self._skip(sym, sig.strategy, block)
            return
        ml_p = -1.0
        if self.cfg.ml.mode != "off" and df is not None and self._ref_df is not None:
            rt = self.ml(sig.strategy)
            if rt.available:
                bad = rt.check_health()
                if bad:
                    rt.disable(bad)
                    self.notify.send(f"🤖 ML ({sig.strategy}) desligado automaticamente: {bad}. Voltando só às regras.")
                mode = rt.effective_mode(now)
                if mode != "off":
                    p = rt.score(df, self._ref_df, now)
                    if p is not None:
                        ml_p = p
                        log.info("%s %s: ML[%s] p=%.2f (limiar %.2f)", self.name, sym, mode, p, rt.art["threshold"])
                        if mode == "active" and p < rt.art["threshold"]:
                            self.store.set("ml_skips", (self.store.get("ml_skips") or 0) + 1)
                            self._skip(sym, sig.strategy, f"ML barrou sinal fraco (p={p:.2f} < {rt.art['threshold']:.2f})", p=p)
                            return
        amount, why = self.risk.position_size(equity, self.available(), tk.ask, stop,
                                              invested=sum(p.entry_cost for p in positions.values()),
                                              risk_mult=mult, cluster_risk_pct=self._cluster_risk(sym, equity))
        if mult < 0.999:
            log.info("%s %s: risco reduzido x%.2f (volatilidade/regime/sequência/Kelly)", self.name, sym, mult)
        if tk.quote_volume and amount > 0:  # limita impacto de mercado
            amount = min(amount, tk.quote_volume * e.max_order_pct_of_volume / 100 / tk.ask)
        amount = self.ex.round_amount(sym, amount) if amount > 0 else 0.0
        if amount <= 0 or amount < self.ex.min_amount(sym) or amount * tk.ask < self.ex.min_cost(sym) * 1.02:
            self._skip(sym, sig.strategy, f"ordem inviável: {why}", amount=amount)
            return
        cid = new_client_id()
        cids = [cid]
        # grava a INTENÇÃO antes de enviar: se o processo cair, a reinicialização consulta a exchange pelos cids
        self.store.set(f"intent:{sym}", {"side": "buy", "cid": cid, "cids": cids, "ts": now, "stop": stop,
                                         "atr": sig.atr, "reason": sig.reason, "strategy": sig.strategy, "ml_p": ml_p})
        try:
            fill = self._execute_entry(sym, amount, tk, signal_close, cids, sym_intent=f"intent:{sym}")
        except Exception as ex_:  # noqa: BLE001
            log.error("%s %s: compra falhou/incerta: %s", self.name, sym, ex_)
            self._resolve_intents(only=sym)  # pode ter executado mesmo com erro de rede
            if not self.store.positions().get(sym):
                self.notify.send(f"⚠️ {self.name} {sym}: compra falhou ({type(ex_).__name__})")
            return
        if fill is None:
            self.store.delete(f"intent:{sym}")
            self._skip(sym, sig.strategy, "ordem limit não executou")
            return
        self._open_position(sym, fill, stop, sig.atr, sig.reason, now, ref=tk.ask, strategy=sig.strategy, ml_p=ml_p)
        self.store.delete(f"intent:{sym}")

    def _execute_entry(self, sym: str, amount: float, tk, signal_close: float, cids: list[str], sym_intent: str) -> Fill | None:
        """market: direto. limit: post-only no bid; se não executar, cai para mercado (se configurado e o preço não fugiu)."""
        e, r = self.cfg.execution, self.cfg.risk
        if e.entry_mode == "limit":
            fill = self.ex.limit_buy(sym, amount, tk.bid, e.entry_timeout_seconds, client_id=cids[0])
            if fill and fill.amount >= amount * 0.1 * (1 - self.cfg.costs.maker_fee_pct / 100):
                return fill  # execução (total ou parcial relevante) como maker
            if fill:  # fatia irrisória: mantém no contabilizado e segue ao fallback para o restante
                log.info("%s %s: limit preencheu só %.6g; tratando como não executada", self.name, sym, fill.amount)
            if not e.entry_fallback_market:
                return fill
            now_tk = self.ex.ticker(sym)
            if now_tk.ask > signal_close * (1 + r.max_chase_pct / 100):
                return fill
            cid2 = new_client_id()
            cids.append(cid2)
            it = self.store.get(sym_intent) or {}
            self.store.set(sym_intent, {**it, "cids": cids})
            m = self.ex.buy(sym, amount, now_tk.ask, client_id=cid2)
            if fill:  # une as duas execuções
                tot = fill.amount + m.amount
                return Fill((fill.price * fill.amount + m.price * m.amount) / tot, tot, fill.quote + m.quote,
                            fill.fee_quote + m.fee_quote, m.order_id)
            return m
        return self.ex.buy(sym, amount, tk.ask, client_id=cids[0])

    def _track_slip(self, kind: str, ref: float, px: float) -> None:
        if ref > 0 and px > 0:
            bps = (px / ref - 1) * 1e4 if kind == "buy" else (ref / px - 1) * 1e4  # positivo = custo
            hist = self.store.get("slip", [])[-199:]
            hist = hist + [[time.time(), kind, round(bps, 2)]]
            self.store.set("slip", hist)
            vals = [h[2] for h in hist if h[1] == kind][-20:]
            limit = max(10.0, 2 * self.cfg.costs.slippage_pct * 100)  # 2x o assumido (bps)
            if len(vals) >= 10 and sum(vals) / len(vals) > limit and time.time() - self._slip_alert > 86400:
                self._slip_alert = time.time()
                self.notify.send(f"⚠️ {self.name}: slippage médio de {kind} {sum(vals)/len(vals):.1f} bps (> {limit:.0f} bps assumidos). Revise custos/liquidez.")

    def _open_position(self, sym: str, fill: Fill, stop: float, atr: float, reason: str, now: float, ref: float = 0.0, strategy: str = "trend", ml_p: float = -1.0) -> None:
        self._track_slip("buy", ref, fill.price)
        self.store.add_decision(now, sym, strategy, "enter", reason, {"price": fill.price, "amount": fill.amount, "stop": stop, "ml_p": ml_p})
        if fill.price - stop <= 0:
            stop = fill.price * (1 - self.cfg.risk.min_stop_pct / 100)
        pos = Position(sym, fill.amount, fill.price, fill.quote, stop, fill.price, atr, now, strategy, ml_p)
        self.store.save_position(pos)  # persiste ANTES de qualquer outra coisa
        self.store.add_trade(now, sym, "buy", fill.amount, fill.price, fill.fee_quote, 0.0, reason, strategy)
        self.notify.send(f"🟢 COMPRA {self.name} {sym} qtd={fill.amount:.6g} @ {fill.price:.6g} stop={stop:.6g} ({reason})")
        if self.cfg.execution.native_stops:
            try:
                self._sync_native_stop(sym, pos, now)
            except Exception as e:  # noqa: BLE001
                log.error("%s %s: stop nativo pós-compra falhou: %s", self.name, sym, e)

    @staticmethod
    def _merge(fills: list[Fill]) -> Fill | None:
        if not fills:
            return None
        tot = sum(f.amount for f in fills)
        px = sum(f.price * f.amount for f in fills) / tot if tot else fills[0].price
        return Fill(px, tot, sum(f.quote for f in fills), sum(f.fee_quote for f in fills), fills[-1].order_id)

    def _resolve_intents(self, only: str | None = None) -> None:
        """Fecha a brecha 'ordem enviada, estado não gravado': consulta a exchange pelo clientOrderId."""
        for sym in self.xcfg.symbols:
            if only and sym != only:
                continue
            it = self.store.get(f"intent:{sym}")
            if not it:
                continue
            fills = [f for st, f in (self.ex.find_order(sym, c) for c in it.get("cids") or [it["cid"]]) if st == "filled" and f]
            fill = self._merge(fills)
            state = "filled" if fill else "none"
            if state == "filled" and fill and it["side"] == "buy" and not self.store.positions().get(sym):
                log.warning("%s %s: compra recuperada pelo clientOrderId", self.name, sym)
                self._open_position(sym, fill, it["stop"], it["atr"], it["reason"] + " (recuperada)", it["ts"], strategy=it.get("strategy", "trend"), ml_p=it.get("ml_p", -1.0))
            elif state == "filled" and fill and it["side"] == "sell" and (pos := self.store.positions().get(sym)):
                log.warning("%s %s: venda recuperada pelo clientOrderId", self.name, sym)
                self._record_exit(sym, pos, fill, it["reason"])
            self.store.delete(f"intent:{sym}")

    def _close(self, sym: str, reason: str) -> None:
        pos = self.store.positions().get(sym)
        if not pos:
            return
        now = time.time()
        tk = self.ex.ticker(sym)
        if pos.amount < self.ex.min_amount(sym) or pos.amount * tk.bid < self.ex.min_cost(sym):
            pnl = pos.amount * tk.bid - pos.entry_cost
            self.store.add_trade(now, sym, "sell", pos.amount, tk.bid, 0.0, pnl, "dust_writeoff", pos.strategy)
            self.store.delete_position(sym)
            self.notify.send(f"⚠️ {sym}: posição abaixo do mínimo da exchange; baixada contabilmente")
            return
        cid = new_client_id()
        try:
            if pos.stop_order_id:  # libera a quantidade travada pelo stop nativo (ou descobre que já executou)
                done = self.ex.cancel_stop(sym, pos.stop_order_id)
                pos.stop_order_id = ""
                self.store.save_position(pos)
                if done:
                    self._record_exit(sym, pos, done, "native_stop")
                    return
            self.store.set(f"intent:{sym}", {"side": "sell", "cid": cid, "ts": now, "reason": reason})
            fill = self.ex.sell(sym, pos.amount, client_id=cid)
        except Exception as e:  # noqa: BLE001
            n = self._sell_fail[sym] = self._sell_fail.get(sym, 0) + 1
            log.error("%s %s: VENDA falhou (%d): %s", self.name, sym, n, e)
            try:
                self._resolve_intents(only=sym)  # talvez tenha executado
            except Exception as e2:  # noqa: BLE001
                log.error("%s %s: não consegui resolver intenção: %s", self.name, sym, e2)
            if n in (1, 3, 10):
                self.notify.send(f"🚨 {self.name} {sym}: VENDA falhou {n}x ({reason}): {e}")
            return
        self._sell_fail.pop(sym, None)
        self.store.delete(f"intent:{sym}")
        self._track_slip("sell", tk.bid, fill.price)
        self._record_exit(sym, pos, fill, reason)

    def _record_exit(self, sym: str, pos: Position, fill: Fill, reason: str) -> None:
        """Contabiliza uma saída (inclusive parcial) e atualiza/remove a posição."""
        ratio = min(1.0, fill.amount / pos.amount) if pos.amount else 1.0
        pnl = (fill.quote - fill.fee_quote) - pos.entry_cost * ratio
        self.store.add_trade(time.time(), sym, "sell", fill.amount, fill.price, fill.fee_quote, pnl, reason, pos.strategy)
        self.store.add_decision(time.time(), sym, pos.strategy, "exit", reason, {"price": fill.price, "pnl": round(pnl, 4)})
        remaining = pos.amount - fill.amount
        if ratio < 0.999 and remaining * fill.price >= self.ex.min_cost(sym):
            pos.amount, pos.entry_cost = remaining, pos.entry_cost * (1 - ratio)
            pos.stop_order_id, pos.stop_order_price = "", 0.0  # quantidade mudou: recriar o stop
            self.store.save_position(pos)
        else:
            self.store.delete_position(sym)
            if pos.ml_p >= 0:
                self.ml(pos.strategy).record_outcome(pos.ml_p, pnl > 0)
        icon = "✅" if pnl >= 0 else "🔻"
        self.notify.send(f"{icon} VENDA {self.name} {sym} @ {fill.price:.6g} pnl={pnl:+.2f} {self.xcfg.quote} ({reason})")


def run_forever(cfg: Config) -> None:
    notifier = Notifier()
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())

    def worker(name: str) -> None:
        store = Store(cfg.data_path / f"{name}.sqlite")
        fails = 0
        eng: Engine | None = None
        while not stop.is_set():
            try:
                if eng is None:
                    eng = Engine(name, cfg, build_exchange(name, cfg.exchanges[name], cfg.mode, cfg.costs, store, cfg.execution), store, notifier)
                eng.tick()
                eng.last_ok = time.time()
                engines[name] = eng
                fails = 0
            except Exception as e:  # noqa: BLE001
                fails += 1
                log.exception("%s: erro no ciclo (%d seguidos): %s", name, fails, e)
                if fails in (5, 20):
                    notifier.send(f"🚨 {name}: {fails} falhas seguidas no ciclo: {type(e).__name__}: {e}")
                stop.wait(min(300, 2 ** min(fails, 8)))
            stop.wait(cfg.loop_seconds)

    engines: dict[str, Engine] = {}
    threads = [threading.Thread(target=worker, args=(n,), name=n, daemon=True)
               for n, x in cfg.exchanges.items() if x.enabled]
    if not threads:
        raise RuntimeError("nenhuma exchange habilitada em config.yaml")
    log.info("Kaelisbot iniciado | modo=%s | exchanges=%s", cfg.mode, [t.name for t in threads])
    for t in threads:
        t.start()
    ctl = TelegramControl(engines, stop)
    if ctl.enabled:
        ctl.start()
    hb = os.environ.get("HEARTBEAT_URL")  # ex.: healthchecks.io — avisa se o bot parar
    while not stop.wait(60):
        healthy = len(engines) == len(threads) and all(time.time() - e.last_ok < max(120, cfg.loop_seconds * 6) for e in engines.values())
        if hb and healthy:
            try:
                urllib.request.urlopen(hb, timeout=10).read()
            except Exception as e:  # noqa: BLE001
                log.warning("heartbeat falhou: %s", type(e).__name__)
    log.info("encerrando… (posições abertas permanecem salvas no estado)")
    for t in threads:
        t.join(timeout=15)
