"""Motor de execução: um Engine por exchange, cada um em sua thread."""
from __future__ import annotations

import logging
import signal
import threading
import time
from pathlib import Path

from .config import Config
from .exchange import BaseExchange, build_exchange, tf_seconds
from .notify import Notifier
from .risk import RiskManager, utc_day
from .store import Position, Store
from .strategy import EntrySignal, TrendStrategy

log = logging.getLogger("kaelisbot.engine")


class Engine:
    def __init__(self, name: str, cfg: Config, ex: BaseExchange, store: Store, notifier: Notifier | None = None):
        self.name, self.cfg, self.ex, self.store = name, cfg, ex, store
        self.xcfg = cfg.exchanges[name]
        self.notify = notifier or Notifier()
        self.strategy = TrendStrategy(cfg.strategy)
        self.risk = RiskManager(cfg.risk, cfg.costs)
        self.tf = cfg.strategy.timeframe
        self.halt_file = cfg.data_path / f"HALT.{name}"
        self._sell_fail: dict[str, int] = {}
        self._last_snapshot = 0.0
        self._last_reason = ""
        self._started = False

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
        self._reconcile()
        self._started = True
        self.notify.send(f"{self.name} iniciado ({self.cfg.mode}) | pares: {', '.join(self.xcfg.symbols)}")

    def _reconcile(self) -> None:
        """Confere posições gravadas com o saldo real (ex.: você vendeu manualmente)."""
        for sym, pos in self.store.positions().items():
            have = self.ex.free_base(sym)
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

    def _manage_open(self, now: float) -> dict[str, float]:
        prices: dict[str, float] = {}
        for sym, pos in self.store.positions().items():
            try:
                tk = self.ex.ticker(sym)
            except Exception as e:  # noqa: BLE001
                log.warning("%s %s: sem preço (%s)", self.name, sym, type(e).__name__)
                continue
            prices[sym] = tk.last
            pos.highest = max(pos.highest, tk.last)
            pos.stop = self.strategy.trail(pos.stop, pos.highest, pos.atr)
            self.store.save_position(pos)
            if tk.bid <= pos.stop:
                self._close(sym, "stop")
        return prices

    def _analyze(self, sym: str, now: float, allow_entries: bool) -> None:
        tfs = tf_seconds(self.tf)
        expected_ms = (int(now // tfs) * tfs - tfs) * 1000  # início do último candle fechado
        if (self.store.get(f"last_candle:{sym}") or 0) >= expected_ms:
            return
        df = self.ex.closed_candles(sym, self.tf, limit=300)
        if df.empty or len(df) < self.strategy.warmup:
            log.warning("%s %s: histórico insuficiente (%d)", self.name, sym, len(df))
            return
        last_ts = int(df["ts"].iloc[-1])
        if last_ts <= (self.store.get(f"last_candle:{sym}") or 0):
            return
        self.store.set(f"last_candle:{sym}", last_ts)

        row = self.strategy.prepare(df).iloc[-1]
        pos = self.store.positions().get(sym)
        if pos:
            pos.atr = float(row["atr"])
            pos.highest = max(pos.highest, float(row["high"]))
            pos.stop = self.strategy.trail(pos.stop, pos.highest, pos.atr)
            self.store.save_position(pos)
            if self.strategy.trend_lost(row):
                self._close(sym, "trend_lost")
        elif allow_entries:
            sig = self.strategy.entry(row)
            if sig:
                self._enter(sym, float(row["close"]), sig, now)

    # ---------- ordens ----------
    def _enter(self, sym: str, signal_close: float, sig: EntrySignal, now: float) -> None:
        r = self.cfg.risk
        positions = self.store.positions()
        if len(positions) >= r.max_open_positions:
            return
        if now - self.store.last_loss_ts(sym) < r.cooldown_minutes * 60:
            log.info("%s %s: em cooldown pós-perda", self.name, sym)
            return
        tk = self.ex.ticker(sym)
        spread = (tk.ask - tk.bid) / tk.ask * 100 if tk.ask else 99
        if spread > r.max_spread_pct:
            log.info("%s %s: spread %.3f%% alto; ignorando sinal", self.name, sym, spread)
            return
        if tk.ask > signal_close * (1 + r.max_chase_pct / 100):
            log.info("%s %s: preço já fugiu do sinal; ignorando", self.name, sym)
            return
        stop = tk.ask - self.cfg.strategy.atr_stop_mult * sig.atr
        equity = self.equity({s: self.ex.ticker(s).last for s in positions})
        amount, why = self.risk.position_size(equity, self.available(), tk.ask, stop)
        amount = self.ex.round_amount(sym, amount) if amount > 0 else 0.0
        if amount <= 0 or amount < self.ex.min_amount(sym) or amount * tk.ask < self.ex.min_cost(sym) * 1.02:
            log.info("%s %s: ordem inviável (%s, qtd=%s)", self.name, sym, why, amount)
            return
        try:
            fill = self.ex.buy(sym, amount, tk.ask)
        except Exception as e:  # noqa: BLE001
            log.error("%s %s: compra falhou: %s", self.name, sym, e)
            self.notify.send(f"⚠️ {self.name} {sym}: compra falhou ({type(e).__name__})")
            return
        pos = Position(sym, fill.amount, fill.price, fill.quote, stop, max(fill.price, tk.last), sig.atr, now)
        self.store.save_position(pos)  # persiste ANTES de qualquer outra coisa
        self.store.add_trade(now, sym, "buy", fill.amount, fill.price, fill.fee_quote, 0.0, sig.reason)
        self.notify.send(f"🟢 COMPRA {self.name} {sym} qtd={fill.amount:.6g} @ {fill.price:.6g} stop={stop:.6g} ({sig.reason})")

    def _close(self, sym: str, reason: str) -> None:
        pos = self.store.positions().get(sym)
        if not pos:
            return
        now = time.time()
        tk = self.ex.ticker(sym)
        if pos.amount < self.ex.min_amount(sym) or pos.amount * tk.bid < self.ex.min_cost(sym):
            pnl = pos.amount * tk.bid - pos.entry_cost
            self.store.add_trade(now, sym, "sell", pos.amount, tk.bid, 0.0, pnl, "dust_writeoff")
            self.store.delete_position(sym)
            self.notify.send(f"⚠️ {sym}: posição abaixo do mínimo da exchange; baixada contabilmente")
            return
        try:
            fill = self.ex.sell(sym, pos.amount)
        except Exception as e:  # noqa: BLE001
            n = self._sell_fail[sym] = self._sell_fail.get(sym, 0) + 1
            log.error("%s %s: VENDA falhou (%d): %s", self.name, sym, n, e)
            if n in (1, 3, 10):
                self.notify.send(f"🚨 {self.name} {sym}: VENDA falhou {n}x ({reason}): {e}")
            return
        self._sell_fail.pop(sym, None)
        ratio = min(1.0, fill.amount / pos.amount)
        pnl = (fill.quote - fill.fee_quote) - pos.entry_cost * ratio
        self.store.add_trade(now, sym, "sell", fill.amount, fill.price, fill.fee_quote, pnl, reason)
        if ratio < 0.999 and (pos.amount - fill.amount) * fill.price >= self.ex.min_cost(sym):
            pos.amount -= fill.amount
            pos.entry_cost *= 1 - ratio
            self.store.save_position(pos)
        else:
            self.store.delete_position(sym)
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
                    eng = Engine(name, cfg, build_exchange(name, cfg.exchanges[name], cfg.mode, cfg.costs, store), store, notifier)
                eng.tick()
                fails = 0
            except Exception as e:  # noqa: BLE001
                fails += 1
                log.exception("%s: erro no ciclo (%d seguidos): %s", name, fails, e)
                if fails in (5, 20):
                    notifier.send(f"🚨 {name}: {fails} falhas seguidas no ciclo: {type(e).__name__}: {e}")
                stop.wait(min(300, 2 ** min(fails, 8)))
            stop.wait(cfg.loop_seconds)

    threads = [threading.Thread(target=worker, args=(n,), name=n, daemon=True)
               for n, x in cfg.exchanges.items() if x.enabled]
    if not threads:
        raise RuntimeError("nenhuma exchange habilitada em config.yaml")
    log.info("Kaelisbot iniciado | modo=%s | exchanges=%s", cfg.mode, [t.name for t in threads])
    for t in threads:
        t.start()
    stop.wait()
    log.info("encerrando… (posições abertas permanecem salvas no estado)")
    for t in threads:
        t.join(timeout=15)
