"""Camada de exchange: LiveExchange (ccxt, dinheiro real) e PaperExchange (simulação com preços reais)."""
from __future__ import annotations

import logging
import math
import os
import time
import uuid
from dataclasses import dataclass

import ccxt
import pandas as pd

from .config import CostsCfg, ExchangeCfg, ExecutionCfg
from .store import Store

log = logging.getLogger("kaelisbot.exchange")

TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}
ENV_KEYS = {
    "binance": ("BINANCE_API_KEY", "BINANCE_API_SECRET", None),
    "okx": ("OKX_API_KEY", "OKX_API_SECRET", "OKX_API_PASSPHRASE"),
}


@dataclass
class Ticker:
    bid: float
    ask: float
    last: float
    quote_volume: float = 0.0  # volume 24h em quote (0 = desconhecido)


@dataclass
class Fill:
    price: float       # preço médio
    amount: float      # buy: base líquido recebido | sell: base vendido
    quote: float       # buy: quote bruto gasto | sell: quote bruto recebido
    fee_quote: float   # taxa total convertida em quote
    order_id: str = ""


def new_client_id() -> str:
    """ID alfanumérico (<=32) aceito por Binance e OKX; gravado ANTES de enviar a ordem."""
    return "kb" + uuid.uuid4().hex[:24]


def tf_seconds(tf: str) -> int:
    return TF_SECONDS[tf]


def to_df(rows: list[list[float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def public_client(name: str, testnet: bool = False):
    ex = getattr(ccxt, name)({"enableRateLimit": True, "options": {"defaultType": "spot"}})
    if testnet:
        ex.set_sandbox_mode(True)
    return ex


class BaseExchange:
    """Dados de mercado (públicos) + utilidades de mercado. Subclasses implementam saldo e ordens."""

    def __init__(self, name: str, cfg: ExchangeCfg, client):
        self.name, self.cfg, self.client = name, cfg, client
        self.quote = cfg.quote
        self._loaded = False

    def load(self) -> None:
        if not self._loaded:
            self._retry(self.client.load_markets)
            self._loaded = True

    @staticmethod
    def _retry(fn, *a, tries: int = 4, **kw):
        delay = 1.0
        for i in range(tries):
            try:
                return fn(*a, **kw)
            except (ccxt.NetworkError, ccxt.RateLimitExceeded, ccxt.ExchangeNotAvailable) as e:
                if i == tries - 1:
                    raise
                log.warning("erro transitório (%s); tentando de novo em %.0fs", type(e).__name__, delay)
                time.sleep(delay)
                delay *= 2

    def ohlcv(self, symbol: str, timeframe: str, limit: int = 300, since: int | None = None) -> pd.DataFrame:
        return to_df(self._retry(self.client.fetch_ohlcv, symbol, timeframe, since, limit))

    def closed_candles(self, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
        """Só candles já fechados (descarta o último, ainda em formação)."""
        df = self.ohlcv(symbol, timeframe, limit)
        cutoff = (time.time() - tf_seconds(timeframe)) * 1000
        return df[df["ts"] <= cutoff].reset_index(drop=True)

    def ticker(self, symbol: str) -> Ticker:
        t = self._retry(self.client.fetch_ticker, symbol)
        last = float(t["last"] or t.get("close") or 0)
        bid, ask = float(t.get("bid") or last), float(t.get("ask") or last)
        return Ticker(bid, ask, last, float(t.get("quoteVolume") or 0.0))

    def market(self, symbol: str) -> dict:
        self.load()
        return self.client.market(symbol)

    def base(self, symbol: str) -> str:
        return self.market(symbol)["base"]

    def round_amount(self, symbol: str, amount: float) -> float:
        """Trunca para a precisão do mercado (nunca arredonda para cima)."""
        self.load()
        return float(self.client.amount_to_precision(symbol, amount))

    def min_amount(self, symbol: str) -> float:
        return float((self.market(symbol)["limits"]["amount"] or {}).get("min") or 0.0)

    def min_cost(self, symbol: str) -> float:
        return float((self.market(symbol)["limits"]["cost"] or {}).get("min") or 0.0)

    def tradable(self, symbol: str) -> bool:
        self.load()
        m = self.client.markets.get(symbol)
        return bool(m and m.get("spot") and m.get("active") is not False)

    # a implementar
    def free_quote(self) -> float: raise NotImplementedError
    def free_base(self, symbol: str) -> float: raise NotImplementedError
    def held_base(self, symbol: str) -> float:
        """Base total (livre + travado em ordens, ex.: stop nativo)."""
        raise NotImplementedError
    def buy(self, symbol: str, amount: float, ref_price: float, client_id: str | None = None) -> Fill: raise NotImplementedError
    def sell(self, symbol: str, amount: float, client_id: str | None = None) -> Fill: raise NotImplementedError
    def limit_buy(self, symbol: str, amount: float, price: float, timeout: float, client_id: str | None = None) -> Fill | None:
        """Ordem passiva (post-only). Espera até `timeout`, cancela o que sobrar e devolve o preenchido (ou None)."""
        raise NotImplementedError
    def fee_rate(self, symbol: str) -> float | None:
        """Taxa taker real da conta (fração, ex.: 0.001), se disponível."""
        return None
    def find_order(self, symbol: str, client_id: str) -> tuple[str, Fill | None]:
        """Consulta ordem pelo clientOrderId -> ('filled', Fill) | ('none', None). Ordem aberta é cancelada."""
        raise NotImplementedError
    def place_stop(self, symbol: str, amount: float, stop_price: float) -> str: raise NotImplementedError
    def stop_status(self, symbol: str, order_id: str) -> tuple[str, Fill | None]:
        """('open'|'filled'|'gone', Fill|None)"""
        raise NotImplementedError
    def cancel_stop(self, symbol: str, order_id: str) -> Fill | None:
        """Cancela o stop. Se ele já tinha executado, devolve o Fill (e nada foi cancelado)."""
        raise NotImplementedError


class LiveExchange(BaseExchange):
    def __init__(self, name: str, cfg: ExchangeCfg, costs: CostsCfg, execution: ExecutionCfg | None = None, client=None):
        self.costs, self.execution = costs, execution or ExecutionCfg()
        if client is None:
            key_env, sec_env, pass_env = ENV_KEYS[name]
            key, sec = os.environ.get(key_env), os.environ.get(sec_env)
            if not key or not sec:
                raise RuntimeError(f"defina {key_env} e {sec_env} no ambiente (.env)")
            params = {"apiKey": key, "secret": sec, "enableRateLimit": True,
                      "options": {"defaultType": "spot", "adjustForTimeDifference": True}}
            if pass_env:
                pw = os.environ.get(pass_env)
                if not pw:
                    raise RuntimeError(f"defina {pass_env} no ambiente (.env)")
                params["password"] = pw
            client = getattr(ccxt, name)(params)
            if cfg.testnet:
                client.set_sandbox_mode(True)
        super().__init__(name, cfg, client)

    # ---- saldos ----
    def _balance(self) -> dict:
        return self._retry(self.client.fetch_balance)

    def free_quote(self) -> float:
        return float(self._balance()["free"].get(self.quote, 0.0) or 0.0)

    def free_base(self, symbol: str) -> float:
        return float(self._balance()["free"].get(self.base(symbol), 0.0) or 0.0)

    def held_base(self, symbol: str) -> float:
        return float(self._balance()["total"].get(self.base(symbol), 0.0) or 0.0)

    # ---- ordens ----
    def _create_params(self, client_id: str | None, extra: dict | None = None) -> dict:
        p = dict(extra or {})
        if client_id:
            p["clientOrderId"] = client_id
        if self.name == "okx":
            p.setdefault("tdMode", "cash")  # conta spot; o padrão do ccxt seria 'cross'
        return p

    def _await(self, order: dict, symbol: str) -> dict:
        """Garante ordem preenchida (ordens a mercado normalmente já retornam fechadas)."""
        for _ in range(10):
            if order.get("status") == "closed" and order.get("filled"):
                return order
            if order.get("status") in ("canceled", "expired", "rejected"):
                break
            time.sleep(0.5)
            order = self._retry(self.client.fetch_order, order["id"], symbol)
        if order.get("filled"):
            return order
        raise RuntimeError(f"ordem {order.get('id')} não preenchida: {order.get('status')}")

    def _fees(self, order: dict, base: str, filled: float) -> tuple[float, float]:
        """(taxa_em_base, taxa_em_quote). Se a exchange não informar, estima pelo fee_pct."""
        fees = order.get("fees") or ([order["fee"]] if order.get("fee") else [])
        fb = fq = 0.0
        known = False
        for f in fees:
            if not f or f.get("cost") is None:
                continue
            c, cur = abs(float(f["cost"])), f.get("currency")
            if cur == base:
                fb += c; known = True
            elif cur == self.quote:
                fq += c; known = True
        if not known:
            fb = filled * self.costs.fee_pct / 100  # estimativa conservadora
        return fb, fq

    def _to_fill(self, o: dict, symbol: str, side: str) -> Fill:
        filled = float(o["filled"])
        cost = float(o.get("cost") or filled * float(o.get("average") or o.get("price") or 0))
        price = float(o.get("average") or cost / filled)
        fb, fq = self._fees(o, self.base(symbol), filled)
        if side == "buy":
            # taxa em base já reduz 'amount'; taxa em quote soma ao gasto total
            return Fill(price, filled - fb, cost + fq, fb * price + fq, str(o["id"]))
        if fq == 0 and not (o.get("fees") or o.get("fee")):
            fq = cost * self.costs.fee_pct / 100
        return Fill(price, filled, cost, fq, str(o["id"]))

    def buy(self, symbol: str, amount: float, ref_price: float, client_id: str | None = None) -> Fill:
        cost = float(self.client.cost_to_precision(symbol, amount * ref_price))
        o = self._retry(self.client.create_market_buy_order_with_cost, symbol, cost,
                        self._create_params(client_id), tries=1)
        return self._to_fill(self._await(o, symbol), symbol, "buy")

    def sell(self, symbol: str, amount: float, client_id: str | None = None) -> Fill:
        amount = self.round_amount(symbol, min(amount, self.free_base(symbol)))
        if amount <= 0 or amount < self.min_amount(symbol):
            raise RuntimeError(f"quantidade vendável insuficiente em {symbol}: {amount}")
        o = self._retry(self.client.create_order, symbol, "market", "sell", amount, None,
                        self._create_params(client_id), tries=1)
        return self._to_fill(self._await(o, symbol), symbol, "sell")

    def limit_buy(self, symbol: str, amount: float, price: float, timeout: float, client_id: str | None = None) -> Fill | None:
        price = float(self.client.price_to_precision(symbol, price))
        try:
            o = self._retry(self.client.create_order, symbol, "limit", "buy", amount, price,
                            self._create_params(client_id, {"postOnly": True}), tries=1)
        except ccxt.InvalidOrder as e:  # post-only que cruzaria o book é rejeitado: tratar como "não executou"
            log.info("%s %s: limit post-only rejeitada (%s)", self.name, symbol, type(e).__name__)
            return None
        deadline = time.time() + timeout
        while o.get("status") == "open" and time.time() < deadline:
            time.sleep(min(1.0, max(0.05, deadline - time.time())))
            o = self._retry(self.client.fetch_order, o["id"], symbol)
        if o.get("status") == "open":
            try:
                self.client.cancel_order(o["id"], symbol)
            except (ccxt.OrderNotFound, ccxt.InvalidOrder):
                pass
            o = self._retry(self.client.fetch_order, o["id"], symbol)
        return self._to_fill(o, symbol, "buy") if o.get("filled") else None

    def fee_rate(self, symbol: str) -> float | None:
        try:
            f = self._retry(self.client.fetch_trading_fee, symbol)
            return float(f["taker"]) if f and f.get("taker") is not None else None
        except Exception:  # noqa: BLE001
            return None

    def find_order(self, symbol: str, client_id: str) -> tuple[str, Fill | None]:
        try:
            o = self._retry(self.client.fetch_order, None, symbol, {"clientOrderId": client_id})
            if o.get("status") == "open":  # nunca deixar ordem pendurada com estado incerto
                try:
                    self.client.cancel_order(o["id"], symbol)
                except (ccxt.OrderNotFound, ccxt.InvalidOrder):
                    pass
                o = self._retry(self.client.fetch_order, o["id"], symbol)
        except ccxt.OrderNotFound:
            return "none", None
        if o.get("filled"):
            side = o.get("side") or "buy"
            return "filled", self._to_fill(o, symbol, side)
        return "none", None

    # ---- stop nativo ----
    def place_stop(self, symbol: str, amount: float, stop_price: float) -> str:
        amount = self.round_amount(symbol, min(amount, self.free_base(symbol)))
        if amount <= 0 or amount < self.min_amount(symbol):
            raise RuntimeError(f"sem quantidade livre para stop em {symbol}")
        cid = new_client_id()
        trig = float(self.client.price_to_precision(symbol, stop_price))
        if self.name == "binance":
            lim = float(self.client.price_to_precision(symbol, stop_price * (1 - self.execution.stop_limit_buffer_pct / 100)))
            o = self._retry(self.client.create_order, symbol, "STOP_LOSS_LIMIT", "sell", amount, lim,
                            {"stopPrice": trig, "timeInForce": "GTC", "clientOrderId": cid}, tries=1)
        else:  # okx: ordem condicional (algo) a mercado
            o = self._retry(self.client.create_order, symbol, "market", "sell", amount, None,
                            self._create_params(cid, {"stopLossPrice": trig}), tries=1)
        return str(o["id"])

    def _stop_params(self) -> dict:
        return {"trigger": True} if self.name == "okx" else {}

    def _stop_fill(self, o: dict, symbol: str) -> Fill:
        real = (o.get("info") or {}).get("ordId") if self.name == "okx" else None
        if real:  # OKX: o fill verdadeiro está na ordem que o algo disparou
            try:
                return self._to_fill(self._retry(self.client.fetch_order, real, symbol), symbol, "sell")
            except Exception as e:  # noqa: BLE001
                log.warning("não consegui ler fill do stop OKX (%s); estimando", type(e).__name__)
        if o.get("filled"):
            return self._to_fill(o, symbol, "sell")
        amt = float(o.get("amount") or 0)
        px = float(o.get("stopLossPrice") or o.get("triggerPrice") or o.get("price") or 0)
        return Fill(px, amt, amt * px, amt * px * self.costs.fee_pct / 100, str(o.get("id")))

    def stop_status(self, symbol: str, order_id: str) -> tuple[str, Fill | None]:
        try:
            o = self._retry(self.client.fetch_order, order_id, symbol, self._stop_params())
        except ccxt.OrderNotFound:
            return "gone", None
        st = o.get("status")
        if st == "closed":
            return "filled", self._stop_fill(o, symbol)
        if st in ("canceled", "expired", "rejected"):
            return ("filled", self._stop_fill(o, symbol)) if o.get("filled") else ("gone", None)
        return "open", None

    def cancel_stop(self, symbol: str, order_id: str) -> Fill | None:
        try:
            self._retry(self.client.cancel_order, order_id, symbol, self._stop_params(), tries=2)
            return None
        except (ccxt.OrderNotFound, ccxt.InvalidOrder):
            state, fill = self.stop_status(symbol, order_id)  # já executou (ou sumiu)?
            return fill if state == "filled" else None


class PaperExchange(BaseExchange):
    """Simula execução com preços reais (ask/bid + slippage + taxa). Saldo, ordens e stops persistidos no Store."""

    def __init__(self, name: str, cfg: ExchangeCfg, costs: CostsCfg, store: Store, client=None):
        super().__init__(name, cfg, client or public_client(name, cfg.testnet))
        self.costs, self.store = costs, store
        if store.get("paper_quote") is None:
            store.set("paper_quote", cfg.capital)

    def free_quote(self) -> float:
        return float(self.store.get("paper_quote"))

    def free_base(self, symbol: str) -> float:
        return float(self.store.get(f"paper_base:{symbol}", 0.0))

    held_base = free_base

    def _remember(self, client_id: str | None, fill: Fill, side: str) -> None:
        if client_id:
            self.store.set(f"paper_order:{client_id}", {**fill.__dict__, "side": side})

    def buy(self, symbol: str, amount: float, ref_price: float, client_id: str | None = None) -> Fill:
        px = self.ticker(symbol).ask * (1 + self.costs.slippage_pct / 100)
        cost = amount * px
        if cost > self.free_quote():
            raise RuntimeError("saldo paper insuficiente")
        fee_base = amount * self.costs.fee_pct / 100
        self.store.set("paper_quote", self.free_quote() - cost)
        self.store.set(f"paper_base:{symbol}", self.free_base(symbol) + amount - fee_base)
        fill = Fill(px, amount - fee_base, cost, fee_base * px, f"paper-{time.time_ns()}")
        self._remember(client_id, fill, "buy")
        return fill

    def _do_sell(self, symbol: str, amount: float, px: float) -> Fill:
        gross = amount * px
        fee = gross * self.costs.fee_pct / 100
        self.store.set(f"paper_base:{symbol}", max(0.0, self.free_base(symbol) - amount))
        self.store.set("paper_quote", self.free_quote() + gross - fee)
        return Fill(px, amount, gross, fee, f"paper-{time.time_ns()}")

    def sell(self, symbol: str, amount: float, client_id: str | None = None) -> Fill:
        amount = self.round_amount(symbol, min(amount, self.free_base(symbol)))
        if amount <= 0:
            raise RuntimeError(f"sem saldo paper em {symbol}")
        fill = self._do_sell(symbol, amount, self.ticker(symbol).bid * (1 - self.costs.slippage_pct / 100))
        self._remember(client_id, fill, "sell")
        return fill

    def limit_buy(self, symbol: str, amount: float, price: float, timeout: float, client_id: str | None = None) -> Fill | None:
        """Simulação conservadora: só executa se o ask descer até o preço limite durante a espera."""
        deadline = time.time() + timeout
        while True:
            if self.ticker(symbol).ask <= price:
                cost = amount * price
                if cost > self.free_quote():
                    raise RuntimeError("saldo paper insuficiente")
                fee_base = amount * self.costs.maker_fee_pct / 100
                self.store.set("paper_quote", self.free_quote() - cost)
                self.store.set(f"paper_base:{symbol}", self.free_base(symbol) + amount - fee_base)
                fill = Fill(price, amount - fee_base, cost, fee_base * price, f"paper-{time.time_ns()}")
                self._remember(client_id, fill, "buy")
                return fill
            if time.time() >= deadline:
                return None
            time.sleep(min(0.05, max(0.0, deadline - time.time())))

    def find_order(self, symbol: str, client_id: str) -> tuple[str, Fill | None]:
        d = self.store.get(f"paper_order:{client_id}")
        if not d:
            return "none", None
        d = dict(d); d.pop("side", None)
        return "filled", Fill(**d)

    # stops simulados: executam quando o bid cruza o gatilho (com gap -> pior preço)
    def place_stop(self, symbol: str, amount: float, stop_price: float) -> str:
        oid = f"pstop-{time.time_ns()}"
        stops = self.store.get("paper_stops", {})
        stops[oid] = {"symbol": symbol, "amount": self.round_amount(symbol, amount), "stop": stop_price}
        self.store.set("paper_stops", stops)
        return oid

    def stop_status(self, symbol: str, order_id: str) -> tuple[str, Fill | None]:
        stops = self.store.get("paper_stops", {})
        st = stops.get(order_id)
        if not st:
            done = self.store.get(f"paper_stopfill:{order_id}")
            return ("filled", Fill(**done)) if done else ("gone", None)
        tk = self.ticker(symbol)
        if tk.bid > st["stop"]:
            return "open", None
        px = min(tk.bid, st["stop"]) * (1 - self.costs.slippage_pct / 100)
        fill = self._do_sell(symbol, min(st["amount"], self.free_base(symbol)), px)
        stops.pop(order_id)
        self.store.set("paper_stops", stops)
        self.store.set(f"paper_stopfill:{order_id}", fill.__dict__)
        return "filled", fill

    def cancel_stop(self, symbol: str, order_id: str) -> Fill | None:
        state, fill = self.stop_status(symbol, order_id)  # pode ter disparado antes do cancelamento
        if state == "filled":
            return fill
        stops = self.store.get("paper_stops", {})
        stops.pop(order_id, None)
        self.store.set("paper_stops", stops)
        return None


def build_exchange(name: str, cfg: ExchangeCfg, mode: str, costs: CostsCfg, store: Store,
                   execution: ExecutionCfg | None = None) -> BaseExchange:
    if mode == "live":
        if os.environ.get("KAELISBOT_CONFIRM_LIVE") != "YES":
            raise RuntimeError("modo live exige KAELISBOT_CONFIRM_LIVE=YES no ambiente (trava de segurança)")
        return LiveExchange(name, cfg, costs, execution)
    return PaperExchange(name, cfg, costs, store)
