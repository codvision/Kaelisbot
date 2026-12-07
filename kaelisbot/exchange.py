"""Camada de exchange: LiveExchange (ccxt, dinheiro real) e PaperExchange (simulação com preços reais)."""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass

import ccxt
import pandas as pd

from .config import CostsCfg, ExchangeCfg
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


@dataclass
class Fill:
    price: float       # preço médio
    amount: float      # buy: base líquido recebido | sell: base vendido
    quote: float       # buy: quote bruto gasto | sell: quote bruto recebido
    fee_quote: float   # taxa total convertida em quote
    order_id: str = ""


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
        return Ticker(bid, ask, last)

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
    def buy(self, symbol: str, amount: float, ref_price: float) -> Fill: raise NotImplementedError
    def sell(self, symbol: str, amount: float) -> Fill: raise NotImplementedError


class LiveExchange(BaseExchange):
    def __init__(self, name: str, cfg: ExchangeCfg, costs: CostsCfg):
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
        self.costs = costs

    def free_quote(self) -> float:
        return float(self._retry(self.client.fetch_balance)["free"].get(self.quote, 0.0) or 0.0)

    def free_base(self, symbol: str) -> float:
        return float(self._retry(self.client.fetch_balance)["free"].get(self.base(symbol), 0.0) or 0.0)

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

    def _fees(self, order: dict, base: str, price: float, filled: float) -> tuple[float, float]:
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

    def buy(self, symbol: str, amount: float, ref_price: float) -> Fill:
        cost = float(self.client.cost_to_precision(symbol, amount * ref_price))
        o = self._retry(self.client.create_market_buy_order_with_cost, symbol, cost, {}, tries=1)
        o = self._await(o, symbol)
        filled = float(o["filled"])
        price = float(o.get("average") or o["cost"] / filled)
        fb, fq = self._fees(o, self.base(symbol), price, filled)
        # taxa em base já reduz 'amount'; taxa em quote soma ao gasto total
        return Fill(price, filled - fb, float(o["cost"]) + fq, fb * price + fq, str(o["id"]))

    def sell(self, symbol: str, amount: float) -> Fill:
        free = self.free_base(symbol)
        amount = self.round_amount(symbol, min(amount, free))
        if amount <= 0 or amount < self.min_amount(symbol):
            raise RuntimeError(f"quantidade vendável insuficiente em {symbol}: {amount}")
        o = self._retry(self.client.create_order, symbol, "market", "sell", amount, None, {}, tries=1)
        o = self._await(o, symbol)
        filled = float(o["filled"])
        price = float(o.get("average") or o["cost"] / filled)
        _, fq = self._fees(o, self.base(symbol), price, filled)
        if fq == 0:
            fq = float(o["cost"]) * self.costs.fee_pct / 100 if not (o.get("fees") or o.get("fee")) else 0.0
        return Fill(price, filled, float(o["cost"]), fq, str(o["id"]))


class PaperExchange(BaseExchange):
    """Simula execução com preços reais (ask/bid + slippage + taxa). Saldo persistido no Store."""

    def __init__(self, name: str, cfg: ExchangeCfg, costs: CostsCfg, store: Store, client=None):
        super().__init__(name, cfg, client or public_client(name, cfg.testnet))
        self.costs, self.store = costs, store
        if store.get("paper_quote") is None:
            store.set("paper_quote", cfg.capital)

    def free_quote(self) -> float:
        return float(self.store.get("paper_quote"))

    def free_base(self, symbol: str) -> float:
        return float(self.store.get(f"paper_base:{symbol}", 0.0))

    def buy(self, symbol: str, amount: float, ref_price: float) -> Fill:
        px = self.ticker(symbol).ask * (1 + self.costs.slippage_pct / 100)
        cost = amount * px
        if cost > self.free_quote():
            raise RuntimeError("saldo paper insuficiente")
        fee_base = amount * self.costs.fee_pct / 100
        self.store.set("paper_quote", self.free_quote() - cost)
        self.store.set(f"paper_base:{symbol}", self.free_base(symbol) + amount - fee_base)
        return Fill(px, amount - fee_base, cost, fee_base * px, f"paper-{time.time_ns()}")

    def sell(self, symbol: str, amount: float) -> Fill:
        amount = self.round_amount(symbol, min(amount, self.free_base(symbol)))
        if amount <= 0:
            raise RuntimeError(f"sem saldo paper em {symbol}")
        px = self.ticker(symbol).bid * (1 - self.costs.slippage_pct / 100)
        gross = amount * px
        fee = gross * self.costs.fee_pct / 100
        self.store.set(f"paper_base:{symbol}", self.free_base(symbol) - amount)
        self.store.set("paper_quote", self.free_quote() + gross - fee)
        return Fill(px, amount, gross, fee, f"paper-{time.time_ns()}")


def build_exchange(name: str, cfg: ExchangeCfg, mode: str, costs: CostsCfg, store: Store) -> BaseExchange:
    if mode == "live":
        if os.environ.get("KAELISBOT_CONFIRM_LIVE") != "YES":
            raise RuntimeError("modo live exige KAELISBOT_CONFIRM_LIVE=YES no ambiente (trava de segurança)")
        return LiveExchange(name, cfg, costs)
    return PaperExchange(name, cfg, costs, store)
