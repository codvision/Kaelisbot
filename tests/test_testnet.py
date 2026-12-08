"""Integração REAL com o testnet da Binance. Ignorado sem KAELIS_TESTNET=1 + chaves do testnet.
Cria um stop MUITO abaixo do preço, confere que existe, e cancela. Não compra nada."""
import os

import pytest

from kaelisbot.config import CostsCfg, ExchangeCfg, ExecutionCfg
from kaelisbot.exchange import LiveExchange

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(os.environ.get("KAELIS_TESTNET") != "1", reason="testnet não habilitado")]


def test_stop_lifecycle_on_testnet():
    ex = LiveExchange("binance", ExchangeCfg(testnet=True, symbols=["BTC/USDT"]), CostsCfg(), ExecutionCfg())
    ex.load()
    assert ex.tradable("BTC/USDT")
    base_free = ex.free_base("BTC/USDT")
    if base_free < ex.min_amount("BTC/USDT"):
        pytest.skip("sem BTC no testnet para travar no stop")
    px = ex.ticker("BTC/USDT").last
    oid = ex.place_stop("BTC/USDT", ex.min_amount("BTC/USDT") * 2, px * 0.5)
    assert ex.stop_status("BTC/USDT", oid)[0] == "open"
    assert ex.cancel_stop("BTC/USDT", oid) is None
    assert ex.stop_status("BTC/USDT", oid)[0] == "gone"
