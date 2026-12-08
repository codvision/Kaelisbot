"""Gestão de risco: dimensionamento, limites e disjuntores (circuit breakers)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .config import CostsCfg, RiskCfg


@dataclass
class Verdict:
    allow_entries: bool = True
    halt: bool = False  # trava total (requer `resume` manual)
    reason: str = ""


class RiskManager:
    def __init__(self, risk: RiskCfg, costs: CostsCfg):
        self.r = risk
        self.costs = costs

    def position_size(self, equity: float, available: float, entry: float, stop: float,
                      invested: float = 0.0, risk_mult: float = 1.0, cluster_risk_pct: float = 0.0) -> tuple[float, str]:
        """Quantidade (base) tal que, se o stop for atingido, a perda ≈ risk_per_trade_pct do capital,
        incluindo taxas (entrada+saída) e slippage. Retorna (0, motivo) se inválido."""
        if entry <= 0 or stop <= 0 or stop >= entry:
            return 0.0, "stop inválido"
        stop_pct = (entry - stop) / entry * 100
        if stop_pct < self.r.min_stop_pct:
            return 0.0, f"stop muito curto ({stop_pct:.2f}%)"
        cost_per_unit = entry * (2 * self.costs.fee_pct + self.costs.slippage_pct) / 100
        loss_per_unit = (entry - stop) + cost_per_unit
        risk_pct = self.r.risk_per_trade_pct * risk_mult
        room_cluster = self.r.cluster_risk_cap_pct - cluster_risk_pct   # risco aberto de posições correlacionadas
        if room_cluster <= 0:
            return 0.0, "cluster correlacionado no teto de risco"
        risk_pct = min(risk_pct, room_cluster)
        by_risk = equity * risk_pct / 100 / loss_per_unit
        room = equity * self.r.max_total_exposure_pct / 100 - invested
        if room <= 0:
            return 0.0, "teto de exposição total atingido"
        notional_cap = min(equity * self.r.max_position_pct / 100, available * 0.995, room)
        amount = min(by_risk, notional_cap / entry)
        if amount <= 0:
            return 0.0, "sem saldo disponível"
        return amount, "ok"

    def evaluate(self, equity: float, peak: float, day_start_equity: float) -> Verdict:
        if peak > 0:
            dd = (peak - equity) / peak * 100
            if dd >= self.r.max_drawdown_pct:
                return Verdict(False, True, f"drawdown {dd:.1f}% >= {self.r.max_drawdown_pct}%")
        if day_start_equity > 0:
            dl = (day_start_equity - equity) / day_start_equity * 100
            if dl >= self.r.max_daily_loss_pct:
                return Verdict(False, False, f"perda diária {dl:.1f}% >= {self.r.max_daily_loss_pct}%")
        return Verdict()


def utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
