"""Configuração tipada e validada. Chaves desconhecidas são rejeitadas (typo em risco = perigo)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_EXCHANGES = ("binance", "okx")


class ConfigError(ValueError):
    pass


@dataclass
class CostsCfg:
    fee_pct: float = 0.10
    maker_fee_pct: float = 0.10
    slippage_pct: float = 0.05


@dataclass
class StrategyCfg:
    timeframe: str = "1h"
    ema_fast: int = 20
    ema_slow: int = 50
    ema_trend: int = 200
    adx_period: int = 14
    adx_min: float = 22.0
    rsi_period: int = 14
    rsi_max: float = 75.0
    breakout: int = 20
    atr_period: int = 14
    atr_stop_mult: float = 2.5


@dataclass
class MeanRevCfg:
    """Reversão à média (long-only) para mercado LATERAL: compra queda esticada, sai na média."""
    bb_period: int = 20
    bb_std: float = 2.0
    rsi_period: int = 14
    rsi_max: float = 35.0
    adx_period: int = 14
    adx_max: float = 20.0        # só em mercado sem tendência
    adx_lag: int = 6             # ADX medido N candles ANTES (a própria queda eleva o ADX atual)
    atr_period: int = 14
    atr_stop_mult: float = 1.5   # stop fixo (sem trailing)
    max_hold_bars: int = 24      # saída por tempo
    trend_floor_pct: float = 8.0 # não compra se o preço está >8% abaixo da EMA longa (faca caindo)
    ema_trend: int = 200


@dataclass
class RiskCfg:
    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 25.0
    max_open_positions: int = 3
    max_total_exposure_pct: float = 60.0  # soma das posições / capital
    max_daily_loss_pct: float = 3.0
    max_drawdown_pct: float = 12.0
    flatten_on_halt: bool = True
    cooldown_minutes: int = 120
    max_spread_pct: float = 0.15
    max_chase_pct: float = 0.6
    min_stop_pct: float = 0.5
    # --- risco adaptativo (só reduzem o risco, nunca aumentam) ---
    reference_symbol: str = "BTC/USDT"   # termômetro do mercado (regime/volatilidade)
    vol_target_annual_pct: float = 60.0  # 0 desliga. Vol da referência > alvo -> reduz risco
    vol_mult_min: float = 0.4
    bear_risk_mult: float = 0.5          # referência abaixo da EMA longa
    vol_spike_ratio: float = 3.0         # vol 24h / vol 7d >= 3 pausa entradas (0 desliga)
    loss_streak_n: int = 3               # N perdas seguidas -> risco reduzido (0 desliga)
    loss_streak_mult: float = 0.5
    kelly_fraction: float = 0.25         # 0 desliga
    kelly_min_trades: int = 50
    kelly_floor: float = 0.25
    corr_threshold: float = 0.8          # pares com correlação >= isto formam um "cluster"
    cluster_risk_cap_pct: float = 2.0    # risco aberto máximo do cluster (% do capital)
    max_api_latency_s: float = 5.0       # API lenta demais: não abre posição
    # --- alocação entre estratégias por desempenho recente (piso e teto) ---
    weight_window: int = 20              # últimos N trades da estratégia
    weight_min_trades: int = 10
    weight_floor: float = 0.5            # estratégia com expectativa recente <= 0 opera com metade do risco
    new_strategy_weight: float = 0.5     # estratégia nova (sem histórico) começa com metade do risco


@dataclass
class ExecutionCfg:
    native_stops: bool = True          # stop-loss como ordem na própria exchange
    stop_limit_buffer_pct: float = 0.8  # Binance: limite abaixo do gatilho, para garantir execução
    stop_min_step_pct: float = 0.15     # só move o stop nativo se subiu pelo menos isto
    stop_update_seconds: float = 30.0   # intervalo mínimo entre ajustes do stop nativo
    backstop_gap_pct: float = 1.0       # stop por software dispara se preço furar o nativo em X%
    entry_mode: str = "market"          # market | limit (post-only no bid, taxa maker e sem slippage)
    entry_timeout_seconds: float = 20.0
    entry_fallback_market: bool = True  # limit não executou: entra a mercado (se o preço não fugiu)
    min_24h_volume_quote: float = 5_000_000.0  # não opera pares com menos liquidez que isto
    max_order_pct_of_volume: float = 0.1       # ordem <= 0.1% do volume de 24h (limita impacto)


@dataclass
class MLCfg:
    """Meta-labeling: um modelo estima a chance de CADA sinal da estratégia dar certo e só FILTRA (nunca cria sinal,
    nunca aumenta risco). off -> shadow (registra sem agir) -> active (filtra; exige 8 semanas de sombra)."""
    mode: str = "off"
    model_dir: str = "models"
    margin: float = 0.05             # limiar = taxa de acerto do treino + margem
    folds: int = 5
    embargo_bars: int = 24
    min_events: int = 150            # abaixo disso o treino é recusado (amostra pequena = autoengano)
    shadow_min_days: int = 56
    drift_window: int = 30
    max_auc_drop: float = 0.03       # retreino só substitui o modelo se não for pior que isto (AUC OOS)


@dataclass
class OpsCfg:
    daily_report: bool = True        # resumo diário (e semanal às segundas) no Telegram
    backup_keep: int = 14            # backups diários do estado
    review_days: int = 90
    review_min_trades: int = 20
    auto_disable: bool = True        # revisão mensal desliga estratégia fora do intervalo previsto


@dataclass
class ExchangeCfg:
    enabled: bool = True
    testnet: bool = False
    quote: str = "USDT"
    capital: float = 1000.0
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT"])


@dataclass
class Config:
    mode: str = "paper"
    data_dir: str = "data"
    log_level: str = "INFO"
    log_json: bool = False           # logs em JSON (uma linha por evento) para ferramentas de observabilidade
    loop_seconds: float = 10.0
    costs: CostsCfg = field(default_factory=CostsCfg)
    strategy: StrategyCfg = field(default_factory=StrategyCfg)
    risk: RiskCfg = field(default_factory=RiskCfg)
    meanrev: MeanRevCfg = field(default_factory=MeanRevCfg)
    ml: MLCfg = field(default_factory=MLCfg)
    ops: OpsCfg = field(default_factory=OpsCfg)
    enabled_strategies: list[str] = field(default_factory=lambda: ["trend"])
    execution: ExecutionCfg = field(default_factory=ExecutionCfg)
    exchanges: dict[str, ExchangeCfg] = field(default_factory=dict)

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


def _build(cls: type, data: dict[str, Any] | None, where: str):
    data = data or {}
    if not isinstance(data, dict):
        raise ConfigError(f"'{where}' deve ser um mapa")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"chaves desconhecidas em '{where}': {sorted(unknown)}")
    return cls(**data)


def validate(cfg: Config) -> Config:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ConfigError(msg)

    need(cfg.mode in ("paper", "live"), "mode deve ser 'paper' ou 'live'")
    need(cfg.loop_seconds >= 1, "loop_seconds >= 1")
    need(cfg.enabled_strategies and set(cfg.enabled_strategies) <= {"trend", "meanrev"}, "enabled_strategies: use trend e/ou meanrev")
    m = cfg.meanrev
    need(m.atr_stop_mult > 0 and m.max_hold_bars >= 1, "meanrev inválido")
    need(cfg.ml.mode in ("off", "shadow", "active") and cfg.ml.folds >= 3 and cfg.ml.min_events >= 30, "ml: valores inválidos")
    need(0 < cfg.risk.weight_floor <= 1 and 0 < cfg.risk.new_strategy_weight <= 1, "pesos de estratégia em (0, 1]")
    r, s, c = cfg.risk, cfg.strategy, cfg.costs
    need(0 < r.risk_per_trade_pct <= 5, "risk_per_trade_pct deve estar em (0, 5]")
    need(0 < r.max_position_pct <= 100, "max_position_pct deve estar em (0, 100]")
    need(r.max_open_positions >= 1, "max_open_positions >= 1")
    need(0 < r.max_total_exposure_pct <= 100, "max_total_exposure_pct em (0, 100]")
    need(0 < r.max_daily_loss_pct <= 50, "max_daily_loss_pct em (0, 50]")
    need(0 < r.max_drawdown_pct <= 90, "max_drawdown_pct em (0, 90]")
    need(r.max_daily_loss_pct <= r.max_drawdown_pct, "max_daily_loss_pct deve ser <= max_drawdown_pct")
    need(r.min_stop_pct > 0, "min_stop_pct > 0")
    need(0 < r.vol_mult_min <= 1 and 0 < r.bear_risk_mult <= 1 and 0 < r.loss_streak_mult <= 1 and 0 < r.kelly_floor <= 1,
         "multiplicadores de risco devem estar em (0, 1]")
    need(0 <= r.kelly_fraction <= 1 and 0 < r.cluster_risk_cap_pct <= 10 and 0 < r.corr_threshold <= 1, "risco adaptativo: valores inválidos")
    need(0 <= c.fee_pct < 2 and 0 <= c.slippage_pct < 2, "fee_pct/slippage_pct inválidos")
    need(s.ema_fast < s.ema_slow < s.ema_trend <= 250, "exige ema_fast < ema_slow < ema_trend <= 250")
    need(s.atr_stop_mult > 0, "atr_stop_mult > 0")
    e = cfg.execution
    need(e.entry_mode in ("market", "limit") and e.entry_timeout_seconds >= 0, "execution.entry_mode inválido")
    need(0 < e.stop_limit_buffer_pct <= 5 and e.stop_min_step_pct >= 0 and e.stop_update_seconds >= 5
         and 0 < e.backstop_gap_pct <= 10, "execution: valores inválidos")
    for name, ex in cfg.exchanges.items():
        need(name in SUPPORTED_EXCHANGES, f"exchange não suportada: {name}")
        need(ex.capital > 0, f"{name}.capital > 0")
        need(len(ex.symbols) > 0, f"{name}.symbols vazio")
        for sym in ex.symbols:
            need("/" in sym and sym.endswith("/" + ex.quote), f"{name}: par {sym} não termina em /{ex.quote}")
    return cfg


def load_config(path: str | Path) -> Config:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"arquivo de configuração não encontrado: {p} (copie config.example.yaml)")
    raw = yaml.safe_load(p.read_text()) or {}
    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> Config:
    raw = dict(raw)
    sub = {
        "costs": _build(CostsCfg, raw.pop("costs", None), "costs"),
        "strategy": _build(StrategyCfg, raw.pop("strategy", None), "strategy"),
        "risk": _build(RiskCfg, raw.pop("risk", None), "risk"),
        "meanrev": _build(MeanRevCfg, raw.pop("meanrev", None), "meanrev"),
        "ml": _build(MLCfg, raw.pop("ml", None), "ml"),
        "ops": _build(OpsCfg, raw.pop("ops", None), "ops"),
        "execution": _build(ExecutionCfg, raw.pop("execution", None), "execution"),
    }
    exchanges = {
        name: _build(ExchangeCfg, body, f"exchanges.{name}")
        for name, body in (raw.pop("exchanges", None) or {}).items()
    }
    if sub["ml"].mode is False:   # YAML 1.1 lê `off` sem aspas como False
        sub["ml"].mode = "off"
    top = _build(Config, {**raw, **sub, "exchanges": exchanges}, "raiz")
    return validate(top)
