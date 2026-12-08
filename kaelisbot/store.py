"""Persistência SQLite (estado sobrevive a reinícios/quedas)."""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Position:
    symbol: str
    amount: float          # base líquido (após taxa)
    entry_price: float
    entry_cost: float      # quote total gasto, incluindo taxa
    stop: float
    highest: float
    atr: float
    opened_at: float
    strategy: str = "trend"
    ml_p: float = -1.0   # probabilidade do modelo na entrada (-1 = sem modelo)
    stop_order_id: str = ""       # id do stop nativo na exchange
    stop_order_price: float = 0.0
    stop_order_ts: float = 0.0


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.lock = threading.RLock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS positions(symbol TEXT PRIMARY KEY, body TEXT);
            CREATE TABLE IF NOT EXISTS trades(
              id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, symbol TEXT, side TEXT,
              amount REAL, price REAL, fee REAL, pnl REAL, reason TEXT);
            CREATE TABLE IF NOT EXISTS equity(ts REAL, equity REAL);
            """
        )
        self._migrate()

    def _migrate(self) -> None:
        """Migrações versionadas (PRAGMA user_version). Idempotentes: servem para bancos de qualquer versão antiga."""
        def v1(db):  # trades.strategy
            if "strategy" not in [r[1] for r in db.execute("PRAGMA table_info(trades)")]:
                db.execute("ALTER TABLE trades ADD COLUMN strategy TEXT DEFAULT 'trend'")

        def v2(db):  # trilha de auditoria das decisões
            db.execute("CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, symbol TEXT, "
                       "strategy TEXT, action TEXT, reason TEXT, detail TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS ix_dec_sym ON decisions(symbol, id)")

        current = self.db.execute("PRAGMA user_version").fetchone()[0]
        for i, fn in enumerate((v1, v2), start=1):
            if i > current:
                fn(self.db)
                self.db.execute(f"PRAGMA user_version={i}")

    SCHEMA_VERSION = 2

    def add_decision(self, ts: float, symbol: str, strategy: str, action: str, reason: str, detail: dict | None = None) -> None:
        with self.lock:
            self.db.execute("INSERT INTO decisions(ts,symbol,strategy,action,reason,detail) VALUES(?,?,?,?,?,?)",
                            (ts, symbol, strategy, action, reason, json.dumps(detail or {}, default=str)))
            self.db.execute("DELETE FROM decisions WHERE id < (SELECT MAX(id) FROM decisions) - 5000")

    def decisions(self, limit: int = 30, symbol: str | None = None) -> list[tuple]:
        q, a = "SELECT ts,symbol,strategy,action,reason,detail FROM decisions", []
        if symbol:
            q, a = q + " WHERE symbol=?", [symbol]
        with self.lock:
            return self.db.execute(q + " ORDER BY id DESC LIMIT ?", (*a, limit)).fetchall()

    def backup_to(self, path: str | Path) -> None:
        """Cópia consistente com o banco em uso (API de backup online do SQLite)."""
        dst = sqlite3.connect(str(path))
        try:
            with self.lock:
                self.db.backup(dst)
        finally:
            dst.close()

    # kv
    def get(self, k: str, default=None):
        with self.lock:
            row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, k: str, v) -> None:
        with self.lock:
            self.db.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))

    def delete(self, k: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM kv WHERE k=?", (k,))

    # positions
    def positions(self) -> dict[str, Position]:
        with self.lock:
            rows = self.db.execute("SELECT symbol, body FROM positions").fetchall()
        return {s: Position(**json.loads(b)) for s, b in rows}

    def save_position(self, p: Position) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO positions(symbol, body) VALUES(?,?) ON CONFLICT(symbol) DO UPDATE SET body=excluded.body",
                (p.symbol, json.dumps(asdict(p))),
            )

    def delete_position(self, symbol: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM positions WHERE symbol=?", (symbol,))

    # trades / equity
    def add_trade(self, ts, symbol, side, amount, price, fee, pnl, reason, strategy: str = "trend") -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO trades(ts,symbol,side,amount,price,fee,pnl,reason,strategy) VALUES(?,?,?,?,?,?,?,?,?)",
                (ts, symbol, side, amount, price, fee, pnl, reason, strategy),
            )

    def realized_pnl(self) -> float:
        with self.lock:
            return float(self.db.execute("SELECT COALESCE(SUM(pnl),0) FROM trades WHERE side='sell'").fetchone()[0])

    def recent_pnls(self, n: int = 200, strategy: str | None = None) -> list[float]:
        q, a = "SELECT pnl FROM trades WHERE side='sell'", []
        if strategy:
            q, a = q + " AND strategy=?", [strategy]
        with self.lock:
            rows = self.db.execute(q + " ORDER BY id DESC LIMIT ?", (*a, n)).fetchall()
        return [float(r[0]) for r in reversed(rows)]

    def last_loss_ts(self, symbol: str) -> float:
        with self.lock:
            row = self.db.execute(
                "SELECT MAX(ts) FROM trades WHERE side='sell' AND symbol=? AND pnl<0", (symbol,)
            ).fetchone()
        return float(row[0] or 0.0)

    def trades(self, limit: int = 20) -> list[tuple]:
        with self.lock:
            return self.db.execute(
                "SELECT ts,symbol,side,amount,price,fee,pnl,reason FROM trades ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()

    def add_equity(self, ts: float, equity: float) -> None:
        with self.lock:
            self.db.execute("INSERT INTO equity VALUES(?,?)", (ts, equity))
