"""Leitura de segredos: variável de ambiente NOME ou arquivo apontado por NOME_FILE (Docker/Kubernetes secrets,
systemd LoadCredential, `pass`, Vault Agent...). O segredo nunca precisa ficar em texto no repositório."""
from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

log = logging.getLogger("kaelisbot.vault")


def secret(name: str) -> str | None:
    v = os.environ.get(name)
    if v:
        return v
    f = os.environ.get(f"{name}_FILE")
    if not f:
        return None
    p = Path(f)
    mode = p.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        log.warning("arquivo de segredo %s legível por outros usuários (use chmod 600)", p)
    return p.read_text().strip() or None
