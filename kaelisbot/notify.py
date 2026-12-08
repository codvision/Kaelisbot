"""Alertas opcionais via Telegram. Nunca levanta exceção (alerta não pode derrubar o bot)."""
from __future__ import annotations

import logging
import urllib.parse
import urllib.request

from .vault import secret

log = logging.getLogger("kaelisbot.notify")


class Notifier:
    def __init__(self) -> None:
        self.token = secret("TELEGRAM_BOT_TOKEN")
        self.chat = secret("TELEGRAM_CHAT_ID")

    def send(self, text: str) -> None:
        log.info("NOTIFY %s", text)
        if not (self.token and self.chat):
            return
        try:
            data = urllib.parse.urlencode({"chat_id": self.chat, "text": f"[Kaelisbot] {text}"}).encode()
            urllib.request.urlopen(f"https://api.telegram.org/bot{self.token}/sendMessage", data, timeout=10).read()
        except Exception as e:  # noqa: BLE001
            log.warning("falha ao enviar Telegram: %s", type(e).__name__)
