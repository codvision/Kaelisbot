"""Controle remoto por Telegram. Só obedece ao chat autorizado (TELEGRAM_CHAT_ID).
Comandos: /status  /halt (bloqueia entradas)  /resume  /flatten (vende tudo e bloqueia entradas)"""
from __future__ import annotations

import json
import logging
import threading
import urllib.parse
import urllib.request

from .vault import secret

log = logging.getLogger("kaelisbot.control")
HELP = "/status | /halt | /resume | /flatten"


def handle_command(text: str, engines: dict) -> str:
    cmd = text.strip().split()[0].lower().lstrip("/").split("@")[0] if text.strip() else ""
    if cmd in ("status", "start", "help"):
        return "\n".join(e.status_text() for e in engines.values()) or f"sem engines ativos. {HELP}"
    if cmd in ("halt", "resume", "flatten"):
        for e in engines.values():
            e.commands.put(cmd)
        return f"'{cmd}' enviado a {len(engines)} exchange(s); executa no próximo ciclo."
    return f"comando desconhecido. {HELP}"


class TelegramControl(threading.Thread):
    def __init__(self, engines: dict, stop: threading.Event):
        super().__init__(name="telegram-control", daemon=True)
        self.engines, self.stop = engines, stop
        self.token, self.chat = secret("TELEGRAM_BOT_TOKEN"), secret("TELEGRAM_CHAT_ID")
        self.offset = 0

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat)

    def _api(self, method: str, **params):
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        data = urllib.parse.urlencode(params).encode()
        return json.loads(urllib.request.urlopen(url, data, timeout=40).read())

    def process(self, updates: list[dict]) -> None:
        for u in updates:
            self.offset = max(self.offset, u["update_id"] + 1)
            m = u.get("message") or {}
            if str((m.get("chat") or {}).get("id")) != str(self.chat) or not m.get("text", "").startswith("/"):
                continue  # ignora qualquer outro chat
            reply = handle_command(m["text"], self.engines)
            self._api("sendMessage", chat_id=self.chat, text=f"[Kaelisbot] {reply}")

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                self.process(self._api("getUpdates", offset=self.offset, timeout=30).get("result", []))
            except Exception as e:  # noqa: BLE001
                log.warning("telegram control: %s", type(e).__name__)
                self.stop.wait(15)
