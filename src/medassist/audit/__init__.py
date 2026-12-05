"""Trilha de auditoria append-only em JSONL.

Cada execução do assistente gera um ``run_id``. Eventos relevantes (entrada
anonimizada, contexto recuperado, rascunho da LLM, decisão de segurança e
validação humana) são registrados com timestamp para rastreabilidade.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


class AuditLogger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def log(self, run_id: str, event: str, **payload: Any) -> dict[str, Any]:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "event": event,
            **payload,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry

    def read(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Lê a trilha de auditoria (útil em testes e na demo)."""
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if run_id is None or entry.get("run_id") == run_id:
                    entries.append(entry)
        return entries
