"""Preprocessing e curadoria de dados médicos sintéticos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medassist.security.anonymizer import Anonymizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def curate(records: list[dict[str, Any]], required_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """Remove registros incompletos e duplicados (curadoria básica)."""
    seen: set[str] = set()
    curated: list[dict[str, Any]] = []
    for record in records:
        if any(not str(record.get(field, "")).strip() for field in required_fields):
            continue
        fingerprint = json.dumps(record, sort_keys=True, ensure_ascii=False)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        curated.append(record)
    return curated


def prepare_records(
    records: list[dict[str, Any]],
    required_fields: tuple[str, ...],
    anonymizer: Anonymizer | None = None,
) -> list[dict[str, Any]]:
    anonymizer = anonymizer or Anonymizer()
    curated = curate(records, required_fields)
    sanitized: list[dict[str, Any]] = []
    for record in curated:
        clean, _mapping = anonymizer.anonymize_record(record)
        sanitized.append(clean)
    return sanitized
