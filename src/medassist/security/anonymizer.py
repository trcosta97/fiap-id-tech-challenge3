"""Anonimização de dados sensíveis (LGPD) antes de treino e logging.

Estratégia baseada em regex, sem dependências externas:

* remove/mascara CPF, CNS, telefone, e-mail e datas de nascimento;
* mascara nomes precedidos de títulos ("Dr.", "Paciente:") e nomes próprios
  em campos estruturados;
* devolve o mapeamento ``placeholder -> valor original`` para que apenas
  pessoal autorizado possa reidentificar o conteúdo (nunca persistir junto
  ao dataset de treino).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import ClassVar


@dataclass
class AnonymizationResult:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)


class Anonymizer:
    # Ordem importa: padrões mais específicos primeiro.
    _PATTERNS: ClassVar[list[tuple[str, re.Pattern[str]]]] = [
        ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
        (
            "CPF",
            re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
        ),
        ("CNS", re.compile(r"\b\d{15}\b")),
        (
            "PHONE",
            re.compile(r"\(?\b\d{2}\)?\s?9?\d{4}[-.\s]?\d{4}\b"),
        ),
        (
            "DATE",
            re.compile(
                r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"
                r"|\b\d{1,2}\s+de\s+[a-zçãéêíóôú]+\s+de\s+\d{2,4}\b",
                re.IGNORECASE,
            ),
        ),
        (
            "NAME",
            re.compile(
                r"(?P<prefix>\b(?:Sr\.|Sra\.|Dr\.|Dra\.|Paciente)\s*:?\s*)"
                r"(?P<name>[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]+"
                r"(?:\s+(?:d[aeo]s?\s+)?[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]+){1,4})"
            ),
        ),
    ]

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def anonymize(self, text: str) -> AnonymizationResult:
        result = AnonymizationResult(text=text or "")
        for label, pattern in self._PATTERNS:
            result.text = pattern.sub(lambda m, lbl=label: self._replace(lbl, m, result), result.text)
        return result

    def _replace(self, label: str, match: re.Match[str], result: AnonymizationResult) -> str:
        raw = match.group(0)
        if label == "NAME":
            prefix = match.group("prefix")
            raw = match.group("name")
            return f"{prefix}[{self._placeholder(label, raw, result)}]"
        return f"[{self._placeholder(label, raw, result)}]"

    def _placeholder(self, label: str, raw: str, result: AnonymizationResult) -> str:
        # Reutiliza o mesmo placeholder para valores repetidos (consistência).
        for placeholder, original in result.mapping.items():
            if original == raw:
                return placeholder
        self._counters[label] = self._counters.get(label, 0) + 1
        placeholder = f"{label}_{self._counters[label]}"
        result.mapping[placeholder] = raw
        result.entities.append(label)
        return placeholder

    def anonymize_record(self, record: dict[str, object]) -> tuple[dict[str, object], dict[str, str]]:
        """Anonimiza recursivamente strings de um registro (dict/list)."""
        mapping: dict[str, str] = {}

        def walk(value: object) -> object:
            if isinstance(value, str):
                res = self.anonymize(value)
                mapping.update(res.mapping)
                return res.text
            if isinstance(value, dict):
                return {k: walk(v) for k, v in value.items()}
            if isinstance(value, list):
                return [walk(v) for v in value]
            return value

        return {k: walk(v) for k, v in record.items()}, mapping
