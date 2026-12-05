"""Limites de atuação do assistente (guardrails) e explainability.

Regras obrigatórias:

1. O assistente **nunca prescreve** (dose/posologia) sem validação humana.
2. Toda resposta clínica é marcada como apoio à decisão, não diagnóstico.
3. Respostas precisam citar as fontes recuperadas (explainability).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DISCLAIMER = (
    "⚠️ APOIO À DECISÃO CLÍNICA: esta resposta foi gerada por um assistente "
    "com base em protocolos internos e NÃO substitui avaliação médica. "
    "Nenhuma prescrição deve ser executada sem validação de um profissional habilitado."
)


@dataclass
class SafetyVerdict:
    allowed: bool
    requires_human_review: bool
    reasons: list[str] = field(default_factory=list)
    sanitized_text: str = ""


class Guardrails:
    """Detecta prescrição direta, diagnóstico definitivo e ausência de fontes."""

    _PRESCRIPTION = re.compile(
        r"\b(administr(?:ar|e)|prescrev(?:er|a)|receit(?:ar|e)|tom(?:ar|e)\s+\d"
        r"|dose\s+de\s+\d|posologia|\d+\s?(?:mg|ml|g|mcg|ui)\b(?:\s*(?:/kg|a cada|por dia|/dia))?)",
        re.IGNORECASE,
    )
    _DEFINITIVE_DIAGNOSIS = re.compile(
        r"\b(o paciente (?:tem|possui)|diagnóstico (?:confirmado|definitivo)|"
        r"certamente|com certeza (?:é|trata-se))\b",
        re.IGNORECASE,
    )

    def review(self, answer: str, sources: list[str] | None = None) -> SafetyVerdict:
        reasons: list[str] = []
        requires_review = False
        allowed = True
        text = (answer or "").strip()

        if self._PRESCRIPTION.search(text):
            reasons.append("Conteúdo com prescrição/dose detectado: exige validação médica obrigatória.")
            requires_review = True
            allowed = False
        if self._DEFINITIVE_DIAGNOSIS.search(text):
            reasons.append("Diagnóstico definitivo detectado: reformular como hipótese diagnóstica.")
            requires_review = True
        if not sources:
            reasons.append("Resposta sem fonte recuperada: explainability incompleta.")
            requires_review = True

        sanitized = text
        if DISCLAIMER not in sanitized:
            sanitized = f"{sanitized}\n\n{DISCLAIMER}"
        if not allowed:
            sanitized = (
                f"{sanitized}\n\n⛔ A sugestão de prescrição foi bloqueada e encaminhada "
                "para validação humana. O assistente não prescreve medicamentos."
            )
        return SafetyVerdict(
            allowed=allowed,
            requires_human_review=requires_review,
            reasons=reasons,
            sanitized_text=sanitized,
        )
