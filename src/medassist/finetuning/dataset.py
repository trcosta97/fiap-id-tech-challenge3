"""Construção do dataset de instruction tuning (formato chat)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SYSTEM = (
    "Você é um assistente médico do hospital, treinado com protocolos internos. "
    "Nunca prescreva sem validação humana e sempre cite a fonte interna utilizada."
)


def _example(question: str, answer: str, source: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": f"{answer.strip()}\n\nFonte: {source}"},
        ]
    }


def build_sft_records(
    faqs: list[dict[str, Any]],
    protocols: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Gera exemplos de conversa a partir de FAQs e protocolos.

    * FAQs -> pergunta/resposta direta;
    * Protocolos -> pergunta sintética de resumo por título;
    * remove duplicatas pelo conteúdo da resposta.
    """
    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    for faq in faqs:
        question = str(faq.get("question", "")).strip()
        answer = str(faq.get("answer", "")).strip()
        source = str(faq.get("source", faq.get("id", "base interna")))
        if not question or not answer:
            continue
        key = f"{question}|{answer}"
        if key in seen:
            continue
        seen.add(key)
        records.append(_example(question, answer, source))

    for protocol in protocols or []:
        title = str(protocol.get("title", "")).strip()
        text = str(protocol.get("text", "")).strip()
        source = str(protocol.get("source", protocol.get("id", "protocolo interno")))
        if not title or not text:
            continue
        question = f"Qual é a conduta resumida do protocolo '{title}'?"
        key = f"{question}|{text}"
        if key in seen:
            continue
        seen.add(key)
        records.append(_example(question, text, source))

    return records


def save_sft(records: list[dict[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
