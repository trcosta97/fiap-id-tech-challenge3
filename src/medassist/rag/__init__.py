"""Base de conhecimento e recuperação de protocolos (RAG).

Implementação padrão em TF-IDF puro (sem dependências) para que a demo rode
offline e para servir de baseline de avaliação. A interface ``KnowledgeBase``
é o ponto de troca para um vector store (FAISS/Chroma) no futuro.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medassist.data import load_jsonl

_TOKEN_RE = re.compile(r"[a-záéíóúâêôãõç0-9]{2,}")
_STOPWORDS = {
    "de", "da", "do", "das", "dos", "a", "o", "as", "os", "e", "em", "para",
    "com", "sem", "por", "que", "um", "uma", "se", "ao", "na", "no", "nos",
    "nas", "ou", "como", "mais", "menos", "sobre", "paciente",
    "exame", "exames", "protocolo", "protocolos", "seguir", "priorizar",
    "primeiro", "quais", "qual", "devo", "solicitar", "caso", "conduta",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str
    category: str = "protocolo"

    @property
    def content(self) -> str:
        return f"{self.title}\n{self.text}"


@dataclass
class RetrievedDocument:
    document: Document
    score: float

    def citation(self) -> str:
        return f"[{self.document.id}] {self.document.source}"


class KnowledgeBase:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self._tokens = [Counter(tokenize(d.content)) for d in documents]
        self._df = Counter()
        for tokens in self._tokens:
            self._df.update(tokens.keys())
        n = max(len(documents), 1)
        self._idf = {term: math.log((1 + n) / (1 + df)) + 1 for term, df in self._df.items()}

    @classmethod
    def from_jsonl(cls, path: Path) -> KnowledgeBase:
        docs = [
            Document(
                id=str(row.get("id", f"doc-{i}")),
                title=str(row.get("title", "")),
                text=str(row.get("text", "")),
                source=str(row.get("source", path.name)),
                category=str(row.get("category", "protocolo")),
            )
            for i, row in enumerate(load_jsonl(path))
        ]
        return cls(docs)

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        category: str | None = None,
    ) -> list[RetrievedDocument]:
        query_terms = Counter(tokenize(query))
        if not query_terms:
            return []
        scored: list[RetrievedDocument] = []
        for document, tokens in zip(self.documents, self._tokens):
            if category and document.category != category:
                continue
            score = 0.0
            for term, q_tf in query_terms.items():
                if term in tokens:
                    score += q_tf * tokens[term] * self._idf.get(term, 1.0) ** 2
            norm = math.sqrt(sum((tf * self._idf.get(t, 1.0)) ** 2 for t, tf in tokens.items())) or 1.0
            score /= norm
            if score >= min_score:
                scored.append(RetrievedDocument(document, round(score, 4)))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def build_knowledge_base(protocols_path: Path, faqs_path: Path | None = None) -> KnowledgeBase:
    documents = [
        Document(
            id=str(row.get("id", f"doc-{i}")),
            title=str(row.get("title", "")),
            text=str(row.get("text", "")),
            source=str(row.get("source", protocols_path.name)),
            category=str(row.get("category", "protocolo")),
        )
        for i, row in enumerate(load_jsonl(protocols_path))
    ]
    if faqs_path and Path(faqs_path).exists():
        faq_docs = [
            Document(
                id=str(row.get("id", f"faq-{i}")),
                title=str(row.get("question", row.get("title", ""))),
                text=str(row.get("answer", row.get("text", ""))),
                source=str(row.get("source", faqs_path.name)),
                category="faq",
            )
            for i, row in enumerate(load_jsonl(faqs_path))
        ]
        documents.extend(faq_docs)
    return KnowledgeBase(documents)


def compact_context(results: list[RetrievedDocument], max_chars: int = 2500) -> str:
    """Monta o bloco de contexto enviado ao prompt, com fontes explícitas."""
    chunks: list[str] = []
    used = 0
    for result in results:
        chunk = f"FONTE {result.citation()} (score {result.score:.3f})\n{result.document.content}"
        if used + len(chunk) > max_chars:
            break
        chunks.append(chunk)
        used += len(chunk)
    return "\n\n---\n\n".join(chunks)


def load_patients(path: Path) -> dict[str, dict[str, Any]]:
    import json

    with Path(path).open(encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(item["id"]): item for item in data}
