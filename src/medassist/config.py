"""Configuração central do projeto, carregada de variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    """Carrega .env se python-dotenv estiver disponível (dependência opcional)."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # demo offline sem dependências externas
        return
    load_dotenv(ROOT_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


def _env_opt_path(name: str) -> Path | None:
    value = os.getenv(name)
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


@dataclass(frozen=True)
class Settings:
    """Configurações imutáveis usadas por todos os módulos."""

    root_dir: Path
    data_dir: Path
    protocols_path: Path
    faqs_path: Path
    patients_path: Path
    audit_log_path: Path
    llm_provider: str
    llm_model: str
    llm_adapter_path: Path | None
    top_k: int
    min_retrieval_score: float
    require_human_approval: bool
    use_interrupt: bool
    log_level: str
    ollama_base_url: str
    ollama_model: str


@lru_cache
def get_settings() -> Settings:
    _load_dotenv()
    data_dir = _env_path("DATA_DIR", ROOT_DIR / "data")
    return Settings(
        root_dir=ROOT_DIR,
        data_dir=data_dir,
        protocols_path=_env_path("PROTOCOLS_PATH", data_dir / "synthetic" / "protocols.jsonl"),
        faqs_path=_env_path("FAQS_PATH", data_dir / "synthetic" / "faqs.jsonl"),
        patients_path=_env_path("PATIENTS_PATH", data_dir / "synthetic" / "patients.json"),
        audit_log_path=_env_path("AUDIT_LOG_PATH", ROOT_DIR / "logs" / "audit.jsonl"),
        llm_provider=os.getenv("LLM_PROVIDER", "stub").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "meta-llama/Llama-3.2-1B-Instruct"),
        llm_adapter_path=_env_opt_path("LLM_ADAPTER_PATH"),
        top_k=int(os.getenv("TOP_K", "4")),
        min_retrieval_score=float(os.getenv("MIN_RETRIEVAL_SCORE", "0.05")),
        require_human_approval=_env_bool("REQUIRE_HUMAN_APPROVAL", True),
        use_interrupt=_env_bool("USE_INTERRUPT", False),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
    )
