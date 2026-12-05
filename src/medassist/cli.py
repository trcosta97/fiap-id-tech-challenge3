"""CLI do assistente médico.

Exemplos:
    PYTHONPATH=src python -m medassist.cli demo
    PYTHONPATH=src python -m medassist.cli ask --patient P0001 --question "..."
    PYTHONPATH=src python -m medassist.cli prepare-data
    PYTHONPATH=src python -m medassist.cli evaluate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from medassist.agent import MedicalAssistant
from medassist.config import get_settings
from medassist.data import load_jsonl, prepare_records, write_jsonl
from medassist.finetuning.dataset import build_sft_records
from medassist.logging_config import configure_logging
from medassist.rag import build_knowledge_base

DEFAULT_QUESTION = (
    "Paciente com febre e hipotensão, quais exames priorizar e qual protocolo seguir?"
)


def _assistant() -> MedicalAssistant:
    settings = get_settings()
    configure_logging(settings.log_level)
    return MedicalAssistant(settings)


def _print_response(response: dict[str, Any]) -> None:
    print(f"\nrun_id: {response['run_id']} | status: {response['status']}")
    print(f"fontes: {', '.join(response['sources']) or 'nenhuma'}")
    if response["pending_exams"]:
        print("exames pendentes: " + ", ".join(e.get("name", "?") for e in response["pending_exams"]))
    for alert in response.get("alerts", []):
        print(f"⚠️ {alert}")
    safety = response.get("safety", {})
    print(f"validação humana obrigatória: {response['requires_human_review']}")
    for reason in safety.get("reasons", []):
        print(f"  - {reason}")
    print("\n--- Resposta ---\n")
    print(response["answer"])


def cmd_demo(args: argparse.Namespace) -> int:
    assistant = _assistant()
    response = assistant.ask(
        args.question, args.patient, approved_by=args.approve_by if args.approve else None
    )
    print(f"engine: {assistant.engine} | llm: {assistant.ctx.llm.name}")
    _print_response(response)
    print(f"\nAuditoria: {get_settings().audit_log_path}")
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    settings = get_settings()
    output_dir = Path(args.output_dir) if args.output_dir else settings.data_dir / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    faqs = load_jsonl(Path(args.faqs) if args.faqs else settings.faqs_path)
    protocols = load_jsonl(settings.protocols_path)

    clean_faqs = prepare_records(faqs, required_fields=("question", "answer"))
    clean_protocols = prepare_records(protocols, required_fields=("title", "text"))

    write_jsonl(output_dir / "faqs.jsonl", clean_faqs)
    write_jsonl(output_dir / "protocols.jsonl", clean_protocols)

    sft = build_sft_records(clean_faqs, clean_protocols)
    write_jsonl(output_dir / "sft_train.jsonl", sft)

    print(f"FAQs curadas/anonimizadas: {len(clean_faqs)}")
    print(f"Protocolos curados/anonimizados: {len(clean_protocols)}")
    print(f"Exemplos de fine-tuning (chat): {len(sft)}")
    print(f"Saída: {output_dir}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    settings = get_settings()
    kb = build_knowledge_base(settings.protocols_path, settings.faqs_path)
    questions = load_jsonl(settings.data_dir / "synthetic" / "eval_questions.jsonl")
    hits = 0
    for item in questions:
        results = kb.search(item["question"], top_k=args.top_k)
        found = {r.document.id for r in results}
        hit = item["expected_source_id"] in found
        hits += int(hit)
        print(f"[{'OK ' if hit else 'MISS'}] {item['id']}: {item['question'][:70]}")
    total = len(questions) or 1
    print(f"\nHit@{args.top_k}: {hits}/{len(questions)} ({hits / total:.1%})")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from medassist.finetuning.train_lora import main as train_main

    train_main(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medassist", description="Assistente médico (FIAP Tech Challenge - Fase 3)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Executa o fluxo completo com dados sintéticos")
    demo.add_argument("--question", default=DEFAULT_QUESTION)
    demo.add_argument("--patient", default="P0001")
    demo.add_argument("--approve", action="store_true", help="Simula validação humana")
    demo.add_argument("--approve-by", default="Dr(a). Validador(a)")
    demo.set_defaults(func=cmd_demo)

    ask = sub.add_parser("ask", help="Pergunta clínica contextualizada")
    ask.add_argument("--question", required=True)
    ask.add_argument("--patient", required=True)
    ask.add_argument("--approve", action="store_true")
    ask.add_argument("--approve-by", default=None)
    ask.set_defaults(func=cmd_demo)

    prepare = sub.add_parser("prepare-data", help="Anonimiza, cura e gera dataset de SFT")
    prepare.add_argument("--faqs", default=None, help="JSONL de FAQs de entrada")
    prepare.add_argument("--output-dir", default=None)
    prepare.set_defaults(func=cmd_prepare_data)

    evaluate = sub.add_parser("evaluate", help="Avalia recuperação (hit@k) na base de protocolos")
    evaluate.add_argument("--top-k", type=int, default=3)
    evaluate.set_defaults(func=cmd_evaluate)

    train = sub.add_parser("train", help="Fine-tuning LoRA do modelo base")
    train.add_argument("--dataset", default=None)
    train.add_argument("--base-model", default=None)
    train.add_argument("--output-dir", default=None)
    train.add_argument("--epochs", type=int, default=1)
    train.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
