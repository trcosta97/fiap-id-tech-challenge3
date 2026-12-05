"""Fine-tuning supervisionado com LoRA (QLoRA opcional).

Requer o extra ``train``:
    pip install -e ".[train]"

Uso:
    medassist train --dataset data/processed/sft_train.jsonl --epochs 1

O adaptador é salvo em ``artifacts/lora-medassist`` e pode ser carregado com
``LLM_PROVIDER=huggingface`` apontando ``LLM_MODEL`` para o modelo base.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from medassist.config import get_settings
from medassist.logging_config import get_logger

logger = get_logger(__name__)


def _format_example(example: dict, tokenizer) -> dict[str, str]:
    messages = example["messages"]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}


def train(args: argparse.Namespace) -> None:
    # imports tardios: só necessários no ambiente de treino
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from trl import SFTTrainer

    settings = get_settings()
    dataset_path = Path(args.dataset) if args.dataset else settings.data_dir / "processed" / "sft_train.jsonl"
    base_model = args.base_model or os.getenv("BASE_MODEL", settings.llm_model)
    output_dir = Path(args.output_dir) if args.output_dir else settings.root_dir / "artifacts" / "lora-medassist"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado: {dataset_path}. Rode `medassist prepare-data` primeiro."
        )
    if not os.getenv("HF_TOKEN") and "llama" in base_model.lower():
        logger.warning("Modelo LLaMA exige token/licença no Hugging Face (configure HF_TOKEN).")

    logger.info("Carregando dataset %s", dataset_path)
    dataset = load_dataset("json", data_files=str(dataset_path), split="train")

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        bf16=False,
        fp16=False,
        report_to="none",
    )

    formatted = dataset.map(lambda ex: _format_example(ex, tokenizer), remove_columns=dataset.column_names)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted,
        dataset_text_field="text",
        max_seq_length=1024,
        args=training_args,
    )
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Adaptador LoRA salvo em %s", output_dir)


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        parser = argparse.ArgumentParser(description="Fine-tuning LoRA do assistente médico")
        parser.add_argument("--dataset", default=None)
        parser.add_argument("--base-model", default=None)
        parser.add_argument("--output-dir", default=None)
        parser.add_argument("--epochs", type=int, default=1)
        args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
