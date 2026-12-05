"""Pipeline de fine-tuning: curadoria -> formato chat -> treino LoRA."""

from medassist.finetuning.dataset import build_sft_records

__all__ = ["build_sft_records"]
