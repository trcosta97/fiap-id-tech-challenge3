PYTHON ?= python3
export PYTHONPATH := src

.PHONY: help install demo ask eval prepare-data train test lint clean

help:
	@echo "Alvos disponíveis:"
	@echo "  install      instala o projeto em modo editável (dev + assistant)"
	@echo "  demo         executa o fluxo completo com dados sintéticos"
	@echo "  eval         avalia recuperação (hit@k) dos protocolos"
	@echo "  prepare-data anonimiza, cura e gera o dataset de fine-tuning"
	@echo "  train        fine-tuning LoRA (requer extra 'train')"
	@echo "  test         executa a suíte de testes"
	@echo "  lint         executa ruff"

install:
	$(PYTHON) -m pip install -e ".[dev,assistant]"

demo:
	$(PYTHON) -m medassist.cli demo

ask:
	$(PYTHON) -m medassist.cli ask --patient P0001 --question "Quais exames priorizar na suspeita de sepse?"

eval:
	$(PYTHON) -m medassist.cli evaluate

prepare-data:
	$(PYTHON) -m medassist.cli prepare-data

train:
	$(PYTHON) -m medassist.cli train

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ artifacts/lora-medassist
