# Instruções para agentes (OpenCode)

## Contexto do projeto

Tech Challenge Fase 3 (FIAP 8IADT): assistente médico com fine-tuning LoRA,
RAG, fluxo LangGraph, guardrails e auditoria. O código está em `src/medassist/`
e os dados sintéticos em `data/synthetic/`.

## Persistência entre sessões

Este repositório mantém anotações locais em `.session/` (ignorada pelo Git):

- **Ao iniciar:** leia `.session/state.md` e o topo de `.session/log.md`
  antes de planejar mudanças.
- **Ao encerrar uma sessão de trabalho:** atualize `.session/state.md` e
  adicione uma entrada datada em `.session/log.md` com objetivo, mudanças,
  comandos executados, resultados e próximo passo.

Não versione `.session/` e não grave segredos ou dados reais de pacientes nela.

## Comandos úteis

```bash
PYTHONPATH=src python -m medassist.cli demo
PYTHONPATH=src python -m medassist.cli evaluate
PYTHONPATH=src python -m medassist.cli prepare-data
pytest -q          # quando as dependências de dev estiverem instaladas
```

## Convenções

- Código e documentação em português (PT-BR), nomes de código em inglês.
- Sem dependências obrigatórias além da stdlib para a demo offline.
- Toda resposta clínica deve citar fontes e exigir validação humana.
