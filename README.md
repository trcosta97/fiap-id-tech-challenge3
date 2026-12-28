# Assistente Médico Inteligente — Tech Challenge Fase 3

Projeto do **Tech Challenge Fase 3 (FIAP Pós Tech — 8IADT)**: um assistente
virtual médico treinado com dados internos do hospital, com recuperação de
protocolos (RAG), fluxos de decisão orquestrados com **LangGraph** e controles de
**segurança, auditoria e explainability**.

> ⚠️ **Aviso:** este repositório usa dados **sintéticos** para fins acadêmicos.
> O assistente é apoio à decisão e **nunca substitui** avaliação médica. Não há
> prescrição autônoma: toda conduta exige validação de um profissional habilitado.

---

## Visão geral

O desafio pede quatro pilares, todos contemplados na estrutura:

| Requisito | Onde está |
| :--- | :--- |
| Fine-tuning de LLM com dados internos | `src/medassist/finetuning/` |
| Assistente com LangChain + consultas a prontuários | `src/medassist/agent/`, `src/medassist/rag/`, `src/medassist/llm/` |
| Segurança, logging e explainability | `src/medassist/security/`, `src/medassist/audit/` |
| Código modular + README | `src/medassist/`, este arquivo |

O fluxo completo funciona **offline** com a LLM extrativa `stub`, permitindo
demo e testes sem baixar modelos. Basta configurar um provider para usar LLM
local (Ollama) ou um adaptador LoRA treinado.

---

## Vídeo Apresentação

https://youtu.be/Usoos9WsGkY

---

## Arquitetura

```mermaid
flowchart LR
    Q[Pergunta do médico] --> AN[Anonimização]
    AN --> RAG[Recuperação de protocolos<br/>TF-IDF / vector store]
    PR[(Prontuário sintético)] --> CTX[Contexto do paciente]
    RAG --> LLM[LLM + prompt]
    CTX --> LLM
    LLM --> GR[Guardrails]
    GR --> HU[Validação humana]
    HU --> OUT[Resposta + fontes]
    AN & RAG & LLM & GR & HU --> AUD[(audit.jsonl)]
```

Fluxo LangGraph:

```mermaid
flowchart LR
    START --> intake --> fetch_patient --> check_pending_exams
    check_pending_exams -->|exame crítico| alert_team --> retrieve_context
    check_pending_exams -->|sem exame crítico| retrieve_context
    retrieve_context --> draft_answer --> safety_review --> human_approval --> finalize --> END
```

Mais detalhes em [`docs/diagrama_fluxo.md`](docs/diagrama_fluxo.md) e no
[relatório técnico](docs/relatorio_tecnico.md).

---

## Estrutura do repositório

```text
.
├── data/
│   ├── raw/                     # dados brutos (não versionados)
│   ├── processed/               # dataset anonimizado gerado pelo pipeline
│   └── synthetic/               # protocolos, FAQs, prontuários e avaliação
├── docs/
│   ├── diagrama_fluxo.md        # diagramas Mermaid
│   └── relatorio_tecnico.md     # relatório técnico (entregável)
├── src/medassist/
│   ├── agent/                   # estado, nós e grafo do assistente
│   ├── audit/                   # trilha de auditoria JSONL
│   ├── data/                    # preprocessing e curadoria
│   ├── finetuning/              # dataset SFT + treino LoRA
│   ├── llm/                     # providers: stub, Ollama, Hugging Face
│   ├── rag/                     # base de conhecimento e recuperação
│   ├── security/                # anonimização + guardrails
│   ├── cli.py                   # comandos `medassist`
│   ├── config.py                # configuração via .env
│   └── logging_config.py        # logs estruturados
├── tests/                       # pytest
├── .env.example
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## Instalação

Requisitos: **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,assistant]"
cp .env.example .env
```

O núcleo da demo funciona apenas com a biblioteca padrão. `langgraph`,
`langchain` e dependências de treino são opcionais (extras `assistant` e
`train`).

---

## Uso rápido

```bash
# demo completa (LLM stub offline + dados sintéticos)
medassist demo

# pergunta clínica contextualizada
medassist ask --patient P0001 \
  --question "Paciente com febre e hipotensão, quais exames priorizar?"

# simular validação humana
medassist demo --approve --approve-by "Dra. Ana"
```

Sem instalar o pacote, use `PYTHONPATH=src`:

```bash
PYTHONPATH=src python -m medassist.cli demo
```

Saída esperada (resumida):

```text
engine: langgraph | llm: stub-extractive
run_id: a5dff07f6d8a | status: pendente_validacao_humana
fontes: [PROT-SEPSE-01] POP-SEPSE-2024-v3.pdf
exames pendentes: Lactato, Hemoculturas
⚠️ Alerta à equipe assistencial: exames críticos pendentes — Lactato. Revisar imediatamente.
validação humana obrigatória: True
--- Resposta ---
Com base nos protocolos internos recuperados, os pontos aplicáveis são:
- Protocolo de sepse: reconhecimento e pacote inicial ...
⚠️ APOIO À DECISÃO CLÍNICA: ...
⏳ Pendente de validação por profissional habilitado.
```

> Sem `langgraph` instalado o motor cai para `sequential`, executando os mesmos
> nós (inclusive o ramo condicional de alerta).

---

## Comandos

| Comando | Descrição |
| :--- | :--- |
| `medassist demo [--approve]` | Executa o fluxo completo com dados sintéticos |
| `medassist ask --patient P0001 --question "..."` | Pergunta clínica contextualizada |
| `medassist prepare-data` | Anonimiza, cura e gera o dataset de fine-tuning |
| `medassist evaluate [--top-k 3]` | Mede hit@k da recuperação de protocolos |
| `medassist train [--epochs 1]` | Fine-tuning LoRA (requer extra `train`) |
| `make test` / `make lint` | Testes e qualidade de código |

---

## Dados e fine-tuning

```bash
medassist prepare-data
# data/processed/faqs.jsonl, protocols.jsonl, sft_train.jsonl

pip install -e ".[train]"
export BASE_MODEL=meta-llama/Llama-3.2-1B-Instruct
medassist train --epochs 1
# adaptador salvo em artifacts/lora-medassist/
```

O pipeline:

1. **Curadoria** — descarta registros incompletos/duplicados.
2. **Anonimização** — mascara CPF, CNS, telefone, e-mail, datas e nomes.
3. **Formato SFT** — pares `system`/`user`/`assistant` com fonte interna.
4. **LoRA** — `peft` + `trl.SFTTrainer` (r=16, alpha=32, lr=2e-4).

Para usar o modelo treinado:

```bash
# .env
LLM_PROVIDER=huggingface
LLM_MODEL=meta-llama/Llama-3.2-1B-Instruct
LLM_ADAPTER_PATH=artifacts/lora-medassist
```

Para um modelo local via Ollama:

```bash
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1
```

---

## Segurança, auditoria e explainability

- **Sem prescrição autônoma:** o `Guardrails` detecta dose/posologia e bloqueia
  a sugestão, encaminhando para validação humana.
- **Sem diagnóstico definitivo:** linguagem categórica é sinalizada.
- **Fontes obrigatórias:** toda resposta lista os documentos recuperados
  (`[PROT-SEPSE-01] POP-SEPSE-2024-v3.pdf`); ausência de fontes exige revisão.
- **Auditoria:** cada execução grava eventos em `logs/audit.jsonl`
  (`intake`, `retrieval`, `draft_answer`, `safety_review`, `human_approval`,
  `finalized`) com `run_id` e timestamp.
- **Alerta de exames críticos:** ramo condicional aciona `alert_team` e registra
  o alerta no estado/auditoria quando há exame pendente marcado como crítico.
- **Validação humana:** status `pendente_validacao_humana` até aprovação
  explícita. Com `USE_INTERRUPT=true` e LangGraph, o grafo pausa antes de
  `human_approval` e retoma após a aprovação.

---

## Avaliação

```bash
medassist evaluate --top-k 3
# Hit@3: 7/8 (87.5%) — baseline TF-IDF
```

O conjunto `data/synthetic/eval_questions.jsonl` cobre sepse, dor torácica,
TEV, pneumonia, AVC e stewardship. Após o treino, preencha as métricas de
fidelidade, segurança e qualidade clínica no
[relatório técnico](docs/relatorio_tecnico.md#8-avaliação).

---

## Testes

```bash
pytest -q
```

Cobrem anonimização, guardrails, recuperação e o fluxo ponta a ponta
(paciente inexistente, status de validação e trilha de auditoria).

---

## Limitações e próximos passos

- Dados sintéticos; integrar prontuário real anonimizado é trabalho futuro.
- Baseline TF-IDF; migrar para embeddings + FAISS/Chroma.
- Persistir checkpoints de aprovação (`interrupt`) em banco/estado durável.
- Gravar o vídeo demonstrativo de até 15 minutos.

## Entregáveis

- [x] Pipeline de fine-tuning (LoRA) e dataset anonimizado/sintético
- [x] Integração com LangChain/Ollama e fluxos LangGraph
- [x] Ramo condicional de alerta e `interrupt` opcional de aprovação
- [x] Logging, guardrails e explainability
- [x] README e relatório técnico (estrutura)
- [ ] Treino e avaliação do modelo no ambiente do grupo
- [ ] Vídeo demonstrativo

## Equipe

Preencher com os integrantes do grupo antes da entrega.
