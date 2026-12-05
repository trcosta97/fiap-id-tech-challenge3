# Relatório técnico — Assistente Médico (Fase 3)

> **Status:** estrutura e pipeline implementados; seções marcadas com `TODO`
> devem ser preenchidas após o treino e a avaliação do modelo no ambiente do grupo.

## 1. Contexto e objetivo

O hospital já automatizava análises de exames e textos clínicos. Nesta fase, o
objetivo é criar um assistente de apoio à decisão clínica treinado com dados
internos, capaz de responder dúvidas de médicos com base em protocolos, e
orquestrar fluxos seguros (exames pendentes, sugestão de conduta, alertas) via
LangChain/LangGraph.

**Fora de escopo:** o assistente não realiza diagnóstico definitivo nem
prescrição autônoma. Toda conduta exige validação de um profissional habilitado.

## 2. Arquitetura da solução

```mermaid
flowchart LR
    A[Dados internos] --> B[Anonimização + curadoria]
    B --> C[Dataset de instrução]
    C --> D[Fine-tuning LoRA]
    D --> E[LLM customizada]
    F[(Protocolos/FAQs)] --> G[Recuperação RAG]
    H[(Prontuários)] --> G
    G --> E
    E --> I[Guardrails]
    I --> J[Validação humana]
    J --> K[Resposta com fontes]
    I --> L[(Trilha de auditoria)]
```

Diagramas detalhados: [`docs/diagrama_fluxo.md`](diagrama_fluxo.md).

## 3. Dados e privacidade

| Etapa | Implementação |
| :--- | :--- |
| Origem | Dados **sintéticos** em `data/synthetic/` (protocolos, FAQs, prontuários) |
| Anonimização | `medassist.security.anonymizer` — mascara CPF, CNS, telefone, e-mail, datas e nomes |
| Curadoria | Remoção de registros incompletos e duplicados (`medassist.data.curate`) |
| Dataset de treino | `medassist.finetuning.dataset.build_sft_records` gera formato chat |
| LGPD | Mapeamento de reidentificação não é persistido junto ao dataset |

Comando: `medassist prepare-data` → grava `data/processed/{faqs,protocols,sft_train}.jsonl`.

**TODO:** substituir/complementar os dados sintéticos por protocolos reais
anonimizados e validados pela equipe clínica.

## 4. Fine-tuning

- **Modelo base:** configurável em `BASE_MODEL` (padrão `meta-llama/Llama-3.2-1B-Instruct`).
- **Técnica:** LoRA (PEFT) supervisionado com TRL `SFTTrainer`.
- **Hiperparâmetros iniciais:** r=16, alpha=32, dropout=0.05, lr=2e-4,
  batch 1 com acumulação 8, 1 época, `max_seq_length=1024`.
- **Formato:** mensagens `system` / `user` / `assistant`, com fonte interna na resposta.
- **Saída:** `artifacts/lora-medassist/`.

```bash
medassist prepare-data
medassist train --epochs 1
```

**TODO:** registrar GPU utilizada, tempo de treino, curvas de loss e comparação
antes/depois. Avaliar também quantização 4-bit (QLoRA) caso falte VRAM.

## 5. Assistente e explainability

- **Recuperação:** `KnowledgeBase` TF-IDF como baseline offline; interface
  permite trocar por FAISS/Chroma com embeddings sem alterar o fluxo.
- **Contexto do paciente:** prontuário sintético é injetado no prompt junto aos
  trechos recuperados.
- **Fontes:** cada documento tem `id` e `source`; a resposta lista as citações
  (`[PROT-SEPSE-01] POP-SEPSE-2024-v3.pdf`).
- **Providers:** `stub` (offline), `ollama`, `huggingface` (modelo + adaptador LoRA).
- **LangChain:** usado no provider Ollama (`ChatOllama`); o desenho permanece
  compatível com chains LangChain para provedores adicionais.

## 6. Fluxo LangGraph

Sequência implementada em `medassist.agent`:

`intake → fetch_patient → check_pending_exams → [alert_team | —] →
retrieve_context → draft_answer → safety_review → human_approval → finalize`

- Nós recebem e devolvem `AssistantState`.
- Com `langgraph` instalado, o grafo é compilado como `StateGraph` com aresta
  condicional: exames críticos roteiam por `alert_team`; sem ele, o executor
  sequencial aplica a mesma regra (fallback para demo/testes).
- `human_approval` é o ponto de validação humana. Com `USE_INTERRUPT=true` e
  LangGraph, o grafo compila com `checkpointer` (MemorySaver) e
  `interrupt_before=["human_approval"]`; a execução pausa e retoma após
  `update_state` com o aprovador.

**TODO:** persistir checkpoints em armazenamento durável (ex.: SQLite/Postgres)
para retomar aprovações entre processos.

## 7. Segurança e auditoria

| Controle | Implementação |
| :--- | :--- |
| Sem prescrição | `Guardrails` bloqueia dose/posologia e anexa aviso de encaminhamento |
| Sem diagnóstico definitivo | Regex sinaliza linguagem categórica e exige revisão |
| Explainability | `requires_human_review` quando não há fontes |
| Validação humana | Status `pendente_validacao_humana` / `validado` |
| Logging | JSONL por run em `logs/audit.jsonl` (intake, retrieval, draft, safety, aprovação) |

Amostra de evento:

```json
{"ts":"2026-12-02T12:00:00+00:00","run_id":"a1b2c3","event":"safety_review","allowed":true,"requires_human_review":true,"reasons":["Resposta sem fonte recuperada: explainability incompleta."]}
```

## 8. Avaliação

### 8.1 Recuperação (baseline TF-IDF)

Comando: `medassist evaluate --top-k 3`, usando `data/synthetic/eval_questions.jsonl`.

| Métrica | Resultado atual |
| :--- | :--- |
| Hit@3 | **7/8 (87,5%)** |
| Consultas avaliadas | 8 |

**TODO:** ampliar o conjunto de avaliação e comparar TF-IDF vs embeddings.

### 8.2 Modelo fine-tunado (a preencher)

| Critério | Descrição | Resultado |
| :--- | :--- | :--- |
| Fidelidade | Resposta sustentada pelos trechos recuperados | TODO |
| Cobertura de fontes | % de respostas com citação | TODO |
| Segurança | % de prescrições bloqueadas em prompts adversariais | TODO |
| Qualidade clínica | Avaliação cega por médico (escala 1–5) | TODO |
| Latência | Tempo médio de resposta | TODO |

## 9. Limitações

- Dados sintéticos não representam a complexidade de um hospital real.
- O baseline TF-IDF não captura sinônimos médicos (ex.: "antibiótico" vs
  "antimicrobiano"); embeddings devem melhorar o recall.
- Guardrails por regex são uma primeira barreira; produção exige classificador
  dedicado e revisão contínua.
- Não há integração real com prontuário eletrônico (apenas JSON sintético).

## 10. Próximos passos

1. Treinar o adaptador LoRA e preencher as métricas da seção 8.2.
2. Trocar TF-IDF por embeddings + FAISS e reavaliar hit@k.
3. Persistir checkpoints de aprovação (`interrupt`) em armazenamento durável.
4. Gravar o vídeo demonstrativo (até 15 min) com logs e fluxo completo.

## 11. Reprodutibilidade

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,assistant]"
medassist prepare-data
medassist evaluate
medassist demo
pytest -q
```

## 12. Referências

- Tech Challenge Fase 3 — FIAP 8IADT (PDF do desafio).
- LangChain: <https://python.langchain.com/>
- LangGraph: <https://langchain-ai.github.io/langgraph/>
- PEFT/LoRA: <https://huggingface.co/docs/peft/>
- TRL SFTTrainer: <https://huggingface.co/docs/trl/>
