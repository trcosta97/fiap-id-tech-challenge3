# Diagramas do fluxo

## 1. Arquitetura geral

```mermaid
flowchart LR
    subgraph Dados
        A[Protocolos e FAQs<br/>sintéticos ou anonimizados] --> B[Preprocessing + Curadoria]
        B --> C[Dataset SFT<br/>formato chat]
        C --> D[Fine-tuning LoRA]
        D --> E[Adaptador do modelo]
    end

    subgraph Assistente
        F[Pergunta do médico] --> G[Anonimização]
        G --> H[Recuperação RAG<br/>TF-IDF / vector store]
        I[(Prontuário sintético)] --> J[Contexto do paciente]
        H --> K[LLM + prompt]
        J --> K
        E -.opcional.-> K
        K --> L[Guardrails<br/>sem prescrição / com fontes]
        L --> M[Validação humana]
        M --> N[Resposta + fontes]
    end

    subgraph Observabilidade
        O[(audit.jsonl)]
        G --> O
        H --> O
        K --> O
        L --> O
        M --> O
    end
```

## 2. Fluxo LangGraph

```mermaid
flowchart TD
    S([START]) --> N1[intake<br/>anonimiza pergunta]
    N1 --> N2[fetch_patient<br/>carrega prontuário]
    N2 --> N3[check_pending_exams<br/>lista exames pendentes]
    N3 -->|exame crítico| N3b[alert_team<br/>alerta à equipe]
    N3 -->|sem exame crítico| N4[retrieve_context<br/>RAG nos protocolos]
    N3b --> N4
    N4 --> N5[draft_answer<br/>LLM + contexto + fontes]
    N5 --> N6[safety_review<br/>guardrails]
    N6 --> N7[human_approval<br/>interrupt / validação]
    N7 --> N8[finalize<br/>auditoria]
    N8 --> E([END])

    classDef human fill:#fff3cd,stroke:#b8860b;
    class N7 human;
```

## 3. Decisão de segurança

```mermaid
flowchart TD
    A[Resposta gerada] --> B{Contém dose/prescrição?}
    B -- sim --> C[Bloquear sugestão<br/>requires_human_review = true]
    B -- não --> D{Diagnóstico definitivo?}
    D -- sim --> E[Reformular como hipótese<br/>requires_human_review = true]
    D -- não --> F{Possui fontes?}
    F -- não --> G[Flag explainability incompleta]
    F -- sim --> H[Resposta permitida]
    C --> I[Acrescentar disclaimer<br/>e encaminhar para validação]
    E --> I
    G --> I
    H --> I
```
