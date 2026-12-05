"""Camada de acesso à LLM.

Providers suportados:

* ``stub``        -> offline, extrativo, usado na demo e nos testes;
* ``ollama``      -> modelo local via LangChain/Ollama;
* ``huggingface`` -> modelo base ou adaptador LoRA treinado localmente.

O assistente sempre injeta o contexto recuperado e exige citação de fontes,
independentemente do provider.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from medassist.config import Settings
from medassist.logging_config import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "Você é um assistente médico de apoio à decisão, treinado com protocolos internos do hospital. "
    "Regras: (1) nunca prescreva medicamentos, doses ou posologia; (2) apresente hipóteses, não "
    "diagnósticos definitivos; (3) cite explicitamente as fontes internas usadas; (4) responda em "
    "português do Brasil, de forma objetiva e estruturada; (5) quando faltar informação, diga o que "
    "precisa ser coletado."
)


class BaseLLM(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, *, system: str, user: str, context: str) -> str:
        """Gera a resposta do assistente."""


class StubLLM(BaseLLM):
    """LLM extrativa determinística para demo offline (sem download de modelo).

    Não inventa conteúdo: resume os trechos recuperados e lista as fontes.
    Serve como baseline para comparar com o modelo fine-tunado.
    """

    name = "stub-extractive"

    def complete(self, *, system: str, user: str, context: str) -> str:
        if not context.strip():
            return (
                "Não encontrei protocolo interno que responda diretamente a esta pergunta. "
                "Recomendo consultar o time responsável e registrar a lacuna na base de conhecimento."
            )
        blocks = [block.strip() for block in context.split("---") if block.strip()]
        bullets: list[str] = []
        sources: list[str] = []
        for block in blocks[:4]:
            header, _, body = block.partition("\n")
            sources.append(header.removeprefix("FONTE ").split(" (score")[0])
            summary = " ".join(body.split())
            sentences = summary.split(". ")
            bullets.append(f"- {sentences[0].strip().rstrip('.')}.")
        source_list = "; ".join(sources)
        return (
            "Com base nos protocolos internos recuperados, os pontos aplicáveis são:\n"
            + "\n".join(bullets)
            + "\n\nPróximos passos sugeridos: revisar exames pendentes, aplicar o protocolo "
            "correspondente e confirmar a conduta com o médico assistente.\n\n"
            f"Fontes consultadas: {source_list}."
        )


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        from langchain_ollama import ChatOllama

        self._client = ChatOllama(base_url=base_url, model=model, temperature=0.1)
        self.name = f"ollama:{model}"

    def complete(self, *, system: str, user: str, context: str) -> str:
        prompt = (
            f"{system}\n\nCONTEXTO RECUPERADO:\n{context}\n\n"
            f"PERGUNTA CLÍNICA:\n{user}\n\nRESPOSTA (com fontes):"
        )
        response = self._client.invoke(prompt)
        return str(response.content).strip()


class HuggingFaceLLM(BaseLLM):
    name = "huggingface"

    def __init__(self, model_name_or_path: str, adapter_path: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(self._device)
        model.eval()
        self._model = model
        suffix = f"+lora:{adapter_path}" if adapter_path else ""
        self.name = f"hf:{model_name_or_path}{suffix}"

    def complete(self, *, system: str, user: str, context: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Protocolos:\n{context}\n\nPergunta: {user}"},
        ]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self._device)
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


def get_llm(settings: Settings) -> BaseLLM:
    provider = settings.llm_provider
    try:
        if provider == "ollama":
            return OllamaLLM(settings.ollama_base_url, settings.ollama_model)
        if provider == "huggingface":
            adapter = str(settings.llm_adapter_path) if settings.llm_adapter_path else None
            return HuggingFaceLLM(settings.llm_model, adapter_path=adapter)
    except ImportError as exc:  # fallback seguro para a demo
        logger.warning(
            "Provider %s indisponível (%s); usando StubLLM.",
            provider,
            exc,
            extra={"extra_data": {"provider": provider}},
        )
    return StubLLM()
