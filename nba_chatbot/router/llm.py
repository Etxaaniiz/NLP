"""LocalLLM: wrapper minimo sobre Hugging Face transformers.

- 100% local (sin API keys ni cuota).
- Carga perezosa: ``transformers`` y ``torch`` se importan al instanciar.
- Soporta el chat template del tokenizer (Qwen, Llama, Mistral, Phi, etc.).
- Autodetecta GPU (cuda/mps/cpu).

Modelo recomendado por defecto: ``Qwen/Qwen2.5-1.5B-Instruct``
- Multilingue (entiende y genera espa\u00f1ol bien)
- ~3 GB en fp16, cabe en T4 con margen para embeddings
- Apache-2.0 (no requiere token de Hugging Face)

Para mejor calidad: ``Qwen/Qwen2.5-3B-Instruct`` (~6 GB fp16, sigue en T4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional


DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class LLMConfig:
    """Configuracion del LLM local."""

    model_name: str = DEFAULT_LLM_MODEL
    device: Optional[str] = None  # None = autodetect
    dtype: str = "auto"            # "auto" | "float16" | "bfloat16" | "float32"
    max_new_tokens: int = 384
    temperature: float = 0.2
    top_p: float = 0.9
    do_sample: bool = False        # respuestas mas deterministas
    trust_remote_code: bool = False


def _import_transformers():
    try:
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as e:
        raise ImportError(
            "transformers/torch no estan instalados. Instala con: "
            "pip install transformers torch accelerate"
        ) from e
    return torch, AutoModelForCausalLM, AutoTokenizer


def _resolve_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _resolve_dtype(name: str, device: str):
    import torch  # type: ignore

    if name == "auto":
        if device in ("cuda", "mps"):
            return torch.float16
        return torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


class LocalLLM:
    """Wrapper sobre HF transformers para chat de un solo turno.

    Uso:
        >>> llm = LocalLLM(LLMConfig())
        >>> answer = llm.generate(system="Eres un asistente...", user="Hola")
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        torch, AutoModelForCausalLM, AutoTokenizer = _import_transformers()

        self.device = _resolve_device(self.config.device)
        self.dtype = _resolve_dtype(self.config.dtype, self.device)

        print(
            f"[LocalLLM] cargando '{self.config.model_name}' "
            f"device={self.device} dtype={str(self.dtype).rsplit('.', 1)[-1]}..."
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=self.dtype,
            device_map=self.device if self.device != "mps" else None,
            trust_remote_code=self.config.trust_remote_code,
        )
        if self.device == "mps":
            self.model.to("mps")
        self.model.eval()
        print(f"[LocalLLM] listo (eos_token_id={self.tokenizer.eos_token_id})")

    def generate(
        self,
        system: str,
        user: str,
        *,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        do_sample: Optional[bool] = None,
    ) -> str:
        """Genera una respuesta usando el chat template del tokenizer."""
        import torch  # type: ignore

        messages: List[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "do_sample": (
                do_sample if do_sample is not None else self.config.do_sample
            ),
            "temperature": temperature if temperature is not None else self.config.temperature,
            "top_p": self.config.top_p,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        # quitar el prompt original; quedarnos solo con lo generado
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()
