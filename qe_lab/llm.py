from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str, *, n: int = 1, temperature: float = 0.2, max_tokens: int = 256) -> list[str]:
        ...


@dataclass
class EchoLLM:
    """A deterministic fallback for dry runs. It does not call a real model."""

    def generate(self, prompt: str, *, n: int = 1, temperature: float = 0.2, max_tokens: int = 256) -> list[str]:
        tail = " ".join(prompt.strip().split()[-80:])
        return [tail for _ in range(n)]


@dataclass
class OpenAILLM:
    model: str = "gpt-4o"

    def __post_init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def generate(self, prompt: str, *, n: int = 1, temperature: float = 0.2, max_tokens: int = 256) -> list[str]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return [(choice.message.content or "").strip() for choice in response.choices]


@dataclass
class HuggingFaceLLM:
    """Small local Hugging Face causal LM provider for CPU-friendly POCs."""

    model: str = "sshleifer/tiny-gpt2"

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        self._model = AutoModelForCausalLM.from_pretrained(self.model)
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def generate(self, prompt: str, *, n: int = 1, temperature: float = 0.2, max_tokens: int = 256) -> list[str]:
        encoded = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        do_sample = temperature > 0
        outputs: list[str] = []
        with self._torch.no_grad():
            for _ in range(n):
                generated = self._model.generate(
                    **encoded,
                    do_sample=do_sample,
                    temperature=max(temperature, 1e-5) if do_sample else None,
                    max_new_tokens=max_tokens,
                    pad_token_id=self._tokenizer.pad_token_id,
                )
                new_tokens = generated[0, encoded["input_ids"].shape[-1] :]
                outputs.append(self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
        return outputs


@dataclass
class VLLMLLM:
    model_path: str
    tensor_parallel_size: int = 1

    def __post_init__(self) -> None:
        from vllm import LLM

        self._SamplingParams = __import__("vllm").SamplingParams
        self._llm = LLM(self.model_path, tensor_parallel_size=self.tensor_parallel_size)

    def generate(self, prompt: str, *, n: int = 1, temperature: float = 0.2, max_tokens: int = 256) -> list[str]:
        params = self._SamplingParams(
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=1.1,
        )
        output = self._llm.generate(prompt, params)[0]
        return [item.text.strip() for item in output.outputs]


def build_llm(provider: str, model: str | None = None, tensor_parallel_size: int = 1) -> LLMClient:
    provider = provider.lower()
    if provider == "echo":
        return EchoLLM()
    if provider == "openai":
        return OpenAILLM(model=model or "gpt-4o")
    if provider in {"hf", "huggingface"}:
        return HuggingFaceLLM(model=model or "sshleifer/tiny-gpt2")
    if provider == "vllm":
        if not model:
            raise ValueError("--llm_model is required when --llm_provider=vllm")
        return VLLMLLM(model_path=model, tensor_parallel_size=tensor_parallel_size)
    raise ValueError(f"Unsupported LLM provider: {provider}")
