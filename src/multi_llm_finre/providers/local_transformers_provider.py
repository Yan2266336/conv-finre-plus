from __future__ import annotations

from typing import Dict, Optional

from ..schemas import GenerationConfig
from .base import BaseLLMProvider


class LocalTransformersProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str,
        generation: GenerationConfig,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        trust_remote_code: bool = False,
    ):
        super().__init__(model_name=model_name, generation=generation)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except Exception as e:
            raise ImportError("transformers and torch are required for provider='local_transformers'.") from e

        self._torch = torch
        dtype = torch_dtype
        if torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        elif torch_dtype == "float16":
            dtype = torch.float16
        elif torch_dtype == "float32":
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        prompt = (
            "<|system|>\n" + system_prompt.strip() + "\n"
            "<|user|>\n" + user_prompt.strip() + "\n"
            "<|assistant|>\n"
        )
        outputs = self.pipe(
            prompt,
            do_sample=self.generation.temperature > 0,
            temperature=max(self.generation.temperature, 1e-5),
            max_new_tokens=self.generation.max_output_tokens,
            return_full_text=False,
        )
        return outputs[0]["generated_text"]
