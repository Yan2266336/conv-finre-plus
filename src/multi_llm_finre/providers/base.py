from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

from ..schemas import GenerationConfig


class BaseLLMProvider(ABC):
    def __init__(self, model_name: str, generation: GenerationConfig):
        self.model_name = model_name
        self.generation = generation

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        raise NotImplementedError
