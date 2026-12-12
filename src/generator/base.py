"""
base.py
Abstract class for LLM generation
"""
from abc import ABC, abstractmethod


class BaseLLM(ABC):

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass
