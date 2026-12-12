"""
gemini_llm.py
Gemini LLM API
"""
from google import genai
from google.genai import types
from dotenv import load_dotenv

from .base import BaseLLM


GEMINI_MODEL = "gemini-3.6-flash"

class GeminiLLM(BaseLLM):

    def __init__(
        self,
        model=GEMINI_MODEL,
        api_key=None,
        temperature=0.2,
        max_output_tokens=2048
    ):
        load_dotenv()
        self.client = genai.Client()
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(self, prompt):
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens
            )
        )

        if response.text is None:
            raise RuntimeError("Gemini returned no text response")

        return response.text

    def close(self):
        self.client.close()
