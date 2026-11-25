"""Gemini provider, using the google-genai SDK."""

import httpx
import httpx2
from google import genai
from google.genai import errors, types

from llm.base import LLMError, RetryableError

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


class GeminiProvider:
    """Call one Gemini model."""

    def __init__(self, api_key: str, model: str):
        if not api_key or not model:
            raise LLMError("Set GEMINI_API_KEY and GEMINI_MODEL in .env")
        self.name = f"gemini:{model}"
        self.model = model
        self.client = genai.Client(
            # Passed explicitly, so the SDK never falls back to GOOGLE_API_KEY.
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(timeout=120_000),  # milliseconds
        )

    def generate(self, prompt: str) -> str:
        """Return the model's answer to the prompt."""
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0),
            )
        except errors.APIError as error:
            kind = RetryableError if error.code in RETRYABLE_CODES else LLMError
            raise kind(f"Gemini: {error}") from error
        except (httpx.TransportError, httpx2.TransportError) as error:
            raise RetryableError(f"Gemini: {error}") from error
        if not response.text:
            raise LLMError("Gemini returned no text")
        return response.text
