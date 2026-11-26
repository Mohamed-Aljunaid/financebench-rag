"""What every LLM provider must offer."""

from typing import Protocol


class LLMError(Exception):
    """The provider failed and trying again will not help."""


class RetryableError(LLMError):
    """The provider failed in a way that may pass, such as a rate limit."""


class LLMProvider(Protocol):
    """A model that turns a prompt into text. Failures must be raised as LLMError."""

    name: str  # provider and model, part of the cache key
    # Tokens (input, output) of the last request; providers that cannot tell leave it None.
    last_usage: tuple[int, int] | None

    def generate(self, prompt: str) -> str: ...
