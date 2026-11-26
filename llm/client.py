"""Call the configured provider with a cache, a rate limit and retries."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from langsmith import traceable

from config import settings
from llm.base import LLMError, LLMProvider, RetryableError


class LLM:
    """Wrap a provider. Cached answers cost no request and no waiting.

    Not thread-safe: the API answers one question at a time.
    """

    def __init__(
        self,
        provider: LLMProvider,
        cache_dir: Path,
        requests_per_minute: int,
        attempts: int = 5,
    ):
        self.provider = provider
        self.cache_dir = cache_dir
        self.interval = 60 / requests_per_minute
        self.attempts = attempts
        self.next_request = 0.0
        # Running totals: requests, cache_hits, input_tokens, output_tokens, failures.
        self.stats: Counter[str] = Counter()

    @traceable(run_type="llm", name="llm")
    def generate(self, prompt: str) -> str:
        """Return the cached answer, or ask the provider and cache what it says."""
        key = hashlib.sha256(f"{self.provider.name}\n{prompt}".encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.stats["cache_hits"] += 1
            return json.loads(path.read_text(encoding="utf-8"))["answer"]
        answer = self._request(prompt)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        entry = {"model": self.provider.name, "prompt": prompt, "answer": answer}
        part.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        part.replace(path)
        return answer

    def _request(self, prompt: str) -> str:
        """Ask the provider, spacing requests out and retrying with growing delays."""
        for attempt in range(1, self.attempts + 1):
            time.sleep(max(0.0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + self.interval
            self.stats["requests"] += 1
            self.provider.last_usage = None
            try:
                answer = self.provider.generate(prompt)
            except RetryableError:
                self.stats["failures"] += 1
                if attempt == self.attempts:
                    raise
                time.sleep(5 * 2 ** (attempt - 1))
                continue
            except LLMError:
                self.stats["failures"] += 1
                raise
            if self.provider.last_usage:
                self.stats["input_tokens"] += self.provider.last_usage[0]
                self.stats["output_tokens"] += self.provider.last_usage[1]
            return answer
        raise AssertionError("unreachable")


def load_llm() -> LLM:
    """Create the LLM named by LLM_PROVIDER."""
    if settings.llm_provider != "gemini":
        raise LLMError(f"LLM_PROVIDER={settings.llm_provider!r} is not available, use gemini")
    # Imported here so that other providers never need Gemini's SDK.
    from llm.gemini import GeminiProvider

    provider = GeminiProvider(settings.gemini_api_key.get_secret_value(), settings.gemini_model)
    return LLM(provider, settings.data_dir / "llm_cache", settings.llm_max_requests_per_minute)
