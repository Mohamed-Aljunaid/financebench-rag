import httpx2
import pytest
from google.genai import errors

from llm import client
from llm.base import LLMError, RetryableError
from llm.client import LLM
from llm.gemini import GeminiProvider


class FakeProvider:
    """Return or raise each result in turn."""

    def __init__(self, *results, name="fake:1"):
        self.name = name
        self.results = list(results)

    def generate(self, prompt):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def clock(monkeypatch):
    """Replace time by a fake clock and record the sleeps."""

    class Clock:
        now = 0.0
        sleeps = []

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds
            if seconds:
                self.sleeps.append(seconds)

    clock = Clock()
    clock.sleeps = []
    monkeypatch.setattr(client, "time", clock)
    return clock


def test_answers_are_cached_per_model(tmp_path, clock):
    assert LLM(FakeProvider("é one"), tmp_path, 10).generate("q") == "é one"
    assert LLM(FakeProvider(), tmp_path, 10).generate("q") == "é one"
    assert LLM(FakeProvider("two", name="fake:2"), tmp_path, 10).generate("q") == "two"


def test_requests_are_spaced_out(tmp_path, clock):
    llm = LLM(FakeProvider("a", "b"), tmp_path, 10)
    llm.generate("1")
    llm.generate("2")
    llm.generate("2")  # cached, so no wait
    assert clock.sleeps == [6.0]


def test_retries_with_growing_delays(tmp_path, clock):
    llm = LLM(FakeProvider(RetryableError(), RetryableError(), "ok"), tmp_path, 600)
    assert llm.generate("q") == "ok"
    assert clock.sleeps == [5, 10]


def test_gives_up_and_caches_nothing(tmp_path, clock):
    with pytest.raises(RetryableError):
        LLM(FakeProvider(*[RetryableError()] * 3), tmp_path, 600, attempts=3).generate("q")
    with pytest.raises(LLMError):
        LLM(FakeProvider(LLMError("bad key")), tmp_path, 600).generate("q")
    assert list(tmp_path.iterdir()) == []


def test_stats_count_requests_cache_hits_tokens_and_failures(tmp_path, clock):
    provider = FakeProvider(RetryableError(), "a", LLMError("bad"))
    real = provider.generate

    def generate(prompt):
        answer = real(prompt)
        provider.last_usage = (100, 7)
        return answer

    provider.generate = generate
    llm = LLM(provider, tmp_path, 600)
    llm.generate("q")
    llm.generate("q")
    with pytest.raises(LLMError):
        llm.generate("other")
    assert llm.stats == {
        "requests": 3,
        "failures": 2,
        "cache_hits": 1,
        "input_tokens": 100,
        "output_tokens": 7,
    }


def make_gemini(monkeypatch, result):
    provider = GeminiProvider("dummy-key", "some-model")

    def generate_content(**kwargs):
        if isinstance(result, Exception):
            raise result
        usage = type("Usage", (), {"prompt_token_count": 90, "candidates_token_count": 5,
                                    "thoughts_token_count": None})()
        return type("Response", (), {"text": result, "usage_metadata": usage})()

    monkeypatch.setattr(provider.client.models, "generate_content", generate_content)
    return provider


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "m", "status": "S"}})


def test_gemini_returns_text_and_token_use(monkeypatch):
    provider = make_gemini(monkeypatch, "hello")
    assert provider.generate("q") == "hello"
    assert provider.last_usage == (90, 5)


@pytest.mark.parametrize("error", [api_error(429), api_error(503), httpx2.ConnectError("down")])
def test_gemini_temporary_errors_are_retryable(monkeypatch, error):
    with pytest.raises(RetryableError):
        make_gemini(monkeypatch, error).generate("q")


@pytest.mark.parametrize("result", [api_error(400), api_error(403), None])
def test_gemini_other_failures_are_not_retryable(monkeypatch, result):
    with pytest.raises(LLMError) as caught:
        make_gemini(monkeypatch, result).generate("q")
    assert not isinstance(caught.value, RetryableError)


def test_gemini_uses_only_the_given_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "other-project")
    assert GeminiProvider("mine", "m").client._api_client.api_key == "mine"
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiProvider("", "m")


def test_unknown_provider_is_an_error(monkeypatch):
    monkeypatch.setattr(client.settings, "llm_provider", "nope")
    with pytest.raises(LLMError, match="nope"):
        client.load_llm()
