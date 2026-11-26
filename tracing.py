"""Optional tracing: LangSmith in the cloud, or Phoenix on this computer as the fallback.

LANGSMITH_TRACING=true sends traces to LangSmith when it is reachable, and to Phoenix when it is
not. PHOENIX_TRACING=true sends them to Phoenix only. Start Phoenix with the command in README.
"""

import logging
import os
import urllib.request

from config import settings

log = logging.getLogger("uvicorn.error")  # printed by uvicorn, and by the logging defaults


def is_reachable(url: str, timeout: float = 3) -> bool:
    """Tell whether a URL answers at all."""
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except OSError:
        return False


def enable_tracing(project: str | None = None) -> str:
    """Turn tracing on as the settings ask. Return "langsmith", "phoenix" or "off".

    LangSmith reads its settings from the environment, while ours come from .env, so the call
    copies them over. Programs call this once at startup; tests never call it for real.
    """
    project = project or settings.langsmith_project
    key = settings.langsmith_api_key.get_secret_value()
    if settings.langsmith_tracing and not settings.phoenix_tracing:
        if not key:
            log.warning("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is empty")
        elif is_reachable(f"{settings.langsmith_endpoint}/info"):
            os.environ |= {
                "LANGSMITH_TRACING": "true",
                "LANGSMITH_TRACING_MODE": "langsmith",
                "LANGSMITH_API_KEY": key,
                "LANGSMITH_ENDPOINT": settings.langsmith_endpoint,
                "LANGSMITH_PROJECT": project,
            }
            return "langsmith"
        else:
            log.warning("LangSmith is not reachable, trying Phoenix")
    if not (settings.langsmith_tracing or settings.phoenix_tracing):
        return "off"
    if not is_reachable(settings.phoenix_url):
        log.warning("Phoenix is not running at %s: tracing is off", settings.phoenix_url)
        return "off"
    os.environ |= {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_TRACING_MODE": "otel",  # OpenTelemetry only, nothing goes to LangSmith
        "OTEL_EXPORTER_OTLP_ENDPOINT": settings.phoenix_url,
        # Set, so that LangSmith does not attach its API key to the requests.
        "OTEL_EXPORTER_OTLP_HEADERS": f"x-project={project}",
        "OTEL_SERVICE_NAME": project,
    }
    return "phoenix"
