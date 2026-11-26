"""Optional LangSmith tracing, switched on with LANGSMITH_TRACING=true in .env."""

import logging
import os

from config import settings

log = logging.getLogger(__name__)


def enable_tracing(project: str | None = None) -> bool:
    """Turn on LangSmith tracing if it is asked for and a key is set. Return whether it is on.

    LangSmith reads its settings from the environment, while ours come from .env, so the call
    copies them over. Programs call this once at startup; tests never do.
    """
    if not settings.langsmith_tracing:
        return False
    key = settings.langsmith_api_key.get_secret_value()
    if not key:
        log.warning("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is empty: tracing stays off")
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = key
    os.environ["LANGSMITH_PROJECT"] = project or settings.langsmith_project
    return True
