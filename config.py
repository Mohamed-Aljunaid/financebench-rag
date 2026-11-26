"""Project settings, read from environment variables and `.env`."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).parent


class Settings(BaseSettings):
    """Each field can be overridden by the upper-case env var of the same name."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    # Comma-separated; empty means all. Default: the 10 companies with the most questions.
    companies: str = (
        "PepsiCo,Amcor,Johnson & Johnson,3M,AMD,Best Buy,Boeing,"
        "American Express,MGM Resorts,Pfizer"
    )
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 16
    chroma_dir: Path = ROOT / "data" / "chroma"
    llm_provider: str = "gemini"
    llm_max_requests_per_minute: int = Field(default=10, gt=0)
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = ""
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "financebench-rag"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    phoenix_tracing: bool = False
    phoenix_url: str = "http://localhost:6006"


settings = Settings()
