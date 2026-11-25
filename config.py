"""Project settings, read from environment variables and `.env`."""

from pathlib import Path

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


settings = Settings()
