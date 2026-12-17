"""Runtime settings, read from environment variables (prefix VA_)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VA_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://postgres@localhost:5432/vocal_atlas"
    redis_url: str = "redis://localhost:6379/0"

    # Storage: "local" keeps files under data_dir; "s3" uses an S3-compatible bucket (MinIO in dev).
    storage_backend: str = "local"
    data_dir: Path = Path("./data")
    s3_endpoint: str | None = None
    s3_bucket: str = "vocal-atlas"
    s3_access_key: str | None = None
    s3_secret_key: str | None = None

    # Run queued jobs inline (tests, single-process demo). Off in production.
    sync_jobs: bool = False

    # Default encoder for new projects: "mel" (CPU, built in), "perch2", "aves".
    default_encoder: str = "mel"
    # AVES weights (torchaudio HuBERT port). Override if you mirror them elsewhere.
    aves_model_url: str = (
        "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.pt"
    )
    aves_config_url: str = (
        "https://storage.googleapis.com/esp-public-files/ported_aves/"
        "aves-base-bio.torchaudio.model_config.json"
    )

    # Optional video-language model for suggested context labels (OpenAI-compatible chat API).
    vlm_api_base: str | None = None
    vlm_api_key: str | None = None
    vlm_model: str | None = None

    # Scheduler: how often global steps (re-cluster, retrain, sequences) are considered.
    schedule_interval_s: int = 300

    cors_origins: str = "*"


@lru_cache
def get_settings() -> Settings:
    return Settings()
