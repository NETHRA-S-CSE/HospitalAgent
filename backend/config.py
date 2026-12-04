"""Application configuration for the HospitalAgent FastAPI backend.

Loads environment variables from a local `.env` file (if present) using
`python-dotenv` and exposes typed default settings for the backend.
"""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

# Load `.env` from the repository root if it exists (safe no-op otherwise).
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Convert common string representations into a boolean."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated list of CORS origins."""
    if not value:
        return ("http://localhost:5173", "http://127.0.0.1:5173")
    return tuple(origin.strip() for origin in value.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    """Central configuration settings for the HospitalAgent backend."""

    app_name: str = "HospitalAgent API"
    app_description: str = "Backend API for HospitalAgent"
    app_version: str = "1.0.0"
    app_env: str = "development"
    debug: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    database_url: str = (
        "postgresql+psycopg2://postgres:postgres@localhost:5432/hospital_agent"
    )

    @classmethod
    def from_env(cls) -> "Settings":
        """Build a Settings instance from environment variables."""
        return cls(
            app_name=os.getenv("APP_NAME", "HospitalAgent API"),
            app_description=os.getenv("APP_DESCRIPTION", "Backend API for HospitalAgent"),
            app_version=os.getenv("APP_VERSION", "1.0.0"),
            app_env=os.getenv("APP_ENV", "development"),
            debug=_parse_bool(os.getenv("DEBUG"), default=True),
            host=os.getenv("HOST", "127.0.0.1"),
            port=int(os.getenv("PORT", "8000")),
            cors_origins=_parse_origins(os.getenv("CORS_ORIGINS")),
            database_url=os.getenv(
                "DATABASE_URL",
                "postgresql+psycopg2://postgres:postgres@localhost:5432/hospital_agent",
            ),
        )


settings = Settings.from_env()

