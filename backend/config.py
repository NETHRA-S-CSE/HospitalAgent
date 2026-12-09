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


def _parse_csv_lower(value: str | None) -> tuple[str, ...]:
    """Parse comma-separated values into lowercase unique entries."""
    if not value:
        return ()
    return tuple(item.strip().lower() for item in value.split(",") if item.strip())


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
    supabase_url: str = ""
    supabase_jwks_url: str = ""
    supabase_jwt_audience: str = "authenticated"
    supabase_jwt_secret: str = ""
    admin_bootstrap_emails: tuple[str, ...] = ()

    @property
    def effective_supabase_jwks_url(self) -> str:
        """Return explicit JWKS URL or derive it from SUPABASE_URL."""
        if self.supabase_jwks_url:
            return self.supabase_jwks_url
        if self.supabase_url:
            return f"{self.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
        return ""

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
            supabase_url=os.getenv("SUPABASE_URL", "").strip(),
            supabase_jwks_url=os.getenv("SUPABASE_JWKS_URL", "").strip(),
            supabase_jwt_audience=os.getenv("SUPABASE_JWT_AUDIENCE", "authenticated").strip(),
            supabase_jwt_secret=os.getenv("SUPABASE_JWT_SECRET", "").strip(),
            admin_bootstrap_emails=_parse_csv_lower(os.getenv("ADMIN_BOOTSTRAP_EMAILS")),
        )


settings = Settings.from_env()

