"""Supabase JWT signature, issuer, audience, and expiry verification."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jwt
from fastapi import HTTPException, status as http_status
from jwt import ExpiredSignatureError, PyJWKClient, PyJWTError

from backend import config as backend_config

ASYMMETRIC_ALGORITHMS = ("ES256", "ES384", "RS256", "RS384", "EdDSA")


@dataclass(frozen=True)
class VerifiedTokenClaims:
    """Validated identity claims extracted from a Supabase access JWT."""

    user_id: str
    email: str | None
    full_name: str | None


@lru_cache(maxsize=4)
def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    """Return a cached PyJWKClient instance per JWKS endpoint URL."""
    return PyJWKClient(jwks_url, cache_keys=True, lifespan=300)


def _extract_display_name(payload: dict[str, Any]) -> str | None:
    """Extract optional user display name from claims without trusting privilege metadata."""
    user_meta = payload.get("user_metadata")
    if isinstance(user_meta, dict):
        for key in ("full_name", "name"):
            value = user_meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:160]
    return None


def verify_supabase_jwt(token: str) -> VerifiedTokenClaims:
    """Verify a Supabase JWT signature, audience, issuer, and expiration."""
    settings = backend_config.settings
    jwks_url = settings.effective_supabase_jwks_url
    jwt_secret = settings.supabase_jwt_secret

    if not jwks_url and not jwt_secret:
        raise HTTPException(
            status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase authentication is not configured on the backend.",
        )

    try:
        header = jwt.get_unverified_header(token)
        alg = str(header.get("alg", "")).strip()
        if not alg or alg.lower() == "none":
            raise HTTPException(
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token algorithm.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        decode_kwargs: dict[str, Any] = {
            "audience": settings.supabase_jwt_audience,
            "options": {"require": ["sub", "exp"]},
        }
        if settings.supabase_url:
            decode_kwargs["issuer"] = f"{settings.supabase_url.rstrip('/')}/auth/v1"

        if alg.startswith("HS"):
            if not jwt_secret:
                raise HTTPException(
                    status_code=http_status.HTTP_401_UNAUTHORIZED,
                    detail="HS256 token verification secret is not configured.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            payload = jwt.decode(
                token,
                jwt_secret,
                algorithms=[alg],
                **decode_kwargs,
            )
        else:
            if not jwks_url:
                raise HTTPException(
                    status_code=http_status.HTTP_401_UNAUTHORIZED,
                    detail="SUPABASE_URL / JWKS URL is required to verify asymmetric JWTs.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            signing_key = _get_jwks_client(jwks_url).get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=list(ASYMMETRIC_ALGORITHMS),
                **decode_kwargs,
            )
    except HTTPException:
        raise
    except ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except PyJWTError as exc:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    sub = str(payload.get("sub", "")).strip()
    if not sub:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Token is missing subject claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_email = payload.get("email")
    email = str(raw_email).strip().lower() if isinstance(raw_email, str) and raw_email.strip() else None

    return VerifiedTokenClaims(
        user_id=sub,
        email=email,
        full_name=_extract_display_name(payload),
    )

