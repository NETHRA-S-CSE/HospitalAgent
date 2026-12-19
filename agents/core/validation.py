"""Detach nested internal models at agent and orchestration boundaries."""

from pydantic import BaseModel


def detached(value):
    """Rebuild nested model inputs without trusting prior validation or serialization."""
    if isinstance(value, BaseModel):
        value = dict(value)
    if isinstance(value, dict):
        # Pydantic boolean Literals otherwise accept integer substitutes.
        for key in ("synthetic_only", "execution_performed", "executable",
                    "resource_change_requires_approval", "backend_revalidation_required",
                    "optimization_performed", "hypothetical"):
            if key in value and type(value[key]) is not bool:
                raise ValueError("Safety flags must be booleans.")
        return {key: detached(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [detached(item) for item in value]
    return value
