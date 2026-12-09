"""Strict .env loader that reads ONLY from the project's .env file (never machine env vars)."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


def load_project_env(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Parse KEY=VALUE lines strictly from .env without consulting os.environ."""
    if not env_path.exists():
        raise FileNotFoundError(f"Expected project .env file at {env_path}")

    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def get_project_key(name: str, env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Return a required key strictly from the project's .env file."""
    env = load_project_env(env_path)
    val = env.get(name, "").strip()
    if not val:
        raise KeyError(f"Key '{name}' not found or empty in {env_path}")
    return val
