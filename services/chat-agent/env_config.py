# env_config.py — read/write access to this service's own env vars, for the
# Settings UI's Advanced tab.
#
# Secrets (API keys) are never returned in full — only "configured" plus a
# last-4-characters hint.
# Writes persist to the shared repo-root .env file (config.py's Settings reads
# the same file) via python-dotenv; the running process picks up the new
# value immediately for display purposes, but Settings itself is a
# module-level singleton read once at import, so a restart is still required
# for the change to take effect in the app's actual behaviour. LIVE_KEYS are
# the exception: they are copied into Settings and work right away.

from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict

from dotenv import dotenv_values, set_key

from config import settings

_REPO_ROOT = Path(__file__).parent.parent.parent
DEFAULT_ENV_PATH = _REPO_ROOT / ".env"


class EnvVarSpec(TypedDict):
    key: str
    secret: bool


# Fixed allowlist of vars this service owns. Any key outside this list is
# rejected by set_env_var — this must never be usable to set arbitrary env vars.
OWNED_VARS: list[EnvVarSpec] = [
    {"key": "LLM_PROVIDER", "secret": False},
    {"key": "OLLAMA_CHAT_MODEL", "secret": False},
    {"key": "OLLAMA_BASE_URL", "secret": False},
    {"key": "OPENAI_BASE_URL", "secret": False},
    {"key": "OPENAI_MODEL", "secret": False},
    {"key": "OPENAI_PROVIDER_LABEL", "secret": False},
    {"key": "OPENAI_API_KEY", "secret": True},
    {"key": "SOURCE_CHECK_MODEL", "secret": False},
    {"key": "SEARCH_PROVIDER", "secret": False},
    {"key": "SEARXNG_BASE_URL", "secret": False},
    {"key": "EXA_API_KEY", "secret": True},
    {"key": "BRAVE_SEARCH_API_KEY", "secret": True},
]

OWNED_KEYS = {spec["key"] for spec in OWNED_VARS}

# Vars that take effect without a restart: web_tools.py and source_check.py read
# them from Settings on every use, so users can try one right after saving it.
LIVE_KEYS = {"SOURCE_CHECK_MODEL", "SEARCH_PROVIDER", "SEARXNG_BASE_URL", "EXA_API_KEY", "BRAVE_SEARCH_API_KEY"}

# Values accepted for keys where anything else would break the app, for
# LLM_PROVIDER only after a restart (see llm.py's dispatcher).
VALID_VALUES: dict[str, set[str]] = {
    "LLM_PROVIDER": {"ollama", "openai_compatible"},
    "SEARCH_PROVIDER": {"searxng", "exa", "brave"},
}


def _mask_hint(value: str, secret: bool) -> str:
    if not secret:
        return value
    if len(value) <= 4:
        return "…" + value
    return "…" + value[-4:]


def list_env_vars() -> list[dict]:
    """Current state of every env var this service owns. Secret values are
    never returned in full — only configured/hint.

    Same precedence as config.py: the process environment, then the .env file.
    Live vars are read from Settings itself, so their defaults show too.
    """
    from_file = dotenv_values(DEFAULT_ENV_PATH)  # {} if there is no file
    out = []
    for spec in OWNED_VARS:
        if spec["key"] in LIVE_KEYS:
            value = getattr(settings, spec["key"].lower())
        else:
            value = os.environ.get(spec["key"], from_file.get(spec["key"])) or ""
        row = {"key": spec["key"], "secret": spec["secret"], "configured": bool(value)}
        if value:
            row["hint"] = _mask_hint(value, spec["secret"])
        out.append(row)
    return out


def set_env_var(key: str, value: str, env_path: Path | str = DEFAULT_ENV_PATH) -> None:
    """Persist a new value for one allowlisted env var to the .env file, and
    update the current process's environment so list_env_vars() reflects it
    immediately. Raises ValueError for an unrecognized key.
    """
    if key not in OWNED_KEYS:
        raise ValueError(f"{key!r} is not a recognized env var")
    if key in VALID_VALUES and value not in VALID_VALUES[key]:
        raise ValueError(f"{value!r} is not a valid value for {key} — expected one of {sorted(VALID_VALUES[key])}")

    set_key(str(env_path), key, value)
    os.environ[key] = value
    if key in LIVE_KEYS:
        setattr(settings, key.lower(), value)
