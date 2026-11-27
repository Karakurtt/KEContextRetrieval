"""
Load secrets from repo-root .env and optionally log in to the Hugging Face Hub.

Called from experiment entrypoints after sys.path is set. util.globals also loads
the same .env on import so os.environ is populated before HF_TOKEN is read.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def load_repo_dotenv(repo_root: Path | None = None) -> None:
    """Parse repo-root .env into os.environ (existing variables are not overwritten)."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    env_path = root / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if not key or key in os.environ:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                val = val[1:-1]
            os.environ[key] = val


def setup_huggingface_login() -> None:
    """Call huggingface_hub.login when HF_TOKEN / HUGGING_FACE_HUB_TOKEN is set."""
    token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip()
    if not token:
        return
    try:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
    except Exception as exc:
        print(
            f"[env_setup] huggingface_hub.login skipped: {exc}",
            file=sys.stderr,
        )
