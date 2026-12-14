"""Secret storage backed by the OS credential store.

Uses the ``keyring`` library so we transparently get:
    - Windows  → Credential Manager (DPAPI)
    - macOS    → Keychain
    - Linux    → Secret Service (libsecret) or KWallet

If ``keyring`` is unavailable (user hasn't installed C2C[ai]) we refuse to
fall back to plaintext on disk — instead we prompt at runtime so users
never silently lose security guarantees.

Service name in the keychain is ``c2c-comfy``. Each key is stored as a
separate entry so revoking one doesn't disturb the others.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Iterable

log = logging.getLogger("c2c_ai.keychain")

SERVICE = "c2c-comfy"


# We import lazily so the module loads even when keyring is missing —
# callers see a clear error only when they actually try to use it.
def _kr():
    try:
        import keyring  # type: ignore
        return keyring
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "The 'keyring' package is required for secure API key storage. "
            "Install it with:  pip install keyring   (or: pip install \"c2c[ai]\")"
        ) from exc


# L9.492: Linux Secret Service (D-Bus) can block forever in a headless session; the periodic AI probe reached
# get() during startup and hung ComfyUI. Every keyring call is bounded; after one timeout the keyring is skipped
# for the rest of the process and get() falls back to env / secrets_store.
_KR_TIMEOUT_S = float(os.environ.get("C2C_KEYRING_TIMEOUT", "2.0") or 2.0)
_KR_STUCK = False


def _kr_call(fn, *args):
    global _KR_STUCK
    if _KR_STUCK:
        raise RuntimeError("keyring disabled after an earlier timeout")
    box: dict = {}

    def _run():
        try:
            box["v"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            box["e"] = exc

    t = threading.Thread(target=_run, name="c2c-keychain", daemon=True)
    t.start()
    t.join(_KR_TIMEOUT_S)
    if t.is_alive():
        _KR_STUCK = True
        raise RuntimeError(f"keyring did not answer within {_KR_TIMEOUT_S:.1f}s; skipped for this session")
    if "e" in box:
        raise box["e"]
    return box.get("v")


# Known canonical key names — features should reference these constants
# rather than hard-coding strings.
KEY_ANTHROPIC = "ANTHROPIC_API_KEY"
KEY_OPENAI = "OPENAI_API_KEY"
KEY_QWEN = "QWEN_API_KEY"
KEY_OPENROUTER = "OPENROUTER_API_KEY"
KEY_HF = "HUGGINGFACE_API_KEY"
# P10.1 — extended providers
KEY_AZURE_OPENAI = "AZURE_OPENAI_API_KEY"
KEY_GEMINI = "GEMINI_API_KEY"
KEY_COHERE = "COHERE_API_KEY"
# 2026-05-18 — frontier model providers (all OpenAI-compatible)
KEY_XAI = "XAI_API_KEY"
KEY_GROQ = "GROQ_API_KEY"
KEY_MISTRAL = "MISTRAL_API_KEY"
KEY_DEEPSEEK = "DEEPSEEK_API_KEY"
KEY_TOGETHER = "TOGETHER_API_KEY"
KEY_FIREWORKS = "FIREWORKS_API_KEY"
KEY_PERPLEXITY = "PERPLEXITY_API_KEY"
# Aliases users may have stored under alternate canonical names
KEY_DASHSCOPE = "DASHSCOPE_API_KEY"  # Alibaba's name for Qwen
KEY_GOOGLE = "GOOGLE_API_KEY"        # Alternate Gemini name
KEY_CUSTOM_OPENAI = "CUSTOM_OPENAI_API_KEY"   # L6.04: the user's own hosted OpenAI-compatible endpoint

ALL_KNOWN_KEYS: tuple[str, ...] = (
    KEY_ANTHROPIC,
    KEY_OPENAI,
    KEY_QWEN,
    KEY_OPENROUTER,
    KEY_HF,
    KEY_AZURE_OPENAI,
    KEY_GEMINI,
    KEY_COHERE,
    KEY_XAI,
    KEY_GROQ,
    KEY_MISTRAL,
    KEY_DEEPSEEK,
    KEY_TOGETHER,
    KEY_FIREWORKS,
    KEY_PERPLEXITY,
    KEY_DASHSCOPE,
    KEY_GOOGLE,
    KEY_CUSTOM_OPENAI,
)


def get(name: str) -> str | None:
    """Return the secret, or ``None`` if not set. Never raises on missing.

    Lookup order:
      1. OS keychain (preferred — survives shell restarts)
      2. Process environment variable of the same name (fallback for
         users who export ``OPENAI_API_KEY=...`` in their shell rc but
         never imported it into the keychain). This is what
         ``_auto_discover_backends`` relies on so the backend can
         actually authenticate after bootstrap.
    """
    try:
        v = _kr_call(_kr().get_password, SERVICE, name)
        if v:
            return v
    except Exception as exc:
        log.warning("keychain get(%s) failed: %s", name, exc)
    # Env fallback (never logs the value)
    env_v = os.environ.get(name)
    if env_v:
        return env_v
    # L6.01 S5: keys typed into the Diagnostics sidebar live in nodes/secrets_store (encrypted file); one lookup
    # serves both settings screens.
    prov = _SECRETS_STORE_NAMES.get(name)
    if prov:
        try:
            try:
                from ..nodes import secrets_store  # type: ignore
            except Exception:
                import importlib
                secrets_store = importlib.import_module("nodes.secrets_store")
            v = secrets_store.get_key(prov)
            if v:
                return v
        except Exception as exc:  # noqa: BLE001
            log.debug("keychain: secrets_store lookup for %s failed: %s", name, exc)
    return None


# keychain name -> provider id used by the Diagnostics sidebar's secrets_store
_SECRETS_STORE_NAMES = {"OPENAI_API_KEY": "openai", "ANTHROPIC_API_KEY": "anthropic", "GEMINI_API_KEY": "gemini",
                        "OPENROUTER_API_KEY": "openrouter", "GROQ_API_KEY": "groq", "DEEPSEEK_API_KEY": "deepseek"}


def set_(name: str, value: str) -> None:
    """Store / overwrite a secret. Raises on backend failure."""
    if not value:
        raise ValueError("refusing to store empty secret")
    _kr_call(_kr().set_password, SERVICE, name, value)
    log.info("keychain: stored %s (%d chars)", name, len(value))


def delete(name: str) -> bool:
    """Remove a secret. Returns True if it existed, False if not."""
    try:
        _kr_call(_kr().delete_password, SERVICE, name)
        return True
    except Exception:
        return False


def list_set_keys() -> list[str]:
    """Return canonical key names that currently have a value in the keychain."""
    return [k for k in ALL_KNOWN_KEYS if get(k)]


# ---------- import-from-txt --------------------------------------------------

def parse_keys_txt(path: str) -> dict[str, str]:
    """Best-effort parser for ``All API Keys Of Comfy.txt``.

    Accepts any of these line formats (one per line, blanks/comments ignored):
        ANTHROPIC_API_KEY=sk-ant-...
        ANTHROPIC_API_KEY: sk-ant-...
        anthropic = sk-ant-...
        # comment
    Returns a dict mapping canonical key names → values for keys we recognise.
    Unknown lines are silently skipped so this is safe to run on noisy files.
    """
    import os
    import re

    if not os.path.isfile(path):
        return {}

    # Aliases — what users might write → canonical key
    alias = {
        "anthropic": KEY_ANTHROPIC,
        "anthropic_api_key": KEY_ANTHROPIC,
        "claude": KEY_ANTHROPIC,
        "openai": KEY_OPENAI,
        "openai_api_key": KEY_OPENAI,
        "gpt": KEY_OPENAI,
        "qwen": KEY_QWEN,
        "qwen_api_key": KEY_QWEN,
        "dashscope": KEY_QWEN,
        "openrouter": KEY_OPENROUTER,
        "openrouter_api_key": KEY_OPENROUTER,
        "hf": KEY_HF,
        "huggingface": KEY_HF,
        "huggingface_api_key": KEY_HF,
        "hf_token": KEY_HF,
        # P10.1 — extended providers
        "azure": KEY_AZURE_OPENAI,
        "azure_openai": KEY_AZURE_OPENAI,
        "azure_openai_api_key": KEY_AZURE_OPENAI,
        "gemini": KEY_GEMINI,
        "gemini_api_key": KEY_GEMINI,
        "google_api_key": KEY_GEMINI,
        "google_ai": KEY_GEMINI,
        "cohere": KEY_COHERE,
        "cohere_api_key": KEY_COHERE,
    }

    pat = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(.+?)\s*$")
    found: dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            m = pat.match(line)
            if not m:
                continue
            name = m.group(1).lower()
            value = m.group(2).strip().strip('"').strip("'")
            if not value or value.lower() in {"none", "null", "todo", "..."}:
                continue
            canonical = alias.get(name)
            if canonical:
                found[canonical] = value
    return found


def import_from_txt(path: str) -> list[str]:
    """Import recognised keys from a txt file into the keychain.

    Returns the list of canonical keys that were written. Caller is
    responsible for asking the user whether to delete the source file.
    """
    found = parse_keys_txt(path)
    written: list[str] = []
    for k, v in found.items():
        try:
            set_(k, v)
            written.append(k)
        except Exception as exc:
            log.error("failed to store %s: %s", k, exc)
    return written
