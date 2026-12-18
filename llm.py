"""Talking to the LLM. The whole integration is one function:

    from llm import llm
    print(llm("Say hello in one line"))

It calls Muse via Meta Model API (OpenAI-compatible Chat Completions).
The key comes from .env (MODEL_API_KEY); the model from MUSE_MODEL,
defaulting to muse-spark-1.3. No SDK, no dependencies.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
API_URL = "https://api.meta.ai/v1/chat/completions"
DEFAULT_MODEL = "muse-spark-1.3"


def load_env():
    """Load KEY=value lines from .env into the environment (if present)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def llm(prompt):
    """Send a prompt to Muse, return its text reply.

    Raises KeyError if MODEL_API_KEY is not set, RuntimeError with
    the API's own error message on HTTP failure (e.g. 402 = billing
    issue / no payment method), urllib errors on network failure.
    """
    load_env()
    request = urllib.request.Request(
        API_URL,
        data=json.dumps({
            "model": os.environ.get("MUSE_MODEL", DEFAULT_MODEL),
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['MODEL_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace").strip()
        hint = (" -- add a payment method / check balance at "
                "https://dev.meta.ai/billing" if error.code == 402 else "")
        raise RuntimeError(
            f"Meta Model API HTTP {error.code}: {detail}{hint}") from error
    return data["choices"][0]["message"]["content"]
