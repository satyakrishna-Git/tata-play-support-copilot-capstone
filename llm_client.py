"""llm_client.py -- a reliable client for a chat-completion API.

Default mode: every call goes to the offline mock_llm.py (no key, no network, no money).
Live mode (optional): set the environment variable LLM_MODE=live and OPENROUTER_API_KEY, and the same
function calls a real endpoint with requests.post. No live call is made in this project, and no key is ever written in the code.
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05          # seconds; the wait before retry n is BASE_DELAY * 2**n
MAX_RETRIES = 3
STATS = {"rate_limited": 0}   # counts the 429 answers we recovered from

logging.basicConfig(level=logging.WARNING, format="NOTE: %(message)s")


class LLMError(Exception):
    """Raised when the API call cannot succeed (bad request, bad key, wrong URL, or retries used up)."""


def _headers():
    """Build the request headers. The key is read from the environment, never written in the code."""
    key = os.environ.get("OPENROUTER_API_KEY", "any-non-empty-text")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _payload(messages, temperature, max_tokens):
    """Build the JSON body for one chat-completion request."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def _send(payload):
    """Send one request. Uses the real endpoint only when LLM_MODE=live, otherwise the mock."""
    if os.environ.get("LLM_MODE") == "live":
        import requests                                   # imported only in live mode
        return requests.post(mock_llm.URL, headers=_headers(), json=payload, timeout=30)
    return mock_llm.post(mock_llm.URL, headers=_headers(), json=payload)


def chat(messages, temperature=0.0, max_tokens=300):
    """Call the model and return {"text": ..., "finish_reason": ...}.

    Retries ONLY on 429 (at most 3 retries, waiting BASE_DELAY * 2**n before retry n).
    Raises LLMError at once on 400, 401, 404 or any other non-200 answer, with no retry.
    """
    payload = _payload(messages, temperature, max_tokens)
    for n in range(MAX_RETRIES + 1):
        resp = _send(payload)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice["finish_reason"] == "length":
                logging.warning("the answer was cut off because it reached max_tokens=%s", max_tokens)
            return {"text": choice["message"]["content"], "finish_reason": choice["finish_reason"]}
        if resp.status_code == 429 and n < MAX_RETRIES:
            STATS["rate_limited"] += 1
            time.sleep(BASE_DELAY * 2 ** n)
            continue
        raise LLMError(f"API error {resp.status_code}: {resp.text}")
    raise LLMError("unreachable")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the model and return only the answer text (see chat for the retry rules)."""
    return chat(messages, temperature, max_tokens)["text"]