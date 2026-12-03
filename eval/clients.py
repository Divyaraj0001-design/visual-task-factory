"""Model clients: Gemini (multi-key failover + model fallback), and any OpenAI-compatible
endpoint (used for Groq and for the optional extra slot). Never raises: every failure
(rate limit, timeout, empty reply, safety block) is returned as an error string.

  python -m eval.clients --list-gemini     # print model names your key can use
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import httpx

log = logging.getLogger("clients")


@dataclass
class Reply:
    text: str = ""
    error: str = ""
    served_model: str = ""
    latency_s: float = 0.0


def backoff_s(attempt: int, base: float, cap: float) -> float:
    """Exponential backoff with jitter."""
    return min(cap, base * (2 ** attempt)) * (0.7 + 0.6 * random.random())


class RateLimiter:
    """Spaces calls so we stay under `rpm` requests/minute (shared by all tasks of a client)."""
    def __init__(self, rpm: float):
        self.gap = 60.0 / rpm if rpm else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.gap:
            return
        async with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.gap
        if delay:
            await asyncio.sleep(delay)


class KeyPool:
    """Round-robin API keys with per-key cooldown after 429/503."""
    def __init__(self, keys: list[str]):
        self.keys = keys
        self.cool = [0.0] * len(keys)
        self.i = 0

    def pick(self) -> Optional[tuple[int, str]]:
        now = time.monotonic()
        for off in range(len(self.keys)):
            j = (self.i + off) % len(self.keys)
            if self.cool[j] <= now:
                return j, self.keys[j]
        return None

    def penalize(self, j: int, secs: float) -> None:
        self.cool[j] = time.monotonic() + secs
        self.i = (j + 1) % len(self.keys)   # switch to the next key

    def soonest(self) -> float:
        return max(0.0, min(self.cool) - time.monotonic()) if self.cool else 0.0


def _retry_after(resp: httpx.Response, default: float) -> float:
    try:
        return min(120.0, float(resp.headers.get("retry-after", default)))
    except ValueError:
        return default


class GeminiClient:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, name: str, mcfg: dict, ecfg: dict):
        self.name = name
        self.models = [m for m in [mcfg["model"], mcfg.get("fallback_model")] if m]
        self.pool = KeyPool([os.environ[k] for k in (f"GEMINI_KEY_{i}" for i in range(1, 6))
                             if os.environ.get(k)])
        self.thinking = mcfg.get("thinking_budget")
        self.temp, self.timeout = ecfg["temperature"], ecfg["timeout_s"]
        self.attempts, self.base, self.cap = ecfg["max_attempts"], ecfg["backoff_base_s"], ecfg["backoff_cap_s"]
        self.limiter = RateLimiter(mcfg.get("rpm", 0))

    def available(self) -> bool:
        return bool(self.pool.keys)

    async def ask(self, prompt: str, image: Optional[bytes]) -> Reply:
        t0 = time.monotonic()
        parts: list[dict] = [{"text": prompt}]
        if image:
            parts.append({"inline_data": {"mime_type": "image/png",
                                          "data": base64.b64encode(image).decode()}})
        gen = {"temperature": self.temp, "maxOutputTokens": 2048}
        if self.thinking is not None:
            gen["thinkingConfig"] = {"thinkingBudget": self.thinking}
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
        last_err = "no_keys"
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            for model in self.models:                       # Flash -> Flash-Lite fallback
                for attempt in range(self.attempts):
                    pick = self.pool.pick()
                    if pick is None:                        # every key cooling down
                        await asyncio.sleep(min(self.pool.soonest() + 0.5,
                                                backoff_s(attempt, self.base, self.cap)))
                        continue
                    j, key = pick
                    await self.limiter.wait()
                    try:
                        r = await http.post(self.URL.format(model=model), json=body,
                                            headers={"x-goog-api-key": key})
                    except (httpx.TimeoutException, httpx.TransportError) as e:
                        last_err = f"network:{type(e).__name__}"
                        await asyncio.sleep(backoff_s(attempt, self.base, self.cap))
                        continue
                    if r.status_code in (429, 503):
                        last_err = f"http_{r.status_code}"
                        self.pool.penalize(j, _retry_after(r, 20.0))   # next key
                        continue
                    if r.status_code in (401, 403):
                        last_err = f"http_{r.status_code}_key{j + 1}"
                        self.pool.penalize(j, 3600.0)
                        continue
                    if r.status_code == 404:
                        last_err = f"http_404_model_{model}_not_found"
                        break                                # try fallback model
                    if r.status_code >= 500:
                        last_err = f"http_{r.status_code}"
                        await asyncio.sleep(backoff_s(attempt, self.base, self.cap))
                        continue
                    if r.status_code != 200:
                        return Reply(error=f"http_{r.status_code}:{r.text[:120]}",
                                     served_model=model, latency_s=time.monotonic() - t0)
                    text, err = self._parse(r.json())
                    if text:
                        return Reply(text=text, served_model=model, latency_s=time.monotonic() - t0)
                    last_err = err
                    if err.startswith("blocked"):
                        return Reply(error=err, served_model=model, latency_s=time.monotonic() - t0)
                    await asyncio.sleep(backoff_s(attempt, self.base, self.cap))
        return Reply(error=f"failed:{last_err}", latency_s=time.monotonic() - t0)

    @staticmethod
    def _parse(j: dict) -> tuple[str, str]:
        if j.get("promptFeedback", {}).get("blockReason"):
            return "", f"blocked:{j['promptFeedback']['blockReason']}"
        cands = j.get("candidates") or []
        if not cands:
            return "", "empty_response"
        c = cands[0]
        txt = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []))
        if txt.strip():
            return txt, ""
        fr = c.get("finishReason", "")
        return "", (f"blocked:{fr}" if fr in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT")
                    else f"empty_response:{fr}")


class OpenAICompatClient:
    """Chat-completions with an image_url data URI. Works for Groq, OpenRouter, vLLM, ..."""
    def __init__(self, name: str, mcfg: dict, ecfg: dict):
        self.name = name
        self.url = mcfg["base_url"].rstrip("/") + "/chat/completions"
        self.key = os.environ.get(mcfg["api_key_env"], "")
        self.model = mcfg["model"]
        self.temp, self.timeout = ecfg["temperature"], ecfg["timeout_s"]
        self.attempts, self.base, self.cap = ecfg["max_attempts"], ecfg["backoff_base_s"], ecfg["backoff_cap_s"]
        self.limiter = RateLimiter(mcfg.get("rpm", 0))
        self.max_tokens = mcfg.get("max_tokens", 128)
        self.extra_body = mcfg.get("extra_body", {})   # e.g. {reasoning_format: hidden}

    def available(self) -> bool:
        return bool(self.key)

    async def ask(self, prompt: str, image: Optional[bytes]) -> Reply:
        t0 = time.monotonic()
        content: list[dict] = [{"type": "text", "text": prompt}]
        if image:
            uri = "data:image/png;base64," + base64.b64encode(image).decode()
            content.append({"type": "image_url", "image_url": {"url": uri}})
        body = {"model": self.model, "temperature": self.temp, "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": content}], **self.extra_body}
        last_err = "unknown"
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            for attempt in range(self.attempts):
                await self.limiter.wait()
                try:
                    r = await http.post(self.url, json=body,
                                        headers={"Authorization": f"Bearer {self.key}"})
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    last_err = f"network:{type(e).__name__}"
                    await asyncio.sleep(backoff_s(attempt, self.base, self.cap))
                    continue
                if r.status_code in (429, 503) or r.status_code >= 500:
                    last_err = f"http_{r.status_code}"
                    await asyncio.sleep(max(_retry_after(r, 0), backoff_s(attempt, self.base, self.cap)))
                    continue
                if r.status_code != 200:
                    return Reply(error=f"http_{r.status_code}:{r.text[:160]}",
                                 served_model=self.model, latency_s=time.monotonic() - t0)
                try:
                    ch = r.json()["choices"][0]
                    txt = (ch["message"].get("content") or "").strip()
                except (KeyError, IndexError, ValueError):
                    last_err = "bad_json"
                    continue
                if txt:
                    return Reply(text=txt, served_model=self.model, latency_s=time.monotonic() - t0)
                last_err = f"empty_response:{ch.get('finish_reason', '')}"
                await asyncio.sleep(backoff_s(attempt, self.base, self.cap))
        return Reply(error=f"failed:{last_err}", latency_s=time.monotonic() - t0)


def build_clients(cfg: dict, only: list[str] | None = None) -> dict:
    """Instantiate enabled clients; clients without keys are skipped with a warning."""
    out = {}
    for m in cfg["eval"]["models"]:
        if only is not None:
            if m["name"] not in only:
                continue
        elif not m.get("enabled", True):
            continue
        cls = GeminiClient if m["provider"] == "gemini" else OpenAICompatClient
        c = cls(m["name"], m, cfg["eval"])
        if c.available():
            out[m["name"]] = c
        else:
            log.warning("model %s skipped: API key(s) missing in .env", m["name"])
    return out


if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv
    from generator.schema import ROOT
    load_dotenv(ROOT / ".env")
    if "--list-gemini" in sys.argv:
        key = os.environ.get("GEMINI_KEY_1", "")
        r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models",
                      headers={"x-goog-api-key": key}, timeout=30)
        for m in r.json().get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                print(m["name"].replace("models/", ""))
