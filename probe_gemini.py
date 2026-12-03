"""Tiny probe: which Gemini models actually answer right now? (text-only, 1 call each)"""
import os, httpx
from dotenv import load_dotenv
load_dotenv()
key = os.environ["GEMINI_KEY_1"]
cands = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-3.5-flash", "gemini-3.5-flash-lite",
         "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemma-4-31b-it"]
for m in cands:
    try:
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                       headers={"x-goog-api-key": key},
                       json={"contents": [{"parts": [{"text": "Reply with the single word: ok"}]}],
                             "generationConfig": {"maxOutputTokens": 64}}, timeout=30)
        print(f"{m:28s} {r.status_code}", r.text[:90].replace("\n", " ") if r.status_code != 200 else "OK")
    except Exception as e:
        print(f"{m:28s} ERR {e}")
