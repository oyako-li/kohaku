"""LLMへの接続。交換可能で、記憶や状態は一切持たない。"""
import json
import os
import re
import urllib.error
import urllib.request

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"): OLLAMA = "http://" + OLLAMA


class LLMError(Exception):
    pass


def http(url, body=None, headers=None, timeout=300):
    try:
        r = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, {"content-type": "application/json", **(headers or {})})
        with urllib.request.urlopen(r, timeout=timeout) as f: return json.load(f)
    except urllib.error.HTTPError as e: raise LLMError(f"{e.code}: {e.read().decode(errors='replace')[:300]}")
    except (OSError, ValueError) as e: raise LLMError(f"接続できません ({url}): {e}")


def ollama_models():
    return [m["name"] for m in http(OLLAMA + "/api/tags", timeout=3).get("models", [])]


class LLM:
    """kind: ollama / anthropic / openai(互換API)"""
    def __init__(self, kind, model):
        self.kind, self.model, self.calls = kind, model, 0
        if kind == "anthropic":
            try: import anthropic
            except ImportError: raise LLMError("pip install anthropic を実行してください")
            if not os.environ.get("ANTHROPIC_API_KEY"): raise LLMError("環境変数 ANTHROPIC_API_KEY がありません")
            self.err, self.c = anthropic.APIError, anthropic.Anthropic(timeout=120)

    def __call__(self, system, messages, max_tokens=1500, js=False):
        self.calls += 1
        if self.kind == "anthropic":
            try: r = self.c.messages.create(model=self.model, max_tokens=max_tokens, system=system, messages=messages)
            except self.err as e: raise LLMError(str(e)[:300])
            out = "".join(b.text for b in r.content if b.type == "text")
        elif self.kind == "ollama":
            b = dict(model=self.model, stream=False, messages=[dict(role="system", content=system)] + messages, options=dict(num_ctx=8192, num_predict=max_tokens))
            if js: b["format"] = "json"
            out = http(OLLAMA + "/api/chat", b)["message"]["content"]
        else:
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            out = http(base + "/chat/completions", dict(model=self.model, messages=[dict(role="system", content=system)] + messages), {"authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")})["choices"][0]["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", out or "", flags=re.S).strip()

    def json(self, system, messages, max_tokens=1500):
        """JSONを読む。壊れていたら1回だけやり直し、だめなら {}"""
        for _ in range(2):
            s = self(system, messages, max_tokens, js=True); m = re.search(r"\{.*\}", s, re.S)
            try:
                d = json.loads(m.group(0)) if m else None
                if isinstance(d, dict): return d
            except ValueError: pass
        return {}
