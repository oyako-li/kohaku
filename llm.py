"""LLMへの接続。交換可能で、記憶や状態は一切持たない。"""
import json
import os
import re
import urllib.error
import urllib.request

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"): OLLAMA = "http://" + OLLAMA
KANA, HAN = re.compile(r"[ぁ-ゖァ-ヺ]"), re.compile(r"[一-鿿]")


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


def ollama_digest(model):
    """モデルの中身を表すハッシュ。同じ名前でも、更新されると変わる"""
    try: return next((m.get("digest") for m in http(OLLAMA + "/api/tags", timeout=3).get("models", []) if m["name"] == model), None)
    except LLMError: return None


def japanese(s):
    """日本語の文か。かなが2字以上あり、かな+漢字のうち2割以上がかな (中国語の文はかなを含まない)"""
    k = len(KANA.findall(s))
    return k >= 2 and k / (k + len(HAN.findall(s))) >= .2


class LLM:
    """kind: ollama / anthropic / openai(互換API)"""
    def __init__(self, kind, model):
        self.kind, self.model, self.calls, self.fails, self.thinks = kind, model, 0, 0, None
        if kind == "anthropic":
            try: import anthropic
            except ImportError: raise LLMError("pip install anthropic を実行してください")
            if not os.environ.get("ANTHROPIC_API_KEY"): raise LLMError("環境変数 ANTHROPIC_API_KEY がありません")
            self.err, self.c = anthropic.APIError, anthropic.Anthropic(timeout=120)

    def __call__(self, system, messages, max_tokens=1500, schema=None, temperature=None):
        """schema を渡すと、Ollamaではその形のJSONしか出せなくなる (構造化出力)"""
        self.calls += 1
        if self.kind == "anthropic":
            try: r = self.c.messages.create(model=self.model, max_tokens=max_tokens, system=system, messages=messages)
            except self.err as e: raise LLMError(str(e)[:300])
            out = "".join(b.text for b in r.content if b.type == "text")
        elif self.kind == "ollama":
            if self.thinks is None:                                      # 推論モードを持つモデルだけ、それを切る (切らないと1回の応答に数十秒かかる)
                try: self.thinks = "thinking" in (http(OLLAMA + "/api/show", dict(model=self.model), timeout=10).get("capabilities") or [])
                except LLMError: self.thinks = False
            o = dict(num_ctx=8192, num_predict=max_tokens)
            if temperature is not None: o["temperature"] = temperature
            b = dict(model=self.model, stream=False, messages=[dict(role="system", content=system)] + messages, keep_alive="30m", options=o)
            if self.thinks: b["think"] = False
            if schema: b["format"] = schema
            out = http(OLLAMA + "/api/chat", b)["message"]["content"]
        else:
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            out = http(base + "/chat/completions", dict(model=self.model, messages=[dict(role="system", content=system)] + messages), {"authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")})["choices"][0]["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", out or "", flags=re.S).strip()

    def json(self, system, messages, schema, ok=None, max_tokens=800, temperature=None):
        """schemaの形のJSONを読む。読めない・ok(d)が偽なら1回だけやり直し、だめなら None (呼び出し側は、読めなかったものを使わない)"""
        for _ in range(2):
            s = self(system, messages, max_tokens, schema, temperature); m = re.search(r"\{.*\}", s, re.S)
            try:
                d = json.loads(m.group(0)) if m else None
                if isinstance(d, dict) and (ok is None or ok(d)): return d
            except ValueError: pass
            self.fails += 1
        return None
