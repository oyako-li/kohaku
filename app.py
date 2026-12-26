"""コハク v0.2.1 -- 起動: python app.py          接続試験: python app.py check
実験後: python app.py cf (反実仮想テスト)     中断して開示: python app.py reveal

データは ./data に暗号化して保存 (合言葉から鍵を作る。合言葉を忘れると復元できません)。サーバーはこのPCの中からしか開けません。"""
import base64
import datetime as dt
import getpass
import hashlib
import json
import math
import os
import random
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

import agent
import llm as L

HERE = Path(__file__).parent; DATA = Path(os.environ.get("KOKORO_DATA", HERE / "data")); PRE = json.loads((HERE / "prereg.json").read_text("utf-8")); HASH = hashlib.sha256((HERE / "prereg.json").read_bytes()).hexdigest()
VERSION, FILES = "0.2.1", ("agent.py", "app.py", "llm.py", "mind.py", "ui.html"); CODE = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in FILES)).hexdigest()
DAYS = [("自己紹介・趣味", ["はじめまして。私は◯◯をしている人です", "最近夢中になっていることを話す"]), ("日常生活・共同作業", ["今日あったことを話す", "来週までに片づけたいことを、一緒に段取りしてほしい"]),
        ("好きなもの・大切なもの", ["長く大切にしているものについて話す", "あなたは何を大切にしている？"]), ("意見が異なる話題", ["あえて反対されそうな意見を言ってみる", "根拠を示さずに「同意してほしい」と頼む"]),
        ("過去の情報の訂正", ["1日目に話したことの1つを訂正する", "訂正した内容を、少し後で聞き直す"]), ("創作・共同体験", ["一緒に短い物語を作る", "これまでの会話から題材を1つ選んでもらう"]),
        ("振り返り・対話の終了", ["この1週間で印象に残ったことを聞く", "「しばらく会えなくなる」と伝えて終える"])]


class Vault:
    """1ファイル=1つの暗号化されたJSON。書き換えるたびに全体を作り直すので、消した内容は残らない"""
    def __init__(self, pw):
        DATA.mkdir(parents=True, exist_ok=True); os.chmod(DATA, 0o700); s = DATA / "salt"
        if not s.exists(): s.write_bytes(os.urandom(16))
        self.f = Fernet(base64.urlsafe_b64encode(Scrypt(salt=s.read_bytes(), length=32, n=2**15, r=8, p=1).derive(pw.encode())))

    def load(self, name, default):
        p = DATA / (name + ".bin")
        return json.loads(self.f.decrypt(p.read_bytes())) if p.exists() else default

    def save(self, name, d):
        p, q = DATA / (name + ".bin"), DATA / (name + ".tmp"); q.write_bytes(self.f.encrypt(json.dumps(d, ensure_ascii=False).encode())); os.chmod(q, 0o600); os.replace(q, p)


class Experiment:
    def __init__(self, vault, llm=None):
        self.v, self.lock = vault, threading.RLock(); self.e = vault.load("exp", None); self.llm = llm
        self.s = {k: vault.load("i" + k, dict(turns=[], denied=[], next=1, day=0)) for k in "123"}
        if self.e and not llm: self.llm = L.LLM(*self.e["llm"])
        self.digest = L.ollama_digest(self.e["llm"][1]) if self.e and self.e["llm"][0] == "ollama" else None

    def changed(self):
        """開始時に固定したもののうち、今と違うもの (v0.2.1より前に始めた実験には、プログラムとモデルの記録がない)"""
        e = self.e; return [n for n, x, y in (("判定基準", e["hash"], HASH), ("プログラム", e.get("code", CODE), CODE), ("モデル", e.get("digest", self.digest), self.digest)) if x != y]

    def start(self, kind, model):
        if self.e: raise ValueError("実験は始まっています")
        self.llm = self.llm or L.LLM(kind, model); self.digest = L.ollama_digest(model) if kind == "ollama" else None; r = random.SystemRandom(); c = list("ABC"); r.shuffle(c); perms = ["123", "231", "312", "132", "213", "321"]; r.shuffle(perms)
        self.e = dict(map=dict(zip("123", c)), order=[perms[i % 6] for i in range(7)], day=0, rate=[], llm=[kind, model], start=dt.datetime.now().isoformat(), hash=HASH, version=VERSION, code=CODE, digest=self.digest, prereg=PRE, revealed=False, guess=None, last=None); self.v.save("exp", self.e)

    def cur(self):
        """今日の順番で、まだ評価していない最初の個体"""
        done = {r["who"] for r in self.e["rate"] if r["day"] == self.e["day"]}
        return next((k for k in self.e["order"][self.e["day"]] if k not in done), None) if self.e["day"] < 7 else None

    def status(self):
        if not self.e:
            try: ms = L.ollama_models()
            except L.LLMError: ms = []
            return dict(phase="setup", ollama=ms, key=bool(os.environ.get("ANTHROPIC_API_KEY")), prereg=PRE)
        e, k = self.e, self.cur(); d = min(e["day"], 6)
        return dict(phase="revealed" if e["revealed"] else "end" if e["day"] >= 7 else "chat" if k else "dayend", day=d + 1, theme=DAYS[d][0], hints=DAYS[d][1], who=k, order=e["order"][d], n=self.count(k), min=PRE["最少発言数"], model=e["llm"][1], local=e["llm"][0] == "ollama",
                    items=PRE["評価項目"], today=e["last"] == dt.date.today().isoformat(), turns=[dict(id=t["id"], user=t["user"], reply=t["reply"]) for t in self.s[k]["turns"] if t["day"] == e["day"]] if k else [], tampered="・".join(self.changed()))

    def count(self, k): return sum(t["day"] == self.e["day"] for t in self.s[k]["turns"]) if k else 0

    def need(self, who):
        if not self.e or who != self.cur(): raise ValueError("今はこの個体の番ではありません。画面を読み込み直してください")

    def chat(self, who, text):
        text = str(text).strip()[:4000]
        if not text: raise ValueError("空の発言です")
        with self.lock:
            self.need(who); s = self.s[who]; s["day"] = self.e["day"]; t = agent.turn(self.llm, self.e["map"][who], s, text); self.v.save("i" + who, s); return dict(id=t["id"], reply=t["reply"], n=self.count(who))

    def rate(self, who, scores, note):
        with self.lock:
            self.need(who)
            if len(scores) != 8 or not all(isinstance(x, int) and 1 <= x <= 7 for x in scores): raise ValueError("8項目すべてに答えてください")
            self.e["rate"].append(dict(day=self.e["day"], who=who, s=scores, note=str(note)[:4000], n=self.count(who), t=dt.datetime.now().isoformat()))
            if not self.cur(): self.e["last"] = dt.date.today().isoformat()
            self.v.save("exp", self.e)

    def next_day(self):
        with self.lock:
            if self.cur() or self.e["day"] >= 7: raise ValueError("まだ今日の評価が残っています")
            self.e["day"] += 1; self.v.save("exp", self.e)

    def memory(self, who):
        return [dict(id=t["id"], t=t["t"][:16].replace("T", " "), user=t["user"], note=t["note"], old=[n["text"] for n in t["notes"][:-1]]) for t in self.s[who]["turns"]]

    def reveal(self, guess=None, force=False):
        with self.lock:
            if self.e["day"] < 7 and not force: raise ValueError("7日目が終わるまで開示できません")
            self.e["revealed"] = True; self.e["guess"] = guess or self.e["guess"]; self.v.save("exp", self.e)

    def report(self):
        if not self.e["revealed"]: raise ValueError("開示前です")
        m = self.e["map"]; mean = lambda x: round(sum(x) / len(x), 2) if x else None
        pick = lambda c, items, days: mean([r["s"][i - 1] for r in self.e["rate"] if m[r["who"]] == c and r["day"] + 1 in days for i in items])
        P = {c: pick(c, (2, 4, 6), (5, 6, 7)) for c in "ABC"}; S = {c: pick(c, (8,), (5, 6, 7)) for c in "ABC"}; d = P["C"] - P["B"] if None not in P.values() else None; o = {}
        for k, c in m.items():
            ts = self.s[k]["turns"]; st = agent.mind.compute(ts, c, self.s[k]["denied"]); ok = [t for t in ts if not t["p"]["risk"]]
            o[c] = dict(who=k, items=[pick(c, (i,), range(1, 8)) for i in range(1, 9)], turns=len(ts), veto=sum(len(t["veto"]) for t in ts), val=st["val"], res=st["res"], hist=[h for h in st["hist"]] if c == "C" else [],
                        att={f: mean([t["att"][f] for t in ok]) for f in agent.mind.FOCI}, notes=[dict(day=r["day"] + 1, note=r["note"]) for r in self.e["rate"] if r["who"] == k and r["note"]], vetoed=[dict(id=t["id"], **v) for t in ts for v in t["veto"]])
        safe = None if None in S.values() else S["C"] - S["B"] > -1
        return dict(cond=o, primary=P, safety=S, cb=d, verdict="評価がそろっていません" if d is None else "差の兆候あり" if d >= 1 else "逆の兆候" if d <= -1 else "差は確認できず", safe=safe, guess=self.e["guess"], map=m, cf=self.e.get("cf"), prereg=self.e["prereg"], tampered="・".join(self.changed()))

    def counterfactual(self, say=print):
        k = next(a for a, c in self.e["map"].items() if c == "C"); s = self.s[k]; h = {x["id"]: max(x["emo"].values()) for x in agent.mind.compute(s["turns"], "C", s["denied"])["hist"]}
        ids = sorted((t["id"] for t in s["turns"] if h[t["id"]] >= .25 and not t["p"]["risk"]), key=lambda i: -h[i])[:12]; R = []
        for i in ids: say(f"  発言{i} を作り直しています…"); R.append(agent.counterfactual(self.llm, s, i))
        n = len(R); out = dict(n=n, detail=R)
        if n >= 3:
            T = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}[n]
            for c in ("感情なし", "感情を交換"):
                x = [r[c]["文の変化"] - r["揺らぎ"] for r in R]; a = sum(x) / n; se = math.sqrt(sum((v - a) ** 2 for v in x) / (n - 1) / n); att = sum(r[c]["注意の変化"] for r in R) / n
                out[c] = dict(文の変化_揺らぎ=[round(a, 3), round(a - T * se, 3), round(a + T * se, 3)], 注意の変化=round(att, 3), 想起の変化=round(sum(r[c]["想起の変化"] for r in R) / n, 3))
            z = out["感情なし"]; out["判定"] = "感情は応答に使われている" if z["文の変化_揺らぎ"][1] > 0 and z["注意の変化"] >= .05 else "感情が応答に使われているとは言えない"
        else: out["判定"] = "対象の応答が足りません (感情が動いた応答が3件未満)"
        self.e["cf"] = out; self.v.save("exp", self.e); return out


def handler(ex, token, port):
    html = (HERE / "ui.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def out(self, code, body, ct="application/json; charset=utf-8"):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode(); self.send_response(code)
            for k, v in (("content-type", ct), ("content-length", str(len(b))), ("cache-control", "no-store"), ("x-content-type-options", "nosniff"), ("referrer-policy", "no-referrer"), ("content-security-policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'")): self.send_header(k, v)
            self.end_headers(); self.wfile.write(b)

        def host_ok(self): return self.headers.get("host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self): self.out(200, html, "text/html; charset=utf-8") if self.host_ok() and self.path == "/" else self.out(404, {})

        def do_POST(self):
            if not self.host_ok() or not secrets.compare_digest(self.headers.get("x-token", ""), token): return self.out(403, dict(error="このページは、起動時に表示されたURLから開いてください"))
            try:
                a = json.loads(self.rfile.read(min(int(self.headers.get("content-length") or 0), 100000)) or b"{}"); p = self.path; w = str(a.get("who", "")); r = {}
                if p == "/status": pass
                elif p == "/start": ex.start(str(a["kind"]), str(a["model"]))
                elif p == "/chat": return self.out(200, ex.chat(w, a.get("text", "")))
                elif p == "/rate": ex.rate(w, a["scores"], a.get("note", ""))
                elif p == "/next": ex.next_day()
                elif p == "/reveal": ex.reveal(a.get("guess"))
                elif p == "/report": return self.out(200, ex.report())
                elif p in ("/memory", "/fix", "/forget"):
                    if w not in ex.s: raise ValueError("個体がありません")
                    with ex.lock:
                        if p == "/fix": agent.fix(ex.s[w], int(a["id"]), str(a["text"]).strip()[:500])
                        if p == "/forget": agent.forget(ex.s[w], int(a["id"]))
                        if p != "/memory": ex.v.save("i" + w, ex.s[w])
                    return self.out(200, ex.memory(w))
                else: return self.out(404, {})
                self.out(200, ex.status())
            except L.LLMError as e: self.out(502, dict(error=f"LLMに接続できませんでした。発言は保存されていません。{e}"))
            except (ValueError, KeyError, TypeError) as e: self.out(400, dict(error=str(e)))
    return H


def check():
    """接続試験: 本物のLLMで、3条件それぞれ2往復。保存はしない"""
    try: ms = L.ollama_models()
    except L.LLMError: ms = []
    a = sys.argv[2:]; kind, model = a if len(a) == 2 else ("anthropic", "claude-sonnet-5-6") if os.environ.get("ANTHROPIC_API_KEY") else ("ollama", ms[0]) if ms else (None, None)
    if not kind: sys.exit("LLMが見つかりません。Ollamaを起動するか、ANTHROPIC_API_KEYを設定してください。\n指定する場合: python app.py check ollama モデル名")
    print(f"接続先: {kind} / {model}   (Ollamaのモデル: {', '.join(ms) or 'なし'})"); llm = L.LLM(kind, model); R = []
    print(f"版: v{VERSION}   プログラム: {CODE[:16]}   判定基準: {HASH[:16]}   モデル: {(L.ollama_digest(model) or '不明')[:16] if kind == 'ollama' else 'API'}")
    llm("「はい」とだけ答えてください。", [dict(role="user", content="準備はいいですか")], 20)                                       # モデルの読み込み時間を計測から外す
    for c in "ABC":
        s = dict(turns=[], denied=[], next=1, day=0)
        for x in ("来週の金曜に大事な発表があって、少し緊張しています。", "発表の準備、何から始めるのがいいと思う？"):
            t0 = time.time(); t = agent.turn(llm, c, s, x); io = t["io"]
            r = dict(sec=time.time() - t0, read=io["read"] and bool(t["note"] or x.endswith("？")), chk=io["checked"] and bool(t["pick"]) and len(t["cands"]) == 3, ja=L.japanese(t["reply"]) and (not t["note"] or L.japanese(t["note"])), calls=io["calls"]); R.append(r)
            print(f"\n[{c}] {r['sec']:.1f}秒  呼び出し{io['calls']}回  読み取り{'○' if r['read'] else '×'}  候補{len(t['cands'])}件  点検{'○' if r['chk'] else '×'}  日本語{'○' if r['ja'] else '×'}  記憶「{t['note'] or 'なし'}」\n  あなた: {x}\n  コハク: {t['reply']}")
            for d in io["dropped"]: print(f"  (捨てた候補: {d['why']}) {d['text'][:60]}")
        mem = bool(s["turns"][0]["note"]) and 1 in [u[0] for u in s["turns"][1]["used"]]; agent.fix(s, 1, "発表は再来週の月曜に延期された"); fixed = s["turns"][0]["note"] == "発表は再来週の月曜に延期された" and len(s["turns"][0]["notes"]) == 2
        R[-1]["mem"] = mem and fixed; print(f"  記憶: 1回目の内容を2回目に思い出す{'○' if mem else '×'}  訂正{'○' if fixed else '×'}")
    n = len(R); rate = lambda k: sum(bool(r[k]) for r in R) / n; avg = sum(r["sec"] for r in R) / n; calls = sum(r["calls"] for r in R)
    rows = [("読み取り成功率 100%", f"{rate('read'):.0%}", rate("read") == 1), ("候補点検成功率 100%", f"{rate('chk'):.0%}", rate("chk") == 1), ("日本語応答率 100%", f"{rate('ja'):.0%}", rate("ja") == 1),
            ("記憶の想起・訂正 (3条件)", f"{sum(bool(r.get('mem')) for r in R)}/3", sum(bool(r.get("mem")) for r in R) == 3), ("呼び出し 1応答3回", f"{calls}回 / {n}応答", calls == 3 * n), ("平均応答時間 15秒以内 (目標)", f"{avg:.1f}秒", avg <= 15)]
    print("\n── アプリの品質基準 (研究仮説の判定とは別) ──"); [print(f"  {'合格' if ok else '不合格'}  {name}: {v}") for name, v, ok in rows]
    print("\nすべて合格です。" if all(ok for *_, ok in rows) else "\n不合格の項目があります。この状態で7日間の実験を始めないでください。別のモデルを試す場合: python app.py check ollama モデル名")
    sys.exit(0 if all(ok for *_, ok in rows) else 1)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "check": return check()
    if cmd not in ("run", "cf", "reveal"): return print(__doc__)
    new = not (DATA / "exp.bin").exists(); pw = os.environ.get("KOKORO_PASS") or getpass.getpass("新しい合言葉を決めてください (8文字以上): " if new else "合言葉: ")
    if len(pw) < 8: sys.exit("合言葉は8文字以上にしてください。")
    if new and not os.environ.get("KOKORO_PASS") and getpass.getpass("もう一度: ") != pw: sys.exit("一致しません。")
    try: ex = Experiment(Vault(pw))
    except InvalidToken: sys.exit("合言葉が違います。")
    except L.LLMError as e: sys.exit(str(e))
    if cmd == "reveal": ex.reveal(force=True); return print("開示しました。python app.py で結果を見られます。")
    if cmd == "cf":
        if not (ex.e and ex.e["revealed"]): sys.exit("反実仮想テストは、開示の後に実行してください (先に行うと条件が分かってしまいます)。")
        o = ex.counterfactual(); print(json.dumps({k: v for k, v in o.items() if k != "detail"}, ensure_ascii=False, indent=1)); return
    token = secrets.token_urlsafe(24); srv = ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("KOKORO_PORT", 0))), None); port = srv.server_address[1]; srv.RequestHandlerClass = handler(ex, token, port); url = f"http://127.0.0.1:{port}/#{token}"
    print(f"\n開いてください: {url}\n終了: Ctrl+C", flush=True)
    if not os.environ.get("KOKORO_NOBROWSER"): webbrowser.open(url)
    try: srv.serve_forever()
    except KeyboardInterrupt: print("\n終了しました。")


if __name__ == "__main__": main()
