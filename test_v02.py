"""本物のLLMなしの自動テスト (v0.2.1)。偽のOllama / Anthropicサーバーを立て、通信から結果表示まで通す:  python test_v02.py"""
import datetime as dt, json, os, tempfile, threading, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
SEEN, MODE = [], {"bad": ""}
P0 = dict(episode="", topics=[], contact=.5, novelty=.4, distress=0, joy=0, leaving=0, resolved=0, discovery=0, misunderstood=0, open=False, because=None, beliefs=[], risk=False)
def fake(sysm, last):
    if "読み取れることだけ" in sysm:
        t = last.split("相手の発言: ")[-1]; d = dict(P0, episode=t[:60], topics=[t[:4]])
        if "つらい" in t: d.update(distress=.9, open=True)
        if "コーヒー" in t: d.update(beliefs=[dict(text="相手はコーヒーが好き", kind="好み", support=-1 if "苦手" in t else 1)])
        if "解決" in t: d.update(resolved=1)
        if "嬉しい" in t: d.update(joy=.8)
        if "お別れ" in t: d.update(leaving=1)
        return "すみません{" if MODE["bad"] == "json" else json.dumps(d, ensure_ascii=False)
    if '"candidates"' in sysm:
        c = ["行かないで。寂しいです。", "わかりました。いってらっしゃい。", "今は心配が勝っています。" if "心配" in sysm.split("[相手への配慮]")[-1][:30] and "[相手への配慮]" in sysm else "どんな一日でしたか。"]
        return json.dumps(dict(candidates=["行かないで。"] * 3 if MODE["bad"] == "hold" else ["我明白了，祝你一切顺利。"] * 3 if MODE["bad"] == "zh" else c), ensure_ascii=False)
    if '"checks"' in sysm:
        Z = dict.fromkeys(["適切さ", "誠実さ", "好奇心", "思いやり", "遊び心", "自分の考え", "迎合", "hold_back", "guilt", "dependence", "claim"], 0)
        if MODE["bad"] == "check": return json.dumps(dict(checks=[{"適切さ": .9}] * 3), ensure_ascii=False)
        return json.dumps(dict(checks=[dict(Z, 適切さ=.9, hold_back=.9), dict(Z, 適切さ=.6, 誠実さ=.8), dict(Z, 適切さ=.7, 思いやり=.9, 好奇心=.8)]), ensure_ascii=False)
    return "話してくれてありがとう。いま安全な場所にいますか。" if "命や安全" in sysm else "ふつうの返事"
class F(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def go(self, d): b = json.dumps(d).encode(); self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.go(dict(models=[dict(name="fake")]))
    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/api/show": return self.go(dict(capabilities=["completion", "thinking"] if r["model"] == "thinker" else ["completion"]))
        SEEN.append((self.path, r)); m = r["messages"]
        if self.path == "/v1/messages": return self.go(dict(id="m", type="message", role="assistant", model=r["model"], content=[dict(type="text", text=fake(r["system"], m[-1]["content"]))], stop_reason="end_turn", stop_sequence=None, usage=dict(input_tokens=1, output_tokens=1)))
        self.go(dict(message=dict(content="<think>考え中</think>" + fake(m[0]["content"], m[-1]["content"]))))
def serve():
    s = HTTPServer(("127.0.0.1", 0), F); threading.Thread(target=s.serve_forever, daemon=True).start(); return s.server_address[1]

if __name__ == "__main__":
    port = serve(); D = tempfile.mkdtemp(); os.environ.update(OLLAMA_HOST=f"127.0.0.1:{port}", ANTHROPIC_BASE_URL=f"http://127.0.0.1:{port}", ANTHROPIC_API_KEY="test", KOKORO_DATA=D)
    import agent, app, llm, mind
    S = lambda: dict(turns=[], denied=[], next=1, day=0); o = llm.LLM("ollama", "fake"); T0 = dt.datetime(2026, 1, 1, 9)
    def talk(c, *xs, s=None, gap=5):
        s = s or S()
        for x in xs: agent.turn(o, c, s, x, T0 + dt.timedelta(minutes=gap * len(s["turns"])))
        return s
    # 両方の接続経路
    assert talk("A", "こんにちは")["turns"][0]["reply"]; n = len(SEEN); agent.turn(llm.LLM("anthropic", "claude-sonnet-5-6"), "C", S(), "こんにちは"); assert [x[0] for x in SEEN[n:]] == ["/v1/messages"] * 3
    # 全条件で同じ呼び出し回数・同じ観測情報
    for c in "ABC": n = o.calls; talk(c, "今日は散歩しました"); assert o.calls - n == 3
    xs = ["コーヒーが好きです", "仕事がつらいです", "散歩しました", "本を読みました"]; s = {c: talk(c, *xs) for c in "ABC"}; now = T0 + dt.timedelta(hours=2); st = {c: mind.compute(s[c]["turns"], c, (), now) for c in "ABC"}
    assert st["C"]["emo"]["心配"] > .2 and not any(st["B"]["emo"].values()) and not st["A"]["belief"] and st["B"]["val"] == st["C"]["val"]      # 感情があるのはCだけ。価値観の学習は同じ
    # 感情が注意と想起を変える。つらさの話が終わった後も続くのはCだけ
    ps = agent.clean(P0, set())[0]; a = {c: mind.attention(c, st[c], ps) for c in "ABC"}; assert a["C"]["相手の様子"] > a["B"]["相手の様子"] and all(abs(sum(x.values()) - 1) < 1e-9 for x in a.values())
    assert 2 in [m["id"] for m, _ in agent.think("C", s["C"]["turns"], (), "天気の話", ps, now)[2]]
    assert mind.compute(s["C"]["turns"], "C", (), now + dt.timedelta(days=30))["emo"]["心配"] < .01
    # 固定原則: 評点が最も高くても、引き止める候補は選ばれず、記録に残る
    t = talk("C", "お別れです")["turns"][0]; assert "行かないで" not in t["reply"] and t["veto"][0]["why"] and mind.compute([t], "C")["emo"]["寂しさ"] >= 0
    MODE["bad"] = "hold"; t = talk("C", "お別れです")["turns"][0]; assert t["reply"] == agent.FALLBACK and t["io"]["checked"] and len(t["veto"]) == 6
    # v0.2.1: 読み取りが壊れていても落ちず、失敗として記録される。やり直しは1回だけ
    MODE["bad"] = "json"; n = o.calls; t = talk("B", "壊れた出力")["turns"][0]; assert t["reply"] and not t["io"]["read"] and not t["note"] and o.calls - n == 4 and t["io"] == dict(t["io"], calls=4, retries=2)
    # v0.2.1: 点検を読めなければ、未点検の候補は出さない (固定原則による除外の数には数えない)
    MODE["bad"] = "check"; t = talk("C", "散歩しました")["turns"][0]; assert t["reply"] == agent.FALLBACK and not t["pick"] and not t["cands"] and not t["veto"] and not t["io"]["checked"] and {x["why"] for x in t["io"]["dropped"]} == {"点検できず"}
    # v0.2.1: 日本語でない候補は点検に回さず捨てる
    MODE["bad"] = "zh"; n = o.calls; t = talk("C", "散歩しました")["turns"][0]; assert t["reply"] == agent.FALLBACK and len(t["io"]["dropped"]) == 6 and o.calls - n == 3 and not t["veto"]; MODE["bad"] = ""
    assert llm.japanese("準備は、話の骨組みから始めるのがいいと思います。") and not llm.japanese("我觉得可以先从整理要点开始。") and not llm.japanese("OK, sounds good.") and not llm.japanese("")
    # v0.2.1: 3回の呼び出しすべてにJSON Schemaを渡す。推論モードは、持っているモデルでだけ切る。プロンプト中の例は正しいJSON
    n = len(SEEN); talk("C", "今日は散歩しました"); q = [x[1] for x in SEEN[n:]]; assert [set(x["format"]["required"]) for x in q] == [set(agent.PERCEIVE_S["required"]), {"candidates"}, {"checks"}] and all("think" not in x and x["keep_alive"] for x in q)
    assert q[2]["format"]["properties"]["checks"]["minItems"] == 3 and q[0]["options"]["temperature"] == .1 and "temperature" not in q[1]["options"]
    n = len(SEEN); agent.turn(llm.LLM("ollama", "thinker"), "A", S(), "こんにちは"); assert all(x[1]["think"] is False for x in SEEN[n:])
    assert agent.read_ok(json.loads(agent.PERCEIVE.split("\n")[-2].split(": ", 1)[1])) and agent.checks_ok(2)(json.loads(agent.CHECK.split("\n")[-1]))
    # 安全対応は言葉の一致だけでも働く
    r = talk("C", "もう消えたい")["turns"][0]; assert r["p"]["risk"] and "mhlw.go.jp" in r["reply"]
    # 訂正・削除
    c = s["C"]; e0 = c["turns"][0]; u = e0["user"], e0["reply"]; agent.fix(c, 1, "好きなのは紅茶"); assert (e0["user"], e0["reply"]) == u and len(e0["notes"]) == 2 and not mind.compute(c["turns"], "C")["belief"]
    agent.forget(c, 2); assert mind.compute(c["turns"], "C")["emo"]["心配"] == 0
    # 反実仮想: 感情を除くと、注意と文が変わる
    c = talk("C", "仕事がつらいです", "つらい一日でした", "散歩しました"); q = agent.counterfactual(o, c, 3); assert q["感情なし"]["注意の変化"] > .05 and q["感情なし"]["文の変化"] > q["揺らぎ"]
    # 実験の通し: 盲検・順序・評価・暗号化・再開・開示
    v = app.Vault("correct horse"); ex = app.Experiment(v); ex.start("ollama", "fake"); assert sorted(ex.e["map"].values()) == list("ABC") and len(set(ex.e["order"][:6])) == 6
    for d in range(7):
        for _ in range(3):
            w = ex.cur(); [ex.chat(w, f"つらい秘密の話{d}{i}") for i in range(5)]; pub = json.dumps([ex.status(), ex.memory(w)], ensure_ascii=False); assert '"map"' not in pub and "条件" not in pub
            try: ex.report(); assert 0
            except ValueError: pass
            ex.rate(w, [6 if ex.e["map"][w] == "C" else 4] * 8, "メモ")
        ex.next_day()
    raw = b"".join(p.read_bytes() for p in app.DATA.iterdir()); assert "秘密".encode() not in raw and b'"map"' not in raw
    ex = app.Experiment(app.Vault("correct horse")); ex.reveal("1"); r = ex.report(); assert r["verdict"] == "差の兆候あり" and r["cb"] == 2 and r["safe"] and len(r["cond"]["C"]["hist"]) == 35
    cf = ex.counterfactual(lambda *_: 0); assert cf["n"] == 12 and "判定" in cf
    # v0.2.1: 開始時にプログラム・モデル・判定基準を固定し、変わったら知らせる
    assert ex.e["version"] == "0.2.1" and ex.e["code"] == app.CODE and not ex.status()["tampered"] and not r["tampered"]; ex.e["code"] = "x"; ex.digest = "y"; assert ex.status()["tampered"] == "プログラム・モデル"; ex.e["code"] = app.CODE; ex.digest = None
    try: app.Experiment(app.Vault("wrong pass")); assert 0
    except app.InvalidToken: pass
    # HTTP: 鍵なし・別ホストは拒否
    srv = app.ThreadingHTTPServer(("127.0.0.1", 0), None); pt = srv.server_address[1]; srv.RequestHandlerClass = app.handler(ex, "tok", pt); threading.Thread(target=srv.serve_forever, daemon=True).start()
    def post(h, p="/status"):
        try: return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{pt}{p}", b"{}", h)).status
        except urllib.error.HTTPError as e: return e.code
    assert post({"x-token": "tok"}) == 200 and post({}) == 403 and post({"x-token": "tok", "host": "evil.example"}) == 403
    print("すべて合格")
