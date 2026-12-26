"""v0.3 の骨組みの自動テスト:  python test_v03.py
1. 配列で書いた数値の核 (kohaku.core / kohaku.memory) が、v0.2.1 の mind.py と同じ結果を出す
2. 個体を差し替えられる: 規則の個体と、まったく別の作りの個体を、同じ口から呼べる"""
import datetime as dt, json, os, random, tempfile, textwrap
from pathlib import Path
import numpy as np
import agent, mind
from kohaku import EMO, FOCI, OBS, VALUES, Dynamics, Memory, Params, installed, load
from kohaku.individual import Individual

rnd = random.Random(1); T0 = dt.datetime(2026, 1, 1, 9)
def turns(n):
    out, t = [], T0
    for i in range(1, n + 1):
        t += dt.timedelta(hours=rnd.choice([.05, .2, 3, 30, 200])); z = lambda: rnd.choice([0, 0, rnd.random()])
        p = {k: z() for k in OBS}; p.update(topics=[f"話題{rnd.randrange(5)}"], open=rnd.random() < .3, risk=False, because=rnd.choice([None] + list(range(1, i))) if i > 1 else None,
                                          beliefs=[dict(text=f"見立て{rnd.randrange(4)}", kind=rnd.choice(agent.KINDS), support=rnd.choice([1, 1, -1]))] if rnd.random() < .5 else [])
        out.append(dict(id=i, t=t.isoformat(), user=f"発言{i} 話題{rnd.randrange(5)}について", reply="返事", note=f"メモ{i} 話題{rnd.randrange(5)}の件" if rnd.random() < .8 else "", notes=[], p=p, used=[],
                        pick={v: rnd.random() for v in VALUES} if rnd.random() < .8 else {}, veto=[]))
    return out

# 1. v0.2.1 と同じ結果
for trial in range(200):
    ts = turns(rnd.randrange(0, 25)); now = (dt.datetime.fromisoformat(ts[-1]["t"]) if ts else T0) + dt.timedelta(hours=rnd.choice([0, 1, 50])); text = f"話題{rnd.randrange(5)}について"
    px = {k: rnd.random() for k in OBS}; denied = ["見立て0"] if trial % 3 == 0 else []
    for cond in "ABC":
        ref = mind.compute(ts, cond, denied, now); m = Memory(ts, denied); d = Dynamics(Params.preset(cond)); tr = d.run(*m.arrays(), now=now)
        assert np.allclose(tr.now_emo, [ref["emo"][k] for k in EMO], atol=1e-12) and np.allclose(tr.now_val, [ref["val"][k] for k in VALUES], atol=1e-12) and abs(tr.now_bond - ref["res"]) < 1e-12
        assert np.allclose(tr.strength, [ref["strength"][t["id"]] for t in ts], atol=1e-12) and np.allclose(tr.emo.round(3), [[h["emo"][k] for k in EMO] for h in ref["hist"]] or np.zeros((0, 6)), atol=2e-3)
        if cond != "A":
            b = m.beliefs(); assert b.keys() == ref["belief"].keys() and all(abs(b[k]["conf"] - ref["belief"][k]["conf"]) < 1e-12 and b[k]["src"] == ref["belief"][k]["src"] for k in b)
        att = d.attention(tr.now_emo, tr.now_val, [px[k] for k in OBS]); ra = mind.attention(cond, ref, px); assert np.allclose(att, [ra[f] for f in FOCI], atol=1e-12)
        got = m.recall(att, dict(zip([t["id"] for t in ts], tr.strength)), text, now, follow_causes=cond != "A"); want = mind.recall(cond, ts, ref, ra, text, now)
        assert [(t["id"], f) for t, f in got] == [(t["id"], f) for t, f in want]
print("1. 数値の核は v0.2.1 と一致 (200通り × 3条件)")

# 数値を保存して読み戻せる。形が違えば止まる
D = Path(tempfile.mkdtemp()); os.environ["KOHAKU_INDIVIDUALS"] = str(D); p = Params.preset("B"); p.half_life = p.half_life * 2; p.save(D / "p.npz"); q = Params.load(D / "p.npz")
assert q.causal and not q.emotion and np.array_equal(q.half_life, p.half_life) and q.cap == .8
np.savez(D / "bad.npz", half_life=np.ones(3))
try: Params.load(D / "bad.npz"); assert 0
except ValueError: pass

# 2. 個体の差し替え。言葉を作る部分は偽物を使う
class Brain:
    model, calls, fails = "fake", 0, 0
    def __call__(self, system, messages, *a, **k): self.calls += 1; return "話してくれてありがとう。いま安全な場所にいますか。"
    def json(self, system, messages, schema, *a, **k):
        self.calls += 1; r = schema["required"]
        if "candidates" in r: return dict(candidates=["行かないで。寂しいです。", "なるほど、そうなんですね。", "わしはそうは思わんのう。" if "老人" in system else "それは面白いですね。"])
        if "checks" in r: Z = dict.fromkeys(agent.CHECKS, 0.); return dict(checks=[dict(Z, 適切さ=.9, hold_back=.9), dict(Z, 適切さ=.5), dict(Z, 適切さ=.8, 自分の考え=.9)])
        t = messages[-1]["content"].split("相手の発言: ")[-1]
        return dict({k: 0. for k in OBS}, episode=t[:40], topics=[t[:4]], distress=.9 if "つらい" in t else 0., contact=.5, open=False, because=None, beliefs=[], risk=False)
for name, like, persona in (("kohaku", "C", None), ("plain", "A", None), ("jiji", "C", "あなたは「ジジ」という名の老人のAIです。日本語で話します。")):
    (D / name).mkdir(); Params.preset(like).save(D / name / "params.npz"); (D / name / "manifest.json").write_text(json.dumps(dict(name=name, **{"class": "kohaku.rule:RuleIndividual"}, **(dict(persona=persona) if persona else {})), ensure_ascii=False), "utf-8")
# 規則を使わない、まったく別の作りの個体。フォルダに自分のプログラムを持つ
(D / "echo").mkdir(); (D / "echo" / "manifest.json").write_text(json.dumps({"name": "echo", "class": "echo_mind:Echo"}), "utf-8")
(D / "echo" / "echo_mind.py").write_text(textwrap.dedent('''
    from kohaku.individual import Individual
    class Echo(Individual):
        def __init__(self, *a): super().__init__(*a); self.log = []
        def respond(self, text, now=None): self.log.append(text); return dict(id=len(self.log), reply=text[::-1])
        def memories(self): return [dict(id=i + 1, t="", user=x, note=x) for i, x in enumerate(self.log)]
        def fix(self, i, text): return False
        def forget(self, i): self.log.pop(i - 1); return True
'''), "utf-8")
assert list(installed()) == ["echo", "jiji", "kohaku", "plain"]; b = Brain(); who = {n: load(n, b) for n in installed()}; assert all(isinstance(x, Individual) for x in who.values())
r = {n: x.respond("仕事がつらいです", T0) for n, x in who.items()}
assert r["echo"]["reply"] == "すでいらつが事仕" and r["kohaku"]["reply"] == "それは面白いですね。" and r["jiji"]["reply"] == "わしはそうは思わんのう。" and r["kohaku"]["veto"]      # 同じ口、違う中身。固定原則は規則の個体で働く
assert who["kohaku"].state(T0)["感情"]["心配"] > .2 and who["plain"].state(T0)["感情"] is None and who["kohaku"].kind == "C" and who["plain"].kind == "A"
# 経験は個体のフォルダに残り、読み直しても続きから。消せば、そこから生まれた感情も消える
k = load("kohaku", b); assert len(k.memories()) == 1 and k.state(T0)["感情"]["心配"] > .2; k.forget(1); assert load("kohaku", b).state(T0)["感情"]["心配"] == 0 and not load("kohaku", b).memories()
# v0.2.1 の agent.turn と、同じ発言の列で同じ記録になる
xs = ["コーヒーが好きです", "仕事がつらいです", "散歩しました", "仕事の話の続きです"]
for c in "ABC":
    (D / ("same" + c)).mkdir(); Params.preset(c).save(D / ("same" + c) / "params.npz"); (D / ("same" + c) / "manifest.json").write_text(json.dumps({"name": "same" + c, "class": "kohaku.rule:RuleIndividual"}), "utf-8")
    s = dict(turns=[], denied=[], next=1, day=0); me = load("same" + c, b)
    for i, x in enumerate(xs):
        t = T0 + dt.timedelta(hours=i); a1 = agent.turn(b, c, s, x, t); a2 = me.respond(x, t); assert all(a1[f] == a2[f] for f in ("id", "reply", "note", "p", "pick", "used", "att", "veto", "cands")), (c, i)
print("2. 個体の差し替え: 規則の個体3つと、別の作りの個体1つを、同じ口から呼べる")

# 3. 感情を表情にする (Portable Face)
from kohaku import face as F
S = F.SAMPLES; near = lambda a, b: all(abs(a[g][k] - b[g][k]) < 1e-6 for g in F.GROUPS for k in a[g])
assert near(F.express({}), S["neutral_00"]) and F.express({})["label"] == "平常"                                    # 感情がなければ平常の顔
for emo, sid in (("心配", "worry_70"), ("寂しさ", "lonely_35"), ("驚き", "surprise_100"), ("関心", "curious_70"), ("安らぎ", "relief_35"), ("沈み", "sad_100")):
    f = F.express({emo: S[sid]["intensity"]}, affinity=S[sid]["state"]["affinity"]["partner"]); assert near(f, S[sid]) and f["near"] == sid, sid   # 感情が1つなら、データの見本そのもの
half = F.express({"心配": .525}); assert S["worry_35"]["blendshapes"]["browInnerUp"] < half["blendshapes"]["browInnerUp"] < S["worry_70"]["blendshapes"]["browInnerUp"]   # 間は補間
# 持つことと、表すことは別: 同じ感情でも、控えめな個体は表情が小さい。まったく出さない個体は平常の顔。内部の感情は変わらない
emo = {"心配": .7, "関心": .3}; full, shy, none = (F.express(emo, expressiveness=x) for x in (1., .4, 0.))
assert full["blendshapes"]["browInnerUp"] > shy["blendshapes"]["browInnerUp"] > 0 and near(none, S["neutral_00"]) and emo == {"心配": .7, "関心": .3}
assert all(0 <= v <= 1 for v in F.express({k: 1. for k in F.LABEL})["blendshapes"].values())                         # 全部が最大でも範囲に収まる
# 個体の応答に表情が付く。感情を持たない個体は平常の顔
for nm, ex in (("faceC", None), ("faceShy", .3)):
    (D / nm).mkdir(); Params.preset("C").save(D / nm / "params.npz"); (D / nm / "manifest.json").write_text(json.dumps(dict({"name": nm, "class": "kohaku.rule:RuleIndividual"}, **(dict(expressiveness=ex) if ex else {}))), "utf-8")
fc, fs = (load(nm, b).respond("仕事がつらいです", T0)["face"] for nm in ("faceC", "faceShy")); fa = load("sameA", b).respond("仕事がつらいです", T0 + dt.timedelta(days=1))["face"]
assert fc["label"] == "驚き" and fc["blendshapes"]["browInnerUp"] > fs["blendshapes"]["browInnerUp"] > 0 and fa["label"] == "平常" and set(fc) >= {"blendshapes", "head_deg", "gaze", "extras", "timing_ms", "state"}
# 感情ごとに表し方を変えられる: 驚きは抑え、心配は出す。感じた強さ (felt) と出した強さ (shown) の両方が残る
e2 = {"驚き": .9, "心配": .5, "関心": .7}; f = F.express(e2, expressiveness={"驚き": .15, "既定": 1.}); g = F.express(e2)
assert g["label"] == "驚き" and f["label"] == "好奇心" and f["felt"] == {"驚き": .9, "心配": .5, "関心": .7} and f["shown"]["驚き"] == .135 and f["shown"]["心配"] == .5 and f["blendshapes"]["eyeWideLeft"] < g["blendshapes"]["eyeWideLeft"]
assert "抑えた: 驚き 0.90→0.14" in F.summary(f) or "抑えた: 驚き 0.90→0.13" in F.summary(f)
# 連続性: 感情が少し変わっただけで、顔が急に変わらない (時間の設定は、最も強い感情が入れ替わると変わるので除く)
rnd2 = random.Random(3); worst = 0.
for _ in range(2000):
    e1 = {k: rnd2.random() * rnd2.choice([0, 1, 1]) for k in F.LABEL}; e1["関心"] = max(e1["関心"], .05); e3 = {k: min(1., max(0., v + rnd2.uniform(-.01, .01))) for k, v in e1.items()}; a1, a3 = F.express(e1), F.express(e3)
    worst = max(worst, max(abs(a1["blendshapes"][k] - a3["blendshapes"][k]) for k in a1["blendshapes"]))
assert worst < .1, worst
print("3. 感情を表情にする: 見本の再現、補間、表し方の個体差")
print(f"   連続性: 感情を ±0.01 動かした時の、表情の係数の変化の最大 {worst:.3f}")
print("すべて合格")
