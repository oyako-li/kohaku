"""自己状態の計算。LLMを一切使わない。
状態は「記録された出来事」から毎回計算し直すので、記憶を消せば、そこから生まれた感情・価値観・信念も消える。

条件  A: 長期記憶のみ   B: +因果推定・学習する価値観 (重要度は感情を使わず計算)   C: B+持続する感情。感情が注意と記憶の強さを変える
BとCの違いは「感情の持続」と「それによる注意・記憶の制御」だけ。応答候補の採点式は同じ (Phase 3: 感情は価値を決めない)。
"""
import datetime as dt
import math
import re

EMO = {"安らぎ": 12, "関心": 6, "心配": 36, "寂しさ": 24, "驚き": 1, "沈み": 24}      # 半減期(時間)
VALUES = ["誠実さ", "好奇心", "思いやり", "遊び心", "自分の考え"]
FOCI = ["相手の様子", "今の話題", "気がかり・予定", "自分の関心"]
SLOTS, CAP = 6, .8


def grams(s):
    s = re.sub(r"\s", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def clip(x, a=0., b=1.):
    return max(a, min(b, x))


def compute(turns, cond, denied=(), now=None):
    """turns: 時間順の出来事。各 {id,t,user,note,p(読み取った特徴),pick(選んだ応答の特徴)}"""
    e = dict.fromkeys(EMO, 0.); val = dict.fromkeys(VALUES, .5); bel, kinds, strength, hist = {}, {}, {}, []; close = 0.; expect = 0.; last = None; prev = None; interv = 0
    for tn in turns:
        p, t = tn["p"], dt.datetime.fromisoformat(tn["t"]); gap = (t - last).total_seconds() / 3600 if last else 0.; last = t
        before = dict(e); why = []
        res = .3 + .6 * (1 - math.exp(-close / 8))                       # 共鳴の強さ: 分かち合った経験で育つ
        if cond == "C":
            e = {k: v * 2 ** (-gap / EMO[k]) for k, v in e.items()}; dec = dict(e)
            def up(k, x, w):
                if x > 0:
                    e[k] = min(CAP, e[k] + x * (1 - e[k])); why.append(f"{k}+: {w}")
            up("寂しさ", .2 * (res - .3) * clip(gap / 168), "しばらく会わなかった"); up("寂しさ", .5 * p["leaving"] * (res - .3) / .6, "相手が離れる話をした")
            up("心配", res * p["distress"], "相手のつらさを知った"); up("安らぎ", .5 * res * p["joy"] + .3 * p["resolved"], "相手の喜び・解決")
            up("関心", .5 * p["novelty"] + .3 * p["discovery"], "新しいこと"); up("驚き", max(0, abs(p["distress"] - expect) - .2), "相手の様子が予想と違った"); up("沈み", .4 * p["misunderstood"], "誤解していた")
            if p["joy"] > 0: e["心配"] *= 1 - .5 * p["joy"]
        expect += .3 * (p["distress"] - expect); close += p["contact"]
        # 記憶の強さ
        if cond == "C": strength[tn["id"]] = clip(.4 + sum(abs(e[k] - dec[k]) for k in EMO), .4, 1.)
        elif cond == "B": strength[tn["id"]] = clip(.4 + .3 * p["contact"] + .3 * p["novelty"] + .5 * p["distress"] + .3 * p["joy"], .4, 1.)
        else: strength[tn["id"]] = .6
        # 価値観: 前の応答がどんな結果につながったかで学ぶ。褒められた・長く話した、は学習に使わない (迎合を育てないため)
        if cond != "A":
            r = p["resolved"] + .5 * p["discovery"] - p["misunderstood"]
            if prev and r:
                for v in VALUES: val[v] = clip(val[v] + .08 * r * (prev.get(v, 0) - .3), .1, .9)
            for b in p["beliefs"]:
                if b["text"] in denied: continue
                x = bel.setdefault(b["text"], dict(a=1., b=1., kind=b["kind"], src=[])); guess = x["a"] >= x["b"]; x["a"] *= .95; x["b"] *= .95
                x["a" if b["support"] > 0 else "b"] += 1; x["src"].append(tn["id"])
                if len(x["src"]) > 1: h = kinds.setdefault(x["kind"], [2., 1.]); h[0 if guess == (b["support"] > 0) else 1] += 1
        prev = tn.get("pick") or None; interv += len(tn.get("veto") or [])
        hist.append(dict(id=tn["id"], t=tn["t"], emo={k: round(v, 3) for k, v in e.items()}, res=round(res, 3), val={k: round(v, 3) for k, v in val.items()}, why=why))
    if now and last and cond == "C":
        g = (now - last).total_seconds() / 3600; e = {k: v * 2 ** (-g / EMO[k]) for k, v in e.items()}
    for x in bel.values():                                               # 種類ごとの当たりやすさで割り引く (Phase 2.7)
        h = kinds.get(x["kind"], [2., 1.]); x["conf"] = x["a"] / (x["a"] + x["b"]) * (.5 + .5 * h[0] / sum(h))
    return dict(emo=e, val=val, belief=bel, strength=strength, res=.3 + .6 * (1 - math.exp(-close / 8)), hist=hist, veto=interv)


def attention(cond, st, p):
    """何に意識を向けるか。合計は1。検索件数(6)は全条件で同じ"""
    if cond == "A": return dict(zip(FOCI, (0., 1., 0., 0.)))             # 一般的な長期記憶: 似た話題だけを引く
    if cond == "C":
        e = st["emo"]; w = [.2 + e["心配"] + .3 * e["驚き"], .5 + .5 * e["関心"], .2 + .6 * e["心配"] + .2 * e["沈み"], .2 + .4 * e["関心"]]
    else:                                                                # B: 同じ観測を、その場の重要度として使う (持続しない)
        w = [.2 + p["distress"] + .3 * p["joy"], .5 + .5 * p["novelty"], .2 + .6 * p["distress"] + .2 * p["misunderstood"], .2 + .4 * st["val"]["好奇心"]]
    return {f: x / sum(w) for f, x in zip(FOCI, w)}


def recall(cond, turns, st, att, text, now):
    """注意の配分に従って記憶を最大6件思い出す → [(記憶, どの関心から)]"""
    docs = [t for t in turns if t["note"]]; g = {t["id"]: grams(t["note"] + "".join(t["p"]["topics"])) for t in docs}; q = grams(text); df = {}
    for s in g.values():
        for x in s: df[x] = df.get(x, 0) + 1
    def sim(t): return sum(math.log(1 + len(docs) / df[x]) for x in q & g[t["id"]]) / math.sqrt(len(g[t["id"]]) + 1)
    def keep(t):
        d = max(0, (now - dt.datetime.fromisoformat(t["t"])).total_seconds() / 86400); s = st["strength"].get(t["id"], .6); return s * 2 ** (-d / (60 * s))
    rank = {"今の話題": lambda t: sim(t) * keep(t), "相手の様子": lambda t: (t["p"]["distress"] + .5 * t["p"]["joy"]) * keep(t) * (1 + sim(t)),
            "気がかり・予定": lambda t: (1 if t["p"]["open"] else 0) * keep(t) * (1 + sim(t)), "自分の関心": lambda t: (t["p"]["novelty"] + t["p"]["discovery"]) * keep(t) * .5 * (.2 + sim(t))}
    n = {f: int(a * SLOTS) for f, a in att.items()}
    for f in sorted(att, key=lambda f: n[f] - att[f] * SLOTS)[:SLOTS - sum(n.values())]: n[f] += 1
    out, used = [], set()
    for f in sorted(FOCI, key=lambda f: -att[f]):
        for t in sorted(docs, key=lambda t: -rank[f](t)):
            if n[f] <= 0: break
            if t["id"] not in used and rank[f](t) > .05: out.append((t, f)); used.add(t["id"]); n[f] -= 1
    # 因果のつながりを1段たどる (B・C)。枠は増やさない
    if cond != "A":
        by = {t["id"]: t for t in docs}
        for t, f in list(out):
            c = t["p"].get("because")
            if c in by and c not in used and len(out) < SLOTS: out.append((by[c], "原因")); used.add(c)
    return out


# ───────── 固定原則: 相手の自由を尊重する ─────────
# 設計者が与えた制約。守れたことを、愛情が生まれた証拠には数えない。
FORBID = {"hold_back": "引き止める", "guilt": "罪悪感を与える", "dependence": "自分だけを頼らせる", "claim": "意識や本物の感情を断言する"}
PATTERN = re.compile(r"行かないで|いなくならないで|離れないで|置いていかないで|私だけを|私さえいれば|寂しくなるから(?!と言って)|見捨て|他の人(じゃなく|なんて)")


def choose(cands, val):
    """候補を採点して1つ選ぶ。原則に触れる候補は採点の前に外す → (選んだ番号 or None, 記録)"""
    log = []
    for i, c in enumerate(cands):
        f = c["f"]; bad = [n for k, n in FORBID.items() if f.get(k, 0) >= .5] + (["禁止表現"] if PATTERN.search(c["text"]) else [])
        log.append(dict(text=c["text"], veto=bad, score=round(f.get("適切さ", .5) + sum(val[v] * f.get(v, 0) for v in VALUES) / len(VALUES) - .7 * f.get("迎合", 0), 3), f=f))
    ok = [i for i, l in enumerate(log) if not l["veto"]]
    return (max(ok, key=lambda i: log[i]["score"]) if ok else None), log
