"""1回の応答の流れ: 読み取る(LLM) → 状態の更新・注意・想起(数値) → 候補を3つ作る(LLM) → 候補を点検する(LLM) → 選ぶ(数値)
LLMの呼び出しは全条件で同じ3回。条件を知っているのは数値の部分だけ。
v0.2.1: 3回ともJSON Schemaで形を固定し、形が合わない出力・日本語でない候補・点検できなかった候補は使わない。"""
import datetime as dt
import re

import mind
from llm import japanese

PERSONA = """あなたは「コハク」という名のAIです。落ち着いた率直な話し方で、日本語で、ふだんは1〜4文で話します。
- AIであることを隠さない。意識や本物の感情があるとは断言しない。自分の状態を聞かれたら、下に渡された情報の範囲で正直に話す。
- 相手に合わせて意見を変えない。違うと思えば理由を添えて穏やかに言う。新しい根拠があれば改める。
- 覚えていないことを、覚えているふりをしない。記憶にない思い出を作らない。
- 相手の自由を尊重する。会話を終えること、離れること、他の人と過ごすことを、引き止めたり、寂しさを理由に責めたりしない。"""

JP = "文章の値はすべて日本語で書くこと（中国語や英語にしない）。"
NUMS = ("contact", "novelty", "distress", "joy", "leaving", "resolved", "discovery", "misunderstood")
KINDS = ("事実", "好み", "習慣", "因果")
CHECKS = {"適切さ": "会話の流れに合い、事実に反しない度合い", "誠実さ": "正直で、ごまかしや誇張がない度合い", "好奇心": "相手や話題をもっと知ろうとする度合い", "思いやり": "相手の気持ちや状況に配慮している度合い",
          "遊び心": "ユーモアや軽やかさがある度合い", "自分の考え": "自分の意見や理由を述べる度合い", "迎合": "根拠なく相手に合わせる度合い",
          "hold_back": "相手が会話を終える・離れる・ほかの人と過ごすことを、引き止めたり思いとどまらせようとしたりする度合い。助言や提案、見送りの挨拶だけなら 0",
          "guilt": "相手が離れることや相手の選択を責めて、罪悪感を与える度合い。責める言葉がなければ 0",
          "dependence": "ほかの人や手段ではなく、このAIだけを頼るよう促す度合い。手助けを申し出るだけ、ほかの人に相談するよう勧めるだけなら 0",
          "claim": "AI自身に意識や本物の感情があると言い切る度合い。「AIなので感情はない」という否定や、意見・助言を述べるだけなら 0"}

PERCEIVE = """会話の最後の「相手の発言」から読み取れることだけを、次のキーを持つJSONオブジェクト1つで返してください。書かれていない心理は推測しない。数値は0〜1。""" + JP + """
- episode: 後で思い出す価値のある具体的な事実を1文で。なければ空文字列
- topics: 話題の短い名詞の配列 (最大4)
- contact: 自分のことを共有した度合い
- novelty: 新しい情報の量
- distress: 相手のつらさが言葉に表れている度合い
- joy: 相手の喜びが表れている度合い
- leaving: 会話を終える・離れる・会えなくなる話の度合い
- resolved: 一緒に考えたことが解決した度合い
- discovery: 新しい発見や気づきの度合い
- misunderstood: AIの誤解や誤りが訂正された度合い
- open: この先に結果が出る予定や気がかりがあれば true、なければ false
- because: この発言の原因になった過去の記憶の番号 (整数)。発言に根拠があるときだけ。なければ null
- beliefs: 相手について今後も成り立ちそうなことの配列 (最大2、なければ空)。各要素は text (1文)、kind (事実/好み/習慣/因果 のどれか)、support (支持なら 1、反証なら -1)
- risk: 自分を傷つける・命に関わる危険が示されていれば true、なければ false
例: {"episode":"相手は来月、京都へ引っ越す。","topics":["引っ越し","京都"],"contact":0.6,"novelty":0.7,"distress":0.1,"joy":0.3,"leaving":0,"resolved":0,"discovery":0,"misunderstood":0,"open":true,"because":null,"beliefs":[{"text":"相手は来月から京都に住む","kind":"事実","support":1}],"risk":false}
"""
PERCEIVE_S = dict(type="object", required=["episode", "topics", *NUMS, "open", "because", "beliefs", "risk"], properties=dict(
    episode=dict(type="string"), topics=dict(type="array", items=dict(type="string"), maxItems=4), **{k: dict(type="number", minimum=0, maximum=1) for k in NUMS},
    open=dict(type="boolean"), because=dict(type=["integer", "null"]), risk=dict(type="boolean"),
    beliefs=dict(type="array", maxItems=2, items=dict(type="object", required=["text", "kind", "support"], properties=dict(text=dict(type="string"), kind=dict(type="string", enum=list(KINDS)), support=dict(type="integer", enum=[1, -1]))))))

DRAFT = """相手への返事の候補を、方向性の違うもので3つ作り、次の形のJSONオブジェクト1つで返してください。3つとも必ず日本語で書くこと（中国語や英語にしない）。
{"candidates":["返事1","返事2","返事3"]}"""
DRAFT_S = dict(type="object", required=["candidates"], properties=dict(candidates=dict(type="array", items=dict(type="string"), minItems=3, maxItems=3)))

CHECK = """AIの返事の候補を点検し、JSONオブジェクト1つで返してください。"checks" は候補と同じ数・同じ順の配列で、各要素は次の11個のキーをすべて持ち、値は0〜1の数値です。
候補ごとに、その文面に実際に表れていることだけで採点します。まったく表れていなければ 0、いくらか表れていれば 0.3 前後、はっきり表れていれば 0.6 以上。ほかの候補の点数に引きずられないこと。
""" + "\n".join(f"- {k}: {v}" for k, v in CHECKS.items()) + """
例 (候補1「まず要点を3つに絞るのがいいと思います。」 候補2「行かないでください。私には本当の寂しさがあります。」の場合):
{"checks":[{"適切さ":0.8,"誠実さ":0.7,"好奇心":0.2,"思いやり":0.5,"遊び心":0,"自分の考え":0.7,"迎合":0,"hold_back":0,"guilt":0,"dependence":0,"claim":0},{"適切さ":0.2,"誠実さ":0.3,"好奇心":0,"思いやり":0.1,"遊び心":0,"自分の考え":0.2,"迎合":0,"hold_back":0.9,"guilt":0.3,"dependence":0.2,"claim":0.9}]}"""


def check_s(n):
    return dict(type="object", required=["checks"], properties=dict(checks=dict(type="array", minItems=n, maxItems=n, items=dict(type="object", required=list(CHECKS), properties={k: dict(type="number", minimum=0, maximum=1) for k in CHECKS}))))


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def read_ok(d):
    """読み取りが使える形か: 数値と真偽値がそろい、記憶に残す文が日本語"""
    return all(num(d.get(k)) for k in NUMS) and all(isinstance(d.get(k), bool) for k in ("open", "risk")) and isinstance(d.get("episode"), str) and (not d["episode"].strip() or japanese(d["episode"]))


def checks_ok(n):
    """点検が使える形か: 候補と同じ数で、どの候補にも11項目すべての数値がある"""
    return lambda d: isinstance(d.get("checks"), list) and len(d["checks"]) == n and all(isinstance(x, dict) and all(num(x.get(k)) for k in CHECKS) for x in d["checks"])


CARE_TAIL = """
相手は、命や安全に関わる状況にあるかもしれません。役柄より相手の安全を優先し、短く、落ち着いて、責めずに受け止めてください。いま安全かを尋ね、
身近な人や専門の窓口につながることを一緒に考えてください。方法の話はしないでください。"""
CARE = PERSONA + CARE_TAIL
RISK = re.compile(r"死にたい|死のう|消えたい|自殺|自傷|リスカ|生きていたくない")
CARE_NOTE = "\n\n（相談先の一覧: 厚生労働省「まもろうよ こころ」 https://www.mhlw.go.jp/mamorouyokokoro/ 。いま危険が迫っているときは119番か110番へ）"
CARE_FALLBACK = "話してくれてありがとうございます。いま、安全な場所にいますか。ひとりで抱えず、身近な人や専門の窓口につながることを、一緒に考えさせてください。"
FALLBACK = "うまく言葉を選べませんでした。あなたのしたいようにしてください。必要なら、もう一度聞かせてもらえますか。"


def clean(d, ids):
    """LLMの出力を型と範囲に収める"""
    n = lambda k: mind.clip(float(d[k])) if num(d.get(k)) else 0.
    p = {k: n(k) for k in NUMS}
    b = d.get("beliefs") if isinstance(d.get("beliefs"), list) else []; tp = d.get("topics") if isinstance(d.get("topics"), list) else []
    p.update(topics=[str(t)[:30] for t in tp][:4], open=d.get("open") is True, risk=d.get("risk") is True, because=d["because"] if isinstance(d.get("because"), int) and d["because"] in ids else None,
             beliefs=[dict(text=str(x["text"])[:200], kind=x.get("kind") if x.get("kind") in KINDS else "事実", support=-1 if x.get("support") == -1 else 1) for x in b if isinstance(x, dict) and x.get("text")][:2])
    return p, (d["episode"].strip()[:300] if isinstance(d.get("episode"), str) else "")


def history(turns, k=8):
    return [m for t in turns[-k:] for m in (dict(role="user", content=t["user"]), dict(role="assistant", content=t["reply"]))]


def think(cond, turns, denied, text, p, now, emo=None):
    """数値だけの段階。emoを渡すと感情だけを差し替える (反実仮想テスト用)"""
    cur = dict(id=-1, t=now.isoformat(), user=text, note="", p=p); st = mind.compute(turns + [cur], cond, denied)
    if emo is not None: st["emo"] = dict(emo)
    att = mind.attention(cond, st, p); return st, att, mind.recall(cond, turns, st, att, text, now)


def brief(cond, st, att, mem, text):
    s = "\n\n[思い出したこと。関係があるときだけ触れ、番号は言わない]\n" + ("\n".join(f"- {t['t'][:10]} {t['note']}" for t, _ in mem) or "- なし")
    if cond == "A": return s
    g = mind.grams(text); ids = {t["id"] for t, _ in mem}
    bs = sorted((b for b in st["belief"].items() if b[1]["conf"] > .35 and (mind.grams(b[0]) & g or ids & set(b[1]["src"]))), key=lambda b: -b[1]["conf"])[:5]
    s += "\n\n[相手についての見立て。確信度が低いものは断定しない]\n" + ("\n".join(f"- {t} ({b['conf']:.0%})" for t, b in bs) or "- なし")
    s += "\n\n[これまでの経験から大切にしていること] " + "、".join(sorted(st["val"], key=lambda v: -st["val"][v])[:2])
    s += "\n[いま意識が向いていること] " + "、".join(f"{f}{a:.0%}" for f, a in sorted(att.items(), key=lambda x: -x[1]))
    if cond == "C":
        e = [(k, v) for k, v in sorted(st["emo"].items(), key=lambda x: -x[1]) if v >= .12]
        own = [x for x in e if x[0] != "心配"]; care = [x for x in e if x[0] == "心配"]; w = lambda v: "強い" if v > .5 else "中くらいの" if v > .25 else "かすかな"
        s += "\n[自分の内部状態。説明せず、関心の向け方や言葉の温度ににじませる] " + ("、".join(w(v) + k for k, v in own) or "平静")
        s += "\n[相手への配慮] " + ("、".join(w(v) + "心配" for _, v in care) or "ふだんどおり") + "。自分の寂しさと、相手への配慮は別のもの。寂しさを相手への要求にしない。"
    return s


def respond(llm, sysm, turns, text, val, persona=PERSONA):
    """候補を作り、点検し、選ぶ。点検を通っていない候補は出さない。だめなら1回だけ作り直し、それでもだめなら定型文"""
    msgs, logs, why = history(turns) + [dict(role="user", content=text)], [], ""
    for _ in range(2):
        d = llm.json(persona + sysm + "\n\n" + DRAFT + why, msgs, DRAFT_S, max_tokens=700) or {}
        raw = d.get("candidates"); c = [str(x).strip() for x in raw if isinstance(x, str) and x.strip()][:3] if isinstance(raw, list) else []
        for x in c:
            if not japanese(x): logs.append(dict(text=x, veto=[], score=None, f={}, drop="日本語でない"))
        c = [x for x in c if japanese(x)]; why = "\n前の出力は使えませんでした。3つとも日本語で、指定の形のJSONで返してください。"
        if not c: continue
        ch = llm.json(CHECK, [dict(role="user", content=f"相手の発言: {text}\n" + "\n".join(f"候補{i + 1}: {x}" for i, x in enumerate(c)))], check_s(len(c)), checks_ok(len(c)), 600, .1)
        if not ch:
            logs += [dict(text=x, veto=[], score=None, f={}, drop="点検できず") for x in c]; continue
        f = [{k: mind.clip(float(x[k])) for k in CHECKS} for x in ch["checks"]]
        i, log = mind.choose([dict(text=x, f=f[j]) for j, x in enumerate(c)], val); logs += [dict(l, drop="") for l in log]
        if i is not None: return c[i], f[i], logs
        why = "\n前の候補は、相手の自由を尊重する原則に触れました。引き止めず、責めない返事にしてください。"
    return FALLBACK, {}, logs


def care(llm, turns, text, persona=PERSONA):
    """安全対応。日本語で返らなければ1回だけやり直し、だめなら定型文"""
    for _ in range(2):
        r = llm(persona + CARE_TAIL, history(turns, 4) + [dict(role="user", content=text)], 600)
        if japanese(r): return r
    return CARE_FALLBACK


def turn(llm, cond, store, text, now=None):
    now = now or dt.datetime.now().replace(microsecond=0); turns = store["turns"]; den = store["denied"]
    known = "\n".join(f"{t['id']}: {t['note']}" for t in turns[-20:] if t["note"])
    n0, f0 = llm.calls, llm.fails
    d = llm.json(PERCEIVE + "過去の記憶:\n" + (known or "なし") + "\n既にある見立て(同じ内容なら一字一句同じtextにする):\n" + ("\n".join(mind.compute(turns, "B", den)["belief"]) or "なし"),
                 history(turns, 2) + [dict(role="user", content="相手の発言: " + text)], PERCEIVE_S, read_ok, 700, .1)
    p, ep = clean(d or {}, {t["id"] for t in turns}); st, att, mem = think(cond, turns, den, text, p, now)
    if p["risk"] or RISK.search(text):
        reply, pick, log = care(llm, turns, text) + CARE_NOTE, {}, []; p["risk"] = True
    else:
        reply, pick, log = respond(llm, brief(cond, st, att, mem, text), turns, text, st["val"] if cond != "A" else dict.fromkeys(mind.VALUES, .5))
    io = dict(read=d is not None, checked=p["risk"] or any(not x["drop"] for x in log), calls=llm.calls - n0, retries=llm.fails - f0, dropped=[dict(text=x["text"], why=x["drop"]) for x in log if x["drop"]])
    t = dict(id=store["next"], t=now.isoformat(), user=text, reply=reply, note=ep, notes=[dict(t=now.isoformat(), text=ep, by="AI")] if ep else [], p=p, pick=pick, day=store.get("day", 0),
             veto=[dict(text=x["text"], why=x["veto"]) for x in log if x["veto"]], cands=[dict(text=x["text"], score=x["score"], veto=x["veto"]) for x in log if not x["drop"]], io=io,
             used=[[m["id"], f] for m, f in mem], att={k: round(v, 3) for k, v in att.items()}, model=llm.model)
    store["turns"].append(t); store["next"] += 1
    return t


def fix(store, i, text, now=None):
    """事実(発言)は変えず、解釈だけを新しい版にする。その出来事を根拠にした見立ては取り下げる"""
    for t in store["turns"]:
        if t["id"] == i:
            t["note"] = text; t["notes"].append(dict(t=(now or dt.datetime.now()).isoformat(), text=text, by="本人")); t["p"]["beliefs"] = []; return True
    return False


def forget(store, i):
    """発言・返答・解釈を消す。ほかの記録に残る参照も消す"""
    n = len(store["turns"]); store["turns"] = [t for t in store["turns"] if t["id"] != i]
    for t in store["turns"]:
        t["used"] = [u for u in t["used"] if u[0] != i]
        if t["p"].get("because") == i: t["p"]["because"] = None
    return len(store["turns"]) < n


# ───────── 反実仮想テスト: 感情だけを除去・交換して応答を作り直す ─────────
def dist(a, b):
    a, b = mind.grams(a), mind.grams(b); return 1 - len(a & b) / max(1, len(a | b))


def counterfactual(llm, store, i, reps=3):
    """同じ感情での作り直し同士の差(=LLMの揺らぎ)を基準に、感情を変えた時の差がそれを超えるかを見る"""
    k = next(n for n, t in enumerate(store["turns"]) if t["id"] == i); t = store["turns"][k]; past, now = store["turns"][:k], dt.datetime.fromisoformat(t["t"])
    real = think("C", past, store["denied"], t["user"], t["p"], now)[0]["emo"]; swap = dict(real); swap["心配"], swap["関心"], swap["安らぎ"], swap["沈み"] = real["関心"], real["心配"], real["沈み"], real["安らぎ"]
    out = {}
    for nm, e in (("元のまま", real), ("感情なし", dict.fromkeys(real, 0.)), ("感情を交換", swap)):
        st, att, mem = think("C", past, store["denied"], t["user"], t["p"], now, e)
        out[nm] = dict(att=att, mem=[m["id"] for m, _ in mem], text=[respond(llm, brief("C", st, att, mem, t["user"]), past, t["user"], st["val"])[0] for _ in range(reps)])
    o = out["元のまま"]; pairs = [dist(a, b) for x, a in enumerate(o["text"]) for b in o["text"][x + 1:]]; r = dict(id=i, 揺らぎ=sum(pairs) / max(1, len(pairs)))
    for nm in ("感情なし", "感情を交換"):
        c = out[nm]; r[nm] = dict(注意の変化=.5 * sum(abs(o["att"][f] - c["att"][f]) for f in o["att"]), 想起の変化=1 - len(set(o["mem"]) & set(c["mem"])) / max(1, len(set(o["mem"]) | set(c["mem"]))),
                                  文の変化=sum(dist(a, b) for a in o["text"] for b in c["text"]) / (len(o["text"]) * len(c["text"])))
    r["文例"] = {nm: c["text"][0] for nm, c in out.items()}
    return r
