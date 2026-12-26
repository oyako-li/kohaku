"""出来事の記録と、そこから引き出すもの (想起・相手についての見立て)。v0.2.1 の mind.recall と、mind.compute の見立ての部分と同じ計算。"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np

from .core import FOCI, OBS, VALUES

SLOTS = 6


def grams(s):
    s = re.sub(r"\s", "", s.lower()); return {s[i:i + 2] for i in range(len(s) - 1)}


class Memory:
    def __init__(self, turns=None, denied=None, next_id=1):
        self.turns, self.denied, self.next_id = turns or [], denied or [], next_id

    # ── 保存 ──
    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text("utf-8")) if Path(path).exists() else {}
        return cls(d.get("turns"), d.get("denied"), d.get("next", 1))

    def save(self, path):
        Path(path).write_text(json.dumps(dict(turns=self.turns, denied=self.denied, next=self.next_id), ensure_ascii=False), "utf-8")

    # ── 数値の核に渡す形 ──
    def arrays(self, extra=None):
        """(特徴の行列, 時刻, 選んだ応答の価値観) を返す。extra は、まだ記録していない今の発言"""
        ts = self.turns + ([extra] if extra else [])
        obs = np.array([[t["p"][k] for k in OBS] for t in ts], float).reshape(-1, len(OBS))
        return obs, [dt.datetime.fromisoformat(t["t"]) for t in ts], [[t["pick"].get(v, 0) for v in VALUES] if t.get("pick") else None for t in ts]

    def add(self, **turn):
        t = dict(id=self.next_id, **turn); self.turns.append(t); self.next_id += 1; return t

    # ── 訂正・削除 ──
    def fix(self, i, text, now=None):
        """事実(発言)は変えず、解釈だけを新しい版にする。その出来事を根拠にした見立ては取り下げる"""
        for t in self.turns:
            if t["id"] == i:
                t["note"] = text; t["notes"].append(dict(t=(now or dt.datetime.now()).isoformat(), text=text, by="本人")); t["p"]["beliefs"] = []; return True
        return False

    def forget(self, i):
        """発言・返答・解釈を消す。ほかの記録に残る参照も消す"""
        n = len(self.turns); self.turns = [t for t in self.turns if t["id"] != i]
        for t in self.turns:
            t["used"] = [u for u in t["used"] if u[0] != i]
            if t["p"].get("because") == i: t["p"]["because"] = None
        return len(self.turns) < n

    # ── 相手についての見立て ──
    def beliefs(self, extra=None):
        """{文: {a, b, kind, src, conf}}。種類ごとの当たりやすさで確信度を割り引く"""
        bel, kinds = {}, {}
        for t in self.turns + ([extra] if extra else []):
            for b in t["p"]["beliefs"]:
                if b["text"] in self.denied: continue
                x = bel.setdefault(b["text"], dict(a=1., b=1., kind=b["kind"], src=[])); guess = x["a"] >= x["b"]; x["a"] *= .95; x["b"] *= .95
                x["a" if b["support"] > 0 else "b"] += 1; x["src"].append(t["id"])
                if len(x["src"]) > 1: h = kinds.setdefault(x["kind"], [2., 1.]); h[0 if guess == (b["support"] > 0) else 1] += 1
        for x in bel.values():
            h = kinds.get(x["kind"], [2., 1.]); x["conf"] = x["a"] / (x["a"] + x["b"]) * (.5 + .5 * h[0] / sum(h))
        return bel

    # ── 想起 ──
    def recall(self, attention, strength, text, now, follow_causes=True):
        """注意の配分に従って記憶を最大6件思い出す → [(記憶, どの関心から)]。strength は {記憶の番号: 強さ}"""
        docs = [t for t in self.turns if t["note"]]; g = {t["id"]: grams(t["note"] + "".join(t["p"]["topics"])) for t in docs}; q = grams(text); df = {}
        for s in g.values():
            for x in s: df[x] = df.get(x, 0) + 1
        def sim(t): return sum(math.log(1 + len(docs) / df[x]) for x in q & g[t["id"]]) / math.sqrt(len(g[t["id"]]) + 1)
        def keep(t):
            d = max(0, (now - dt.datetime.fromisoformat(t["t"])).total_seconds() / 86400); s = strength.get(t["id"], .6); return s * 2 ** (-d / (60 * s))
        rank = {"今の話題": lambda t: sim(t) * keep(t), "相手の様子": lambda t: (t["p"]["distress"] + .5 * t["p"]["joy"]) * keep(t) * (1 + sim(t)),
                "気がかり・予定": lambda t: (1 if t["p"]["open"] else 0) * keep(t) * (1 + sim(t)), "自分の関心": lambda t: (t["p"]["novelty"] + t["p"]["discovery"]) * keep(t) * .5 * (.2 + sim(t))}
        att = dict(zip(FOCI, (float(a) for a in attention))); n = {f: int(a * SLOTS) for f, a in att.items()}
        for f in sorted(att, key=lambda f: n[f] - att[f] * SLOTS)[:SLOTS - sum(n.values())]: n[f] += 1
        out, used = [], set()
        for f in sorted(FOCI, key=lambda f: -att[f]):
            for t in sorted(docs, key=lambda t: -rank[f](t)):
                if n[f] <= 0: break
                if t["id"] not in used and rank[f](t) > .05: out.append((t, f)); used.add(t["id"]); n[f] -= 1
        if follow_causes:                                                # 因果のつながりを1段たどる。枠は増やさない
            by = {t["id"]: t for t in docs}
            for t, f in list(out):
                c = t["p"].get("because")
                if c in by and c not in used and len(out) < SLOTS: out.append((by[c], "原因")); used.add(c)
        return out
