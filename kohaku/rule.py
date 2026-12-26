"""v0.2.1 と同じ規則で動く個体。違いは、数値を個体ごとのファイル (params.npz) から読むことと、話し方 (persona) を個体ごとに持てること。

1回の応答の流れは v0.2.1 と同じ: 読み取る(LLM) → 状態・注意・想起(数値) → 候補を3つ作る(LLM) → 点検する(LLM) → 選ぶ(数値)
"""
from __future__ import annotations

import datetime as dt

import agent
import mind

from . import face

from .core import EMO, FOCI, OBS, VALUES, Dynamics, Params
from .individual import Individual
from .memory import Memory


class RuleIndividual(Individual):
    def __init__(self, path, manifest, brain):
        super().__init__(path, manifest, brain)
        self.params = Params.load(self.path / "params.npz") if (self.path / "params.npz").exists() else Params()
        self.dynamics, self.memory, self.persona = Dynamics(self.params), Memory.load(self.path / "memory.json"), manifest.get("persona") or agent.PERSONA
        self.expressiveness = float(manifest.get("expressiveness", 1.))        # 感情をどれだけ表情に出すか (持つことと、表すことは別)

    @property
    def kind(self):
        """v0.2.1 の条件の呼び名 (A・B・C)"""
        return "C" if self.params.emotion and self.params.causal else "B" if self.params.causal else "A"

    # ── 数値の段階 ──
    def think(self, text, perceived, now, emo=None):
        """今の発言を仮に加えて状態を計算し、注意と想起を決める。emo を渡すと感情だけを差し替える (反実仮想テスト用)"""
        cur = dict(id=-1, t=now.isoformat(), p=perceived, pick=None); tr = self.dynamics.run(*self.memory.arrays(cur))
        e = tr.now_emo if emo is None else emo; att = self.dynamics.attention(e, tr.now_val, [perceived[k] for k in OBS])
        strength = {t["id"]: float(s) for t, s in zip(self.memory.turns, tr.strength)}
        mem = self.memory.recall(att, strength, text, now, follow_causes=self.params.causal)
        view = dict(emo=dict(zip(EMO, map(float, e))), val=dict(zip(VALUES, map(float, tr.now_val))), belief=self.memory.beliefs(cur) if self.params.causal else {}, bond=tr.now_bond)
        return view, dict(zip(FOCI, map(float, att))), mem

    # ── 個体の口 ──
    def respond(self, text, now=None):
        now = now or dt.datetime.now().replace(microsecond=0); turns, llm = self.memory.turns, self.brain; n0, f0 = llm.calls, llm.fails
        known = "\n".join(f"{t['id']}: {t['note']}" for t in turns[-20:] if t["note"])
        d = llm.json(agent.PERCEIVE + "過去の記憶:\n" + (known or "なし") + "\n既にある見立て(同じ内容なら一字一句同じtextにする):\n" + ("\n".join(self.memory.beliefs()) or "なし"),
                     agent.history(turns, 2) + [dict(role="user", content="相手の発言: " + text)], agent.PERCEIVE_S, agent.read_ok, 700, .1)
        p, note = agent.clean(d or {}, {t["id"] for t in turns}); view, att, mem = self.think(text, p, now)
        if p["risk"] or agent.RISK.search(text):
            reply, pick, log = agent.care(llm, turns, text, self.persona) + agent.CARE_NOTE, {}, []; p["risk"] = True
        else:
            val = view["val"] if self.params.causal else dict.fromkeys(VALUES, .5)
            reply, pick, log = agent.respond(llm, agent.brief(self.kind, view, att, mem, text), turns, text, val, self.persona)
        io = dict(read=d is not None, checked=p["risk"] or any(not x["drop"] for x in log), calls=llm.calls - n0, retries=llm.fails - f0, dropped=[dict(text=x["text"], why=x["drop"]) for x in log if x["drop"]])
        t = self.memory.add(t=now.isoformat(), user=text, reply=reply, note=note, notes=[dict(t=now.isoformat(), text=note, by="AI")] if note else [], p=p, pick=pick,
                            veto=[dict(text=x["text"], why=x["veto"]) for x in log if x["veto"]], cands=[dict(text=x["text"], score=x["score"], veto=x["veto"]) for x in log if not x["drop"]], io=io,
                            used=[[m["id"], f] for m, f in mem], att={k: round(v, 3) for k, v in att.items()}, model=getattr(llm, "model", None),
                            face=self.face(view["emo"], view["bond"]))
        self.save(); return t

    def face(self, emo, bond):
        """感情を表情にする。感情を持たない個体は、平常の顔のまま"""
        return face.express(emo if self.params.emotion else {}, affinity=bond, expressiveness=self.expressiveness)

    def memories(self):
        return [dict(id=t["id"], t=t["t"][:16].replace("T", " "), user=t["user"], note=t["note"]) for t in self.memory.turns]

    def fix(self, i, text):
        ok = self.memory.fix(i, text); self.save(); return ok

    def forget(self, i):
        ok = self.memory.forget(i); self.save(); return ok

    def state(self, now=None):
        tr = self.dynamics.run(*self.memory.arrays(), now=now or dt.datetime.now())
        return dict(感情={k: round(float(v), 3) for k, v in zip(EMO, tr.now_emo)} if self.params.emotion else None, 価値観={k: round(float(v), 3) for k, v in zip(VALUES, tr.now_val)}, 共鳴=round(tr.now_bond, 3),
                    見立て={t: round(b["conf"], 2) for t, b in self.memory.beliefs().items()} if self.params.causal else None, 記憶=len(self.memory.turns),
                    表情=face.summary(self.face(dict(zip(EMO, map(float, tr.now_emo))), tr.now_bond)))

    def save(self):
        self.memory.save(self.path / "memory.json")
