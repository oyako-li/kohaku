"""個体の数値部分。LLMを使わない。v0.2.1 の mind.compute / mind.attention と同じ計算を、配列と行列で書いたもの。

状態は保存しない。記録された出来事を最初から順にたどって毎回計算し直すので、記録を消せば、そこから生まれた状態も消える。
ここにある数値は、すべて設計者が手で決めたもので、データから学習したものではない。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

OBS = ("contact", "novelty", "distress", "joy", "leaving", "resolved", "discovery", "misunderstood")   # 発言から読み取る特徴
EMO = ("安らぎ", "関心", "心配", "寂しさ", "驚き", "沈み")
VALUES = ("誠実さ", "好奇心", "思いやり", "遊び心", "自分の考え")
FOCI = ("相手の様子", "今の話題", "気がかり・予定", "自分の関心")
O, E, V, F = ({n: i for i, n in enumerate(x)} for x in (OBS, EMO, VALUES, FOCI))


def table(rows, cols, entries):
    """{(行の名前, 列の名前): 値} から行列を作る"""
    m = np.zeros((len(rows), len(cols)))
    for (r, c), v in entries.items(): m[rows.index(r), cols.index(c)] = v
    return m


def vector(names, entries):
    return np.array([entries.get(n, 0.) for n in names])


@dataclass
class Params:
    """個体の数値。既定値は v0.2.1 と同じ。"""
    emotion: bool = True          # 持続する感情を持つか (v0.2.1 の条件C)
    causal: bool = True           # 因果のつながり・見立て・学習する価値観を持つか (条件B・C)
    half_life: np.ndarray = field(default_factory=lambda: vector(EMO, {"安らぎ": 12, "関心": 6, "心配": 36, "寂しさ": 24, "驚き": 1, "沈み": 24}))   # 感情の半減期 (時間)
    cap: float = .8               # 感情の上限
    bond_base: float = .3         # 共鳴の強さ = bond_base + bond_gain * (1 - exp(-分かち合った経験 / bond_scale))
    bond_gain: float = .6
    bond_scale: float = 8.
    drive: np.ndarray = field(default_factory=lambda: table(EMO, OBS, {("関心", "novelty"): .5, ("関心", "discovery"): .3, ("安らぎ", "resolved"): .3, ("沈み", "misunderstood"): .4}))   # 特徴 → 感情
    drive_bond: np.ndarray = field(default_factory=lambda: table(EMO, OBS, {("心配", "distress"): 1., ("安らぎ", "joy"): .5}))        # 共鳴の強さを掛けて効くもの
    drive_grown: np.ndarray = field(default_factory=lambda: table(EMO, OBS, {("寂しさ", "leaving"): .5}))                            # 育った共鳴の分 (0〜1) を掛けて効くもの
    absence: np.ndarray = field(default_factory=lambda: vector(EMO, {"寂しさ": .2}))                                                 # 会わなかった時間 → 感情
    absence_hours: float = 168.
    surprise: np.ndarray = field(default_factory=lambda: vector(EMO, {"驚き": 1.}))                                                  # 相手のつらさが予想と違った分 → 感情
    surprise_margin: float = .2
    expect_rate: float = .3
    soothe: np.ndarray = field(default_factory=lambda: vector(EMO, {"心配": .5}))                                                    # 相手の喜びで和らぐ感情
    strength_base: float = .4     # 記憶の強さの下限
    strength_plain: float = .6    # 感情も重要度も使わない個体の、記憶の強さ
    strength_obs: np.ndarray = field(default_factory=lambda: vector(OBS, {"contact": .3, "novelty": .3, "distress": .5, "joy": .3}))  # 感情を持たない個体の、特徴 → 記憶の強さ
    outcome: np.ndarray = field(default_factory=lambda: vector(OBS, {"resolved": 1., "discovery": .5, "misunderstood": -1.}))        # 前の応答がよい結果につながったか
    value_rate: float = .08
    value_pivot: float = .3
    focus_bias: np.ndarray = field(default_factory=lambda: vector(FOCI, {"相手の様子": .2, "今の話題": .5, "気がかり・予定": .2, "自分の関心": .2}))
    focus_emo: np.ndarray = field(default_factory=lambda: table(FOCI, EMO, {("相手の様子", "心配"): 1., ("相手の様子", "驚き"): .3, ("今の話題", "関心"): .5, ("気がかり・予定", "心配"): .6, ("気がかり・予定", "沈み"): .2, ("自分の関心", "関心"): .4}))
    focus_obs: np.ndarray = field(default_factory=lambda: table(FOCI, OBS, {("相手の様子", "distress"): 1., ("相手の様子", "joy"): .3, ("今の話題", "novelty"): .5, ("気がかり・予定", "distress"): .6, ("気がかり・予定", "misunderstood"): .2}))
    focus_val: np.ndarray = field(default_factory=lambda: table(FOCI, VALUES, {("自分の関心", "好奇心"): .4}))

    def save(self, path):
        np.savez(path, **{f.name: np.asarray(getattr(self, f.name)) for f in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            unknown = set(z.files) - {f.name for f in fields(cls)}
            if unknown: raise ValueError(f"{path}: 知らない項目があります: {sorted(unknown)}")
            p = cls(**{k: (z[k].item() if z[k].ndim == 0 else z[k].astype(float)) for k in z.files})
        for f in fields(cls):                                            # 形の違う配列は、ここで止める
            a, b = np.shape(getattr(p, f.name)), np.shape(getattr(cls(), f.name))
            if a != b: raise ValueError(f"{path}: {f.name} の形が {a} です ({b} のはず)")
        return p

    @classmethod
    def preset(cls, cond):
        """v0.2.1 の条件 A・B・C"""
        return cls(emotion=cond == "C", causal=cond != "A")


@dataclass
class Trace:
    """記録を最後までたどった結果。行は出来事の順"""
    emo: np.ndarray        # (出来事の数, 感情の数) その出来事の直後の感情
    val: np.ndarray        # (出来事の数, 価値観の数)
    strength: np.ndarray   # (出来事の数,) 記憶の強さ
    bond: np.ndarray       # (出来事の数,) その出来事の時点の共鳴の強さ
    now_emo: np.ndarray    # 今の感情 (最後の出来事からの時間で減衰させたもの)
    now_val: np.ndarray
    now_bond: float


class Dynamics:
    def __init__(self, params: Params):
        self.p = params

    def bond(self, close):
        p = self.p; return p.bond_base + p.bond_gain * (1 - np.exp(-close / p.bond_scale))

    def run(self, obs, times, picks=None, now=None) -> Trace:
        """obs: (出来事の数, 特徴の数)。times: 各出来事の時刻。picks: 各出来事で選んだ応答の、価値観ごとの度合い (選べなかった所は None)"""
        p = self.p; obs = np.asarray(obs, float).reshape(-1, len(OBS)); n = len(obs); picks = picks or [None] * n
        e, val = np.zeros(len(EMO)), np.full(len(VALUES), .5); close = expect = 0.; last = prev = None
        out = Trace(np.zeros((n, len(EMO))), np.zeros((n, len(VALUES))), np.zeros(n), np.zeros(n), e, val, 0.)
        for i, (x, t) in enumerate(zip(obs, times)):
            gap = (t - last).total_seconds() / 3600 if last else 0.; last = t; bond = self.bond(close); grown = (bond - p.bond_base) / p.bond_gain
            if p.emotion:
                e = e * 2 ** (-gap / p.half_life); before = e
                e = self.raise_(e, p.absence * (bond - p.bond_base) * min(1., gap / p.absence_hours))
                e = self.raise_(e, (p.drive + bond * p.drive_bond + grown * p.drive_grown) @ x + p.surprise * max(0., abs(x[O["distress"]] - expect) - p.surprise_margin))
                e = e * (1 - p.soothe * x[O["joy"]])
                out.strength[i] = np.clip(p.strength_base + np.abs(e - before).sum(), p.strength_base, 1.)
            else:
                out.strength[i] = np.clip(p.strength_base + p.strength_obs @ x, p.strength_base, 1.) if p.causal else p.strength_plain
            expect += p.expect_rate * (x[O["distress"]] - expect); close += x[O["contact"]]
            if p.causal:
                r = p.outcome @ x
                if prev is not None and r: val = np.clip(val + p.value_rate * r * (prev - p.value_pivot), .1, .9)
            prev = None if picks[i] is None else np.asarray(picks[i], float)
            out.emo[i], out.val[i], out.bond[i] = e, val, bond
        if now is not None and last is not None and p.emotion: e = e * 2 ** (-(now - last).total_seconds() / 3600 / p.half_life)
        out.now_emo, out.now_val, out.now_bond = e, val, float(self.bond(close))
        return out

    def raise_(self, e, x):
        """感情を x の分だけ上限に向けて引き上げる"""
        return np.minimum(self.p.cap, e + x * (1 - e))

    def attention(self, emo, val, x):
        """何に意識を向けるか。合計は1"""
        p = self.p
        if not p.causal: return vector(FOCI, {"今の話題": 1.})          # 一般的な長期記憶: 似た話題だけを引く
        w = p.focus_bias + (p.focus_emo @ emo if p.emotion else p.focus_obs @ np.asarray(x, float) + p.focus_val @ val)
        return w / w.sum()
