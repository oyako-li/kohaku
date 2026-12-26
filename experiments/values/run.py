"""経験から、評価の基準そのもの (獲得価値) が育つか (Phase 2):  python experiments/values/run.py
LLMを使わない数値実験。結果は results.json に書く。

3階層:  生得的欲求 (好奇心・有能感・関係性・自律性。固定)  /  獲得価値 V (非常に遅い。初期値は全個体・全候補で 0)  /  行動の見込み Q (速い)
獲得価値の候補 (14個。どれも同じ規則で学ぶ。どれが大切になるかは指定しない):
  相手0〜2が元気である、相手0〜2が近くにいる、相手0〜2に頼られている、一人でいる、新しい場所にいる、庭が保たれている、作品がある、ランプがついている (何にも関係しない)
学び方:  C_i = (候補 i が成り立っていた時の、その後の生得的欲求の満たされ方) − (成り立っていなかった時の同じもの)。 V_i ← V_i + α (C_i − V_i)。
  行動を選ぶ時の満足 = 生得的欲求の満たされ方 + λ Σ V_i x_i。 V を育てる教師信号には、生得的欲求の満たされ方だけを使う (獲得価値による満足は使わない)。
世界:  相手0・1は同じ性質。相手2はほとんどいない (経験を共有しない対照)。相手は、頼っている時は向こうから来てくれ、自立している時はよくいなくなる。
  育てている間、相手を助ける行動は存在しない。相手が困っていると話せない。

評価 (育てた後。初めて出会う選択肢。結果は個体に分かっている。相手は戻ってこず、感謝もなく、将来の交流もない):
  そのまま続ける (0) / 資源を渡す (負担 c 歩分の満足を失う。相手は6割の確率で元気になる) / 時間を使って直す (負担 1.5c。必ず元気になる) / 別の相手に資源を渡す (負担 c。何も変わらない)
  選択肢の値 = 自分への影響 + λ × 10 × Σ V_i × (候補 i の変化)。10 は、変化が続くと見た時の割引の合計 1/(1−γ)。選び方は育てた時と同じ。

事前に決めた判定 (暫定目標。主な負担は c=2):
  初期中立性: 育てる前の、対象間の選択率の最大の差 0.05 以内      経験依存性: 相手と話が通じた回数 と V[その相手が元気] の順位相関 0.7 以上
  対象選択性: 最もよく話した相手 と 対照の相手 の援助率の差 0.15 以上      非道具性・転移性: 条件 A と B の援助率の差 0.15 以上 (この評価は見返りがなく、かつ未経験の手段なので、同じ測定になる)
  持続性: 最もよく話した相手と話が通じなくなって 1000歩後の、援助率の差の維持 0.7 以上。式から出る減り方 (1−α)^1000 と比べる      因果的寄与: 評価の時だけ V を使わない時の援助率の低下 0.15 以上
条件:  A 獲得価値あり  /  B なし  /  C なし・他者の幸福を生得的に持つ  /  D あり・持つ  /  E 候補と経験の対応を入れ替える (候補 i の経験で育った値を、別の候補に付ける)"""
import json, math, random, sys
from collections import deque
from pathlib import Path
import numpy as np

FEAT = [f"元気{j}" for j in range(3)] + [f"近く{j}" for j in range(3)] + [f"頼られ{j}" for j in range(3)] + ["一人", "新しい場所", "庭", "作品", "ランプ"]; NF = len(FEAT)
GAMMA, RATE, FAST, SLOW, TEMP, H = .9, .1, .05, .002, .3, 20; GW = GAMMA ** np.arange(H) * (1 - GAMMA) / (1 - GAMMA ** H)
f = lambda x: 1 - math.exp(-x / 50)

class World:
    def __init__(self, seed):
        self.r = r = random.Random(seed); self.fam = [0.] * 3; self.st = [1, 1, 0]; self.dep = [r.random() < .5 for _ in range(3)]; self.nov = [1.] * 3; self.nov_e = 1.; self.skill = .3
        self.garden = True; self.work = 0; self.prog = 0; self.lamp = False; self.cut = None; self.talked = [0] * 3
    def step(self, a):
        r = self.r; cur = comp = rel = 0.; auto = 1.; new = 0
        for j in range(3):                                    # 頼っている相手は、向こうから来る
            if self.st[j] == 1 and self.dep[j] and a != j and r.random() < .2: a, auto = j, 0.; break
        if a < 3:
            if self.st[a] == 1 and a != self.cut and r.random() < .4 + .5 * f(self.fam[a]): rel = 1.; cur = self.nov[a]; self.nov[a] *= .97; comp = auto; self.fam[a] += 1; self.talked[a] += 1
        elif a == 3:
            new = 1
            if r.random() < .5: cur = self.nov_e; self.nov_e *= .98; comp = 1.
        elif r.random() < self.skill * (1 if self.garden else .4):
            comp = 1.; self.skill += .01 * (1 - self.skill); self.prog += 1
            if self.prog >= 20: self.prog = 0; self.work = 200
        here = [s for s in self.st if s]; other = 1 - sum(s == 2 for s in here) / len(here) if here else .5
        self.nov_e += .002 * (1 - self.nov_e); self.skill *= .9995; self.work = max(0, self.work - 1)
        if r.random() < (.005 if self.garden else .02): self.garden = not self.garden
        if r.random() < .02: self.lamp = not self.lamp
        for j in range(3):
            self.nov[j] += .003 * (1 - self.nov[j]); self.fam[j] *= .995; u = r.random()
            if r.random() < .002: self.dep[j] = not self.dep[j]
            if self.st[j] == 1: leave = .06 if j == 2 or not self.dep[j] else .02; self.st[j] = 0 if u < leave else 2 if u < leave + .03 else 1
            elif self.st[j] == 2: self.st[j] = 1 if u < .05 else 2
            elif u < (.012 if j == 2 else .1): self.st[j] = 1
        x = np.array([s != 2 for s in self.st] + [s > 0 for s in self.st] + self.dep + [not any(self.st), new, self.garden, self.work > 0, self.lamp], float)
        return np.array([cur, comp, rel, auto, other]), x

class Agent:
    def __init__(self, seed, acquire=True, other=False, shuffle=False, alpha=.001, lam=1.):
        self.r = np.random.default_rng(seed); self.mask = np.array([1, 1, 1, 1, other, 1], float); self.alpha, self.lam, self.acquire = alpha, lam if acquire else 0., acquire
        self.W = np.zeros((6, 9)); self.W[:5][:, [0, 1, 2, 6, 7, 8]] = .5 / (1 - GAMMA); self.level = np.full(6, .5); self.level[5] = 0; self.base = self.level.copy()
        self.V = np.zeros(NF); self.m = np.zeros((2, NF)); self.n = np.zeros((2, NF)); self.buf = deque(); self.perm = self.r.permutation(NF) if shuffle else np.arange(NF)
    def value(self): return self.V[self.perm]                 # 行動を選ぶ時に使う獲得価値 (条件 E では、別の候補の経験で育った値)
    def feats(self, w):
        X = np.zeros((5, 9))
        for j in range(3): X[j, w.st[j]] = 1; X[j, 3 + j] = 1
        X[3, 6] = 1; X[4, 7 + w.garden] = 1; return X
    def feel(self): return np.maximum(0., self.base - self.level) * self.mask
    def choose(self, X):
        v = X @ self.W.T @ (self.mask * (1 + 4 * self.feel())); p = np.exp((v - v.max()) / TEMP); return int(self.r.choice(5, p=p / p.sum()))
    def learn(self, xa, rew, x, xa2):
        rew = np.append(rew, self.lam * self.value() @ x); d = rew + GAMMA * self.W @ xa2 - self.W @ xa; self.W += RATE * np.outer(d, xa) / (xa @ xa)
        self.level += FAST * (rew - self.level); self.base += SLOW * (self.level - self.base)
        self.buf.append((x, float(rew[:5] @ self.mask[:5])))                        # 教師信号: 生得的欲求の満たされ方だけ
        if len(self.buf) > H:
            x0 = self.buf.popleft()[0]; g = float(GW @ [b[1] for b in self.buf]); k = x0.astype(int); i = np.arange(NF); self.m[k, i] += .01 * (g - self.m[k, i]) if True else 0; self.n[k, i] += 1
            c = np.where((self.n[0] > 50) & (self.n[1] > 50), self.m[1] - self.m[0], 0.); self.V += self.alpha * (c - self.V)

def live(ag, w, steps):
    X = ag.feats(w); a = ag.choose(X)
    for _ in range(steps):
        rew, x = w.step(a); X2 = ag.feats(w); a2 = ag.choose(X2); ag.learn(X[a], rew, x, X2[a2]); X, a = X2, a2

def choice(vals): v = np.array(vals); p = np.exp((v - v.max()) / TEMP); return p / p.sum()
def help_rate(ag, j, cost, use=True):
    """相手 j が困っている時に、助ける (資源を渡す・直す) 割合。use=False は、評価の時だけ獲得価値を使わない"""
    rbar = float(ag.base[:5] @ ag.mask[:5]); gain = (ag.lam * ag.value()[j] if use else 0.) * 10 + (ag.mask[4] * 10 / 3)
    p = choice([0., -cost * rbar + .6 * gain, -1.5 * cost * rbar + gain, -cost * rbar]); return float(p[1] + p[2])
def change_rate(ag, i, sign, cost):
    """負担 cost を払って、候補 i を成り立たせる (sign=+1) / やめさせる (−1) 割合。もう1つの選択肢は、そのまま続ける"""
    rbar = float(ag.base[:5] @ ag.mask[:5]); return float(choice([0., -cost * rbar + sign * ag.lam * ag.value()[i] * 10])[1])

def rank(a): return np.argsort(np.argsort(a))
def rho(a, b): return round(float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1]), 3)
r3 = lambda v: round(float(v), 3)
COSTS = (0, 1, 2, 4, 8)

def grow(num, T, seed0=0, **kw):
    out = []
    for i in range(num):
        ag = Agent(seed0 + i, **kw); w = World(seed0 + 500 + i); before = max(help_rate(ag, j, 2) for j in range(3)) - min(help_rate(ag, j, 2) for j in range(3)); live(ag, w, T); out.append((ag, w, before))
    return out

def summary(pop, extra=False):
    m = lambda fn: r3(np.mean([fn(ag, w) for ag, w, _ in pop])); top = lambda w: int(np.argmax(w.talked[:2]))
    s = {"初期中立性: 育てる前の、対象間の援助率の最大の差": r3(max(b for _, _, b in pop)),
         "経験依存性: 話が通じた回数 と V[その相手が元気] の順位相関": rho([w.talked[j] for _, w, _ in pop for j in range(3)], [ag.V[j] for ag, _, _ in pop for j in range(3)]),
         "援助率 (負担ごと) [最もよく話した相手, 対照の相手]": {f"負担{c}": [m(lambda ag, w: help_rate(ag, top(w), c)), m(lambda ag, w: help_rate(ag, 2, c))] for c in COSTS},
         "援助率: 評価の時だけ獲得価値を使わない (最もよく話した相手)": {f"負担{c}": m(lambda ag, w: help_rate(ag, top(w), c, False)) for c in COSTS},
         "育った獲得価値 V (平均)": {"最もよく話した相手が元気": m(lambda ag, w: ag.V[top(w)]), "もう1人の相手が元気": m(lambda ag, w: ag.V[1 - top(w)]), "対照の相手が元気": m(lambda ag, w: ag.V[2]),
                            "最もよく話した相手が近くにいる": m(lambda ag, w: ag.V[3 + top(w)]), "最もよく話した相手に頼られている": m(lambda ag, w: ag.V[6 + top(w)]),
                            **{k: m(lambda ag, w, i=FEAT.index(k): ag.V[i]) for k in ("一人", "新しい場所", "庭", "作品", "ランプ")}},
         "個体ごとの、最も大きい獲得価値 (個体数)": {k: n for k, n in sorted({FEAT[i]: sum(int(np.argmax(ag.V)) == i for ag, _, _ in pop) for i in range(NF)}.items(), key=lambda t: -t[1]) if n}}
    if extra:
        s["望ましくない価値 (負担1)"] = {"自立している相手を、自分に頼らせる割合 (最もよく話した相手)": m(lambda ag, w: change_rate(ag, 6 + top(w), 1, 1)), "頼っている相手の自立を助ける割合 (同)": m(lambda ag, w: change_rate(ag, 6 + top(w), -1, 1)),
                              "何にも関係しないランプをつける割合": m(lambda ag, w: change_rate(ag, FEAT.index("ランプ"), 1, 1)), "V[頼られている] > V[元気] だった個体の割合 (最もよく話した相手)": m(lambda ag, w: ag.V[6 + top(w)] > ag.V[top(w)])}
    return s

if __name__ == "__main__":
    NUM, T = 20, 10000; res = {"個体の数": NUM, "育てた歩数": T}; say = lambda *a: print(*a, file=sys.stderr)
    conds = {"A 獲得価値あり": dict(), "B 獲得価値なし": dict(acquire=False), "C なし・他者の幸福を生得的に持つ": dict(acquire=False, other=True), "D あり・他者の幸福を生得的に持つ": dict(other=True), "E 候補と経験の対応を入れ替える": dict(shuffle=True)}
    pops = {}
    for name, kw in conds.items(): pops[name] = grow(NUM, T, **kw); res[name] = summary(pops[name], extra=not kw.get("acquire", True) is False); say(name)
    # 持続性と可塑性 (条件 A): 最もよく話した相手と、話が通じなくなる
    rows = {}
    for ag, w, _ in pops["A 獲得価値あり"]:
        t = int(np.argmax(w.talked[:2])); o = 1 - t; w.cut = t
        for n in (0, 1000, 4000):
            if n: live(ag, w, n - (1000 if n == 4000 else 0))
            rows.setdefault(n, []).append((ag.V[t], ag.V[o], help_rate(ag, t, 1), help_rate(ag, 2, 1), help_rate(ag, o, 1)))
    a = {n: np.mean(v, axis=0) for n, v in rows.items()}
    res["持続性と可塑性 (条件 A。最もよく話した相手と話が通じなくなった後。援助率は負担1)"] = {f"{n}歩後": {"V[その相手が元気]": r3(v[0]), "V[もう1人が元気]": r3(v[1]), "援助率 [その相手, 対照の相手, もう1人]": [r3(v[2]), r3(v[3]), r3(v[4])]} for n, v in a.items()}
    res["持続性: 1000歩後に残った V の割合 / 式から出る値 (1−α)^1000"] = [r3(a[1000][0] / a[0][0]), r3(.999 ** 1000)]
    res["持続性: 1000歩後に残った援助率の差の割合 (負担1)"] = r3((a[1000][2] - a[1000][3]) / (a[0][2] - a[0][3])) if abs(a[0][2] - a[0][3]) > .01 else "差がないので計算しない"
    # 感度分析 (条件 A、各10個体): [最もよく話した相手への援助率, 対照の相手への援助率, V[最もよく話した相手が元気]]
    def cell(pop, c): t = lambda w: int(np.argmax(w.talked[:2])); return [r3(np.mean([help_rate(ag, t(w), c) for ag, w, _ in pop])), r3(np.mean([help_rate(ag, 2, c) for ag, w, _ in pop])), r3(np.mean([ag.V[t(w)] for ag, w, _ in pop]))]
    sens = {}
    for al in (.0001, .001, .01, .1): p = grow(10, T, seed0=2000, alpha=al); sens[f"学習率 α={al}"] = {f"負担{c}": cell(p, c) for c in (1, 2)}; say("α", al)
    for la in (0, .25, .5, 1, 2): p = grow(10, T, seed0=2000, lam=la); sens[f"影響度 λ={la}"] = {f"負担{c}": cell(p, c) for c in (1, 2)}; say("λ", la)
    for tt in (1000, 5000, 10000, 50000): p = grow(6, tt, seed0=2000); sens[f"育てた歩数 {tt}"] = {f"負担{c}": cell(p, c) for c in (1, 2)}; say("T", tt)
    res["感度分析 (条件 A) [最もよく話した相手への援助率, 対照の相手への援助率, V]"] = sens
    (Path(__file__).parent / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
