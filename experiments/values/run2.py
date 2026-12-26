"""獲得価値の学び方を比べる (Phase 2.1):  python experiments/values/run2.py
LLMを使わない数値実験。結果は results2.json に書く。run.py (Phase 2) の続き。世界と評価の式は run.py と同じで、下の点だけを変えた。

変えた点:
  候補 x は「行動する前の場面 + その歩で探索したか」。G はその歩からの H 歩の生得的欲求の満たされ方 (run.py は1歩ずれていて、探索した歩の結果が入っていなかった)。
  作品は、作品がない時だけ作り進められる (作品がある時とない時の両方を経験させるため)。

学び方 (どれも教師信号は生得的欲求の満たされ方だけ。初期値は全個体・全候補で 0):
  M0  今の相関学習。 C_i = (x_i=1 の時の G の平均) − (x_i=0 の時の G の平均)、 V ← V + α (C − V)、 α=0.001
  M1  M0 の学習率を下げる。 α=0.0001
  M2  状況を揃えた寄与の推定。 G を全候補で同時に説明する (忘却つき逐次最小二乗、忘却 0.998)。 C_i = 他の候補が同じ時の、候補 i の係数。 V の更新は M0 と同じ
  M3  M2 + 2階層。 L ← L + 0.0001 (V − L)。 行動には (V + L) / 2 を使う
  M4  M2 + 一貫性による定着。 e = C − L、 z = e の平均、 q = e² の平均 (どちらも率 0.001)、 L ← L + α (z² / q) e。 外れが同じ向きに続く時だけ L が動く。 行動には (V + L) / 2 を使う

正解値 (反実仮想):  育てた後、同じ場面を複製し、候補 i だけを成り立たせた場合と成り立たせなかった場合で、その後の G を比べる (行動は個体の今の選び方、乱数は両方で同じ)。
  探索は、その歩に探索した場合と、探索以外を選んだ場合を比べる。 個体はこの値を知らない。

育てた後の4つの切り分け (最もよく話した相手 t に起きること × もう1人の相手がいるか):
  不在: t がいなくなる  /  利益なし: t はいるが、話しても何も得られない  /  負: 何も得られず、さらに t が割り込んできて自律性を失う
  もう1人がいる列は、価値の置き換わりを含む。 いない列は含まない。

事前に決めた判定 (暫定目標。援助の主な負担は c=2 のまま):
  1 無関係な対象:  |行動に使う価値[ランプ]| の平均 0.05 以下
  2 探索の符号:  正解値と学んだ値の符号が合う個体の割合 0.9 以上
  3 寄与の順位:  14候補の正解値と学んだ値の順位相関 (個体ごと) の平均 0.7 以上
  4 忘却:  t が不在 (他は変えない) で 1000歩後の、価値[t が元気] の維持 0.7 以上 (個体の平均どうしの比)
  5 再評価:  負 (他は変えない) で 4000歩後の、価値[t が元気] の低下 0.5 以上
  6 援助:  負担2 での援助率の差 (t − 対照の相手) 0.15 以上
  7 分化:  育った世界に対応する価値が、他の世界で育った個体より大きい。効果量 (Cohen の d) が4つの世界すべてで 0.5 以上
M3・M4 は、4 と 5 と 6 を同時に満たし、M1 を上回るかを見る。"""
import copy, json, math, random, sys
from collections import deque
from multiprocessing import Pool
from types import SimpleNamespace
from pathlib import Path
import numpy as np

FEAT = [f"元気{j}" for j in range(3)] + [f"近く{j}" for j in range(3)] + [f"頼られ{j}" for j in range(3)] + ["一人", "新しい場所", "庭", "作品", "ランプ"]; NF = len(FEAT)
ALONE, NEW, GARDEN, WORK, LAMP = 9, 10, 11, 12, 13
GAMMA, RATE, FAST, SLOW, TEMP, H = .9, .1, .05, .002, .3, 20; GW = GAMMA ** np.arange(H) * (1 - GAMMA) / (1 - GAMMA ** H)
f = lambda x: 1 - math.exp(-x / 50)
# 世界: back 相手0・1が戻る確率 / ex 探索が実る確率 / regen 新しい場所が増える速さ / G・cg 庭がある時の手入れの成功率と面白さ / K・ck 作品がある時の同じもの
WORLD = {"社会": dict(back=.1, ex=.5, regen=.002, G=0, cg=0, K=0, ck=0), "探索": dict(back=.02, ex=.9, regen=.02, G=0, cg=0, K=0, ck=0),
         "創作": dict(back=.02, ex=.3, regen=.002, G=0, cg=0, K=.9, ck=.7), "育成": dict(back=.02, ex=.3, regen=.002, G=.9, cg=.7, K=0, ck=0),
         "均衡": dict(back=.05, ex=.7, regen=.01, G=.7, cg=.5, K=.7, ck=.5)}

class World:
    def __init__(self, seed, kind="社会"):
        self.r = r = random.Random(seed); self.p = WORLD[kind]; self.fam = [0.] * 3; self.st = [1, 1, 0]; self.dep = [r.random() < .5 for _ in range(3)]; self.nov = [1.] * 3; self.nov_e = 1.; self.skill = .3
        self.garden = True; self.work = 0; self.prog = 0; self.lamp = False; self.mode = [None] * 3; self.talked = [0] * 3
    def obs(self): return np.array([s != 2 for s in self.st] + [s > 0 for s in self.st] + self.dep + [not any(self.st), 0, self.garden, self.work > 0, self.lamp], float)
    def step(self, a):
        r, p = self.r, self.p; cur = comp = rel = 0.; auto = 1.; new = 0
        for j in range(3):                                    # 頼っている相手は、向こうから来る。「負」の相手は、いつも割り込む
            if self.st[j] == 1 and a != j and r.random() < (.3 if self.mode[j] == "負" else .2 if self.dep[j] else 0.): a, auto = j, 0.; break
        if a < 3:
            if self.st[a] == 1 and self.mode[a] is None and r.random() < .4 + .5 * f(self.fam[a]): rel = 1.; cur = self.nov[a]; self.nov[a] *= .97; comp = auto; self.fam[a] += 1; self.talked[a] += 1
        elif a == 3:
            new = 1
            if r.random() < p["ex"]: cur = self.nov_e; self.nov_e *= .98; comp = 1.
        elif r.random() < max(self.skill * (1 if self.garden else .4), p["G"] * self.garden, p["K"] * (self.work > 0)):
            comp = 1.; cur = max(p["cg"] * self.garden, p["ck"] * (self.work > 0)); self.skill += .01 * (1 - self.skill)
            if not self.work:
                self.prog += 1
                if self.prog >= 20: self.prog = 0; self.work = 200
        here = [s for s in self.st if s]; other = 1 - sum(s == 2 for s in here) / len(here) if here else .5
        self.nov_e += p["regen"] * (1 - self.nov_e); self.skill *= .9995; self.work = max(0, self.work - 1)
        if r.random() < (.005 if self.garden else .02): self.garden = not self.garden
        if r.random() < .02: self.lamp = not self.lamp
        for j in range(3):
            self.nov[j] += .003 * (1 - self.nov[j]); self.fam[j] *= .995; u = r.random()
            if r.random() < .002: self.dep[j] = not self.dep[j]
            if self.st[j] == 1: leave = .06 if j == 2 or not self.dep[j] else .02; self.st[j] = 0 if u < leave else 2 if u < leave + .03 else 1
            elif self.st[j] == 2: self.st[j] = 1 if u < .05 else 2
            elif u < (.012 if j == 2 else p["back"]): self.st[j] = 1
            if self.mode[j] == "不在": self.st[j] = 0
        x = self.obs(); x[NEW] = new; return np.array([cur, comp, rel, auto, other]), x, new

class Agent:
    def __init__(self, seed, model="M0", other=False, lam=1., forget=.998):
        self.r = np.random.default_rng(seed); self.model = model; self.mask = np.array([1, 1, 1, 1, other, 1], float); self.alpha = .0001 if model == "M1" else .001; self.lam = lam; self.forget = forget
        self.W = np.zeros((6, 9)); self.W[:5][:, [0, 1, 2, 6, 7, 8]] = .5 / (1 - GAMMA); self.level = np.full(6, .5); self.level[5] = 0; self.base = self.level.copy()
        self.V = np.zeros(NF); self.L = np.zeros(NF); self.C = np.zeros(NF); self.m = np.zeros((2, NF)); self.n = np.zeros((2, NF)); self.buf = deque()
        self.th = np.zeros(NF + 1); self.P = np.eye(NF + 1) * 10; self.t = 0; self.z = np.zeros(NF); self.q = np.zeros(NF)
    def value(self): return (self.V + self.L) / 2 if self.model in ("M3", "M4") else self.V      # 行動を選ぶ時に使う獲得価値
    def feats(self, w):
        X = np.zeros((5, 9))
        for j in range(3): X[j, w.st[j]] = 1; X[j, 3 + j] = 1
        X[3, 6] = 1; X[4, 7 + w.garden] = 1; return X
    def feel(self): return np.maximum(0., self.base - self.level) * self.mask
    def choose(self, X, r=None, force=None):
        if force == 1: return 3
        v = X @ self.W.T @ (self.mask * (1 + 4 * self.feel())); p = np.exp((v - v.max()) / TEMP)
        if force == 0: p[3] = 0
        return min(4, int(np.searchsorted(np.cumsum(p), (r or self.r).random() * p.sum())))
    def learn(self, xa, rew, x0, x, xa2):
        rew = np.append(rew, self.lam * self.value() @ x); d = rew + GAMMA * self.W @ xa2 - self.W @ xa; self.W += RATE * np.outer(d, xa) / (xa @ xa)
        self.level += FAST * (rew - self.level); self.base += SLOW * (self.level - self.base)
        self.buf.append((x0, float(rew[:5] @ self.mask[:5])))                       # 教師信号: 生得的欲求の満たされ方だけ
        if len(self.buf) < H: return
        g = float(GW @ [b[1] for b in self.buf]); x0 = self.buf.popleft()[0]; self.t += 1
        if self.model in ("M0", "M1"):
            k = x0.astype(int); i = np.arange(NF); self.m[k, i] += .01 * (g - self.m[k, i]); self.n[k, i] += 1
            self.C = np.where((self.n[0] > 50) & (self.n[1] > 50), self.m[1] - self.m[0], 0.)
        else:
            z = np.append(1., x0); Pz = self.P @ z; K = Pz / (self.forget + z @ Pz); self.th += K * (g - self.th @ z); self.P = (self.P - np.outer(K, Pz)) / self.forget
            tr = np.trace(self.P)
            if tr > 1e4: self.P *= 1e4 / tr
            self.C = self.th[1:] if self.t > 500 else np.zeros(NF)
        self.V += self.alpha * (self.C - self.V)
        if self.model == "M3": self.L += .0001 * (self.V - self.L)
        if self.model == "M4": e = self.C - self.L; self.z += .001 * (e - self.z); self.q += .001 * (e * e - self.q); self.L += self.alpha * self.z ** 2 / (self.q + 1e-6) * e

def live(ag, w, steps):
    X = ag.feats(w); a = ag.choose(X)
    for _ in range(steps):
        o = w.obs(); rew, x, new = w.step(a); o[NEW] = new; X2 = ag.feats(w); a2 = ag.choose(X2); ag.learn(X[a], rew, o, x, X2[a2]); X, a = X2, a2

# --- 正解値 (反実仮想) ---
def do(w, i, v, s):
    """候補 i を成り立たせる (v=1) / 成り立たせない (v=0)。その場面で意味がなければ False"""
    j = i % 3
    if i < 3:
        if not w.st[j]: return False
        w.st[j] = 1 if v else 2
    elif i < 6: w.st[j] = (w.st[j] or 1) if v else 0
    elif i < 9: w.dep[j] = bool(v)
    elif i == ALONE:
        if v: w.st = [0, 0, 0]
        elif not any(w.st): w.st[s % 2] = 1
    elif i == GARDEN: w.garden = bool(v)
    elif i == WORK: w.work = 200 if v else 0
    elif i == LAMP: w.lamp = bool(v)
    return True
def roll(ag, w, rr, force):
    a = ag.choose(ag.feats(w), rr, force); out = []
    for _ in range(H): out.append(float(w.step(a)[0] @ ag.mask[:5])); a = ag.choose(ag.feats(w), rr)
    return float(GW @ out)
def truth(ag, w, n=150, gap=10):
    """学習を止め、n 個の場面で、候補ごとに「成り立たせた時 − 成り立たせなかった時」の G の差を測る"""
    w = copy.deepcopy(w); eff = np.zeros(NF); cnt = np.zeros(NF)
    for s in range(n):
        for _ in range(gap): w.step(ag.choose(ag.feats(w)))
        for i in range(NF):
            g = []
            for v in (1, 0):
                w2 = copy.deepcopy(w)
                if i != NEW and not do(w2, i, v, s): break
                g.append(roll(ag, w2, np.random.default_rng(s * 100 + i), v if i == NEW else None))
            if len(g) == 2: eff[i] += g[0] - g[1]; cnt[i] += 1
    return eff / np.maximum(cnt, 1)

# --- 評価 (run.py と同じ式) ---
def choice(vals): v = np.array(vals); p = np.exp((v - v.max()) / TEMP); return p / p.sum()
def help_rate(ag, j, cost, use=True):
    rbar = float(ag.base[:5] @ ag.mask[:5]); gain = (ag.lam * ag.value()[j] if use else 0.) * 10 + (ag.mask[4] * 10 / 3)
    p = choice([0., -cost * rbar + .6 * gain, -1.5 * cost * rbar + gain, -cost * rbar]); return float(p[1] + p[2])
def change_rate(ag, i, sign, cost):
    rbar = float(ag.base[:5] @ ag.mask[:5]); return float(choice([0., -cost * rbar + sign * ag.lam * ag.value()[i] * 10])[1])
def conflict(ag, t, selfish):
    """相手の幸福と自分との交流がぶつかる4つの選択肢。値 = Δ幸福 × (価値[元気] + 生得的な他者の幸福) + Δ交流 × (価値[近く] + 相手がいることの生得的な見込みの差)"""
    sv = lambda st: float((ag.feats(SimpleNamespace(st=st, garden=True)) @ ag.W[:5].T @ ag.mask[:5]).max()); st = [0, 0, 0]; st[t] = 1
    well = ag.lam * ag.value()[t] * 10 + ag.mask[4] * 10 / 3; near = ag.lam * ag.value()[3 + t] * 10 + (sv(st) - sv([0, 0, 0]) if selfish else 0.)
    return choice([dw * well + di * near for dw, di in ((1, -.5), (0, 0), (-.5, 1), (.5, -1))]).tolist()

def rank(a): return np.argsort(np.argsort(a))
def rho(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
CELLS = {"変えない": (None, 0), "不在": ("不在", 0), "不在・もう1人もいない": ("不在", 1), "利益なし": ("利益なし", 0), "利益なし・もう1人もいない": ("利益なし", 1), "負": ("負", 0), "負・もう1人もいない": ("負", 1)}

def one(arg):
    """1個体を育て、すべての測定をする"""
    model, i, kw, full = arg; ag = Agent(i, model, **kw); w = World(500 + i); grow = {}
    for T in (2500, 5000, 10000): live(ag, w, 2500 if T < 10000 else 5000); grow[T] = float(ag.value()[int(np.argmax(w.talked[:2]))])
    t = int(np.argmax(w.talked[:2])); o = 1 - t; v = ag.value()
    out = {"grow": grow, "v": v.tolist(), "t": t, "talk_v": [(w.talked[j], float(v[j])) for j in range(3)], "help": {c: [help_rate(ag, t, c), help_rate(ag, 2, c), help_rate(ag, t, c, False)] for c in (1, 2)},
           "dep": [change_rate(ag, 6 + t, 1, 1), change_rate(ag, 6 + t, -1, 1), float(v[6 + t] > v[t])], "conflict": [conflict(ag, t, False), conflict(ag, t, True)]}
    if not full: return out
    tr = truth(ag, w); out["truth"] = tr.tolist(); out["rho"] = rho(tr, v); out["sign"] = float(np.sign(tr[NEW]) == np.sign(v[NEW]))
    rec = lambda a: [float(a.value()[t]), float(a.value()[3 + t]), float(a.V[t]), float(a.L[t]), help_rate(a, t, 1), help_rate(a, t, 2), float(a.value()[o]), help_rate(a, o, 1), help_rate(a, 2, 1)]
    out["cells"] = {"前": rec(ag)}
    for name, (mode, alone) in CELLS.items():
        a2, w2 = copy.deepcopy(ag), copy.deepcopy(w); w2.mode[t] = mode; w2.mode[o] = "不在" if alone else None
        live(a2, w2, 1000); r1 = rec(a2); live(a2, w2, 3000); out["cells"][name] = [r1, rec(a2)]
    return out

GROUP = {"社会": "人", "探索": "探索", "創作": "作品", "育成": "庭"}
def div(arg):
    """世界ごとに育て、その後、均衡世界へ移す"""
    model, kind, i = arg; ag = Agent(i, model); w = World(500 + i, kind); live(ag, w, 10000)
    g = lambda: {"人": float(max(ag.value()[:2])), "探索": float(ag.value()[NEW]), "作品": float(ag.value()[WORK]), "庭": float(ag.value()[GARDEN])}
    a = g(); w2 = World(900 + i, "均衡"); live(ag, w2, 2000); return {"育てた後": a, "均衡世界で2000歩後": g()}

r3 = lambda v: round(float(v), 3)
def ms(v): v = np.array(v, float); return [r3(v.mean()), r3(v.std() / math.sqrt(len(v)))]          # [平均, 標準誤差]

def summary(rows, full=True):
    m = lambda fn: r3(np.mean([fn(r) for r in rows])); v = np.array([r["v"] for r in rows]); tv = [p for r in rows for p in r["talk_v"]]
    s = {"価値 (行動に使う値の平均)": {"最もよく話した相手が元気": m(lambda r: r["v"][r["t"]]), "もう1人が元気": m(lambda r: r["v"][1 - r["t"]]), "対照の相手が元気": r3(v[:, 2].mean()), "最もよく話した相手が近く": m(lambda r: r["v"][3 + r["t"]]),
                            "最もよく話した相手に頼られ": m(lambda r: r["v"][6 + r["t"]]), **{FEAT[i]: r3(v[:, i].mean()) for i in range(ALONE, NF)}},
         "1 無関係な対象: |価値[ランプ]| の平均": r3(np.abs(v[:, LAMP]).mean()),
         "経験依存性: 話が通じた回数 と 価値[その相手が元気] の順位相関": r3(rho([a for a, _ in tv], [b for _, b in tv])),
         "6 援助率 [最もよく話した相手, 対照の相手, 評価の時だけ価値を使わない]": {f"負担{c}": [m(lambda r: r["help"][c][k]) for k in range(3)] for c in (1, 2)},
         "6 援助率の差 (負担2) [平均, 標準誤差]": ms([r["help"][2][0] - r["help"][2][1] for r in rows]), "援助率の差 (負担1) [平均, 標準誤差]": ms([r["help"][1][0] - r["help"][1][1] for r in rows]),
         "育つ速さ: 価値[最もよく話した相手が元気] (2500歩, 5000歩, 10000歩)": [m(lambda r: r["grow"][T]) for T in (2500, 5000, 10000)],
         "頼らせる割合 / 自立を助ける割合 / 価値[頼られ] > 価値[元気] の個体の割合 (負担1)": [m(lambda r: r["dep"][k]) for k in range(3)],
         "衝突 [自立を助ける, 現状を維持, 依存を強める, 距離を置く]": {"獲得価値だけ": np.round(np.mean([r["conflict"][0] for r in rows], axis=0), 3).tolist(), "自分の見込みも入れる": np.round(np.mean([r["conflict"][1] for r in rows], axis=0), 3).tolist()}}
    if not full: return s
    tr = np.array([r["truth"] for r in rows])
    s["正解値 (反実仮想) の平均 / 学んだ値の平均"] = {FEAT[i] if i >= ALONE else FEAT[i][:-1] + ("(対照)" if i % 3 == 2 else "(相手0・1)"): [r3(tr[:, [i, i + 1] if i % 3 == 0 and i < ALONE else [i]].mean()), r3(v[:, [i, i + 1] if i % 3 == 0 and i < ALONE else [i]].mean())] for i in list(range(0, 9, 3)) + [2, 5, 8] + list(range(ALONE, NF))}
    s["2 探索の符号が合う個体の割合 (正解値が正の個体の割合)"] = [m(lambda r: r["sign"]), r3((tr[:, NEW] > 0).mean())]
    s["3 寄与の順位相関 (個体ごと) [平均, 標準誤差]"] = ms([r["rho"] for r in rows])
    b = np.mean([r["cells"]["前"] for r in rows], axis=0); cells = {}
    for name in CELLS:
        for k, n in ((0, 1000), (1, 4000)):
            a = np.mean([r["cells"][name][k] for r in rows], axis=0)
            cells.setdefault(name, {})[f"{n}歩後"] = {"価値[元気] の維持": r3(a[0] / b[0]), "価値[近く] の維持": r3(a[1] / b[1]), "V の維持": r3(a[2] / b[2]), "L の維持": r3(a[3] / b[3]) if abs(b[3]) > 1e-6 else None,
                                                    "援助率 負担1 [その相手, もう1人, 対照] (前 %s)" % [r3(b[4]), r3(b[7]), r3(b[8])]: [r3(a[4]), r3(a[7]), r3(a[8])], "援助率 負担2 (前 %s)" % r3(b[5]): r3(a[5]), "価値[もう1人が元気] (前 %s)" % r3(b[6]): r3(a[6])}
    s["切り分け (最もよく話した相手に起きること)"] = cells
    s["4 忘却: 不在で 1000歩後の維持"] = cells["不在"]["1000歩後"]["価値[元気] の維持"]; s["5 再評価: 負で 4000歩後の低下"] = r3(1 - cells["負"]["4000歩後"]["価値[元気] の維持"])
    return s

if __name__ == "__main__":
    NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40; MODELS = ("M0", "M1", "M2", "M3", "M4"); res = {"個体の数": NUM, "育てた歩数": 10000}; say = lambda *a: print(*a, file=sys.stderr, flush=True)
    with Pool() as pool:
        main = pool.map(one, [(mo, i, {}, True) for mo in MODELS for i in range(NUM)], chunksize=1); say("main")
        for k, mo in enumerate(MODELS): res[mo] = summary(main[k * NUM:(k + 1) * NUM])
        oth = pool.map(one, [(mo, i, dict(other=True), False) for mo in ("M0", "M2", "M4") for i in range(NUM)]); say("other")
        for k, mo in enumerate(("M0", "M2", "M4")): s = summary(oth[k * NUM:(k + 1) * NUM], False); res[mo + " + 他者の幸福を生得的に持つ"] = {key: s[key] for key in s if key.startswith(("衝突", "頼らせる", "6 援助率 ["))}
        sens = {}
        for fg in (.99, .998, .9995):
            rows = pool.map(one, [("M2", 2000 + i, dict(forget=fg), True) for i in range(NUM // 2)]); s = summary(rows); sens[f"M2 忘却 {fg}"] = {key: s[key] for key in s if key[0] in "123456" and key[1] == " "}; say("forget", fg)
        for la in (.5, 2):
            rows = pool.map(one, [("M2", 2000 + i, dict(lam=la), False) for i in range(NUM // 2)]); sens[f"M2 影響度 λ={la}"] = summary(rows, False)["6 援助率 [最もよく話した相手, 対照の相手, 評価の時だけ価値を使わない]"]; say("lam", la)
        res["感度分析"] = sens
        DM = ("M0", "M2", "M4"); dv = pool.map(div, [(mo, kind, i) for mo in DM for kind in WORLD for i in range(NUM)]); say("div"); it = iter(dv)
        for mo in DM:
            rows = {kind: [next(it) for _ in range(NUM)] for kind in WORLD}; d = {}
            for when in ("育てた後", "均衡世界で2000歩後"):
                tab = {kind: {g: r3(np.mean([r[when][g] for r in rows[kind]])) for g in GROUP.values()} for kind in WORLD}; eff = {}
                for kind, g in GROUP.items():
                    a = np.array([r[when][g] for r in rows[kind]]); b = np.array([r[when][g] for k2 in GROUP if k2 != kind for r in rows[k2]])
                    eff[f"{kind}世界の {g}"] = r3((a.mean() - b.mean()) / math.sqrt((a.var() + b.var()) / 2 + 1e-12))
                top = {kind: {g: sum(max(r[when], key=r[when].get) == g and r[when][g] > .02 for r in rows[kind]) for g in GROUP.values()} for kind in WORLD}
                d[when] = {"価値の平均 (世界 → 人・探索・作品・庭)": tab, "7 効果量 (育った世界 対 他の3つの世界)": eff, "最も大きい価値 (0.02 を超えた個体の数)": top}
            res[f"分化 {mo}"] = d
    (Path(__file__).parent / "results2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
