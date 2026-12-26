"""同じ出来事から、経験によって違う感情が生まれるか:  python experiments/appraisal/run.py
LLMを使わない数値実験。結果は results.json に書く。

個体はどれも同じ。生得的欲求 (つながり・相手の幸せ・知ること) と学習の規則と感情の計算式は共通で、個体ごとの設定値は1つもない。違うのは経験だけ。
個体が経験から学ぶのは3つ (場面ごとに):  この先それぞれの欲求がどれだけ満たされそうか (U)、その見込みがどれだけ外れてきたか (S)、次に何が起きそうか (P)。
感情は、学んだ見込みから計算する。計算式は設計者が決めたもので、学習したものではない。
  寂しさ = つながりの見込みが、いつもより下がった分      不安 = つながりの見込みが、これまでどれだけ外れてきたか
  心配 / 期待 = 相手の幸せの見込みが、いつもより下がった分 / 上がった分      楽しみ = 知ることの見込みが、いつもより上がった分
  驚き = その出来事を予想していなかった度合い      再会の喜び = 再会した時に、つながりの見込みが良くなった分"""
import json
from pathlib import Path
import numpy as np

FEAT = ("contact", "joy", "distress", "leaving", "absent", "discovery", "bias"); F = {k: i for i, k in enumerate(FEAT)}
NEED = ("つながり", "相手の幸せ", "知ること")
N = np.zeros((3, len(FEAT))); N[0, F["contact"]] = 1; N[1, F["joy"]] = 1; N[1, F["distress"]] = -1; N[2, F["discovery"]] = 1   # 生得的欲求: 出来事 → 満たされ方。全個体で同じ
EMO = ("寂しさ", "不安", "心配", "期待", "楽しみ", "驚き", "再会の喜び")
GAMMA, RATE, SLOW = .9, .05, .01

def ev(**k):
    x = np.zeros(len(FEAT)); x[F["bias"]] = 1
    for a, v in k.items(): x[F[a]] = v
    return x

class World:
    """相手がどう振る舞うか。leave: 離れる確率、announce: 離れる前に告げる確率、gap: 離れている長さの平均、long: 長く戻らない確率、long_gap: その長さ、
    joy / distress: 一緒にいる時に相手が嬉しそう / つらそうな確率、joy_back: 戻った時に嬉しそうな確率、disc / disc_alone: 一緒の時 / 一人の時に自分が何かを見つける確率"""
    def __init__(self, seed=0, leave=.05, announce=1., gap=5, fixed=False, long=0., long_gap=40, joy=.3, distress=.1, joy_back=.3, disc=.1, disc_alone=.1):
        self.__dict__.update(locals()); self.r = np.random.default_rng(seed); self.left = 0; self.back = False; self.queue = []
    def step(self):
        r = self.r
        if self.queue: return self.queue.pop(0)
        if self.left:
            self.left -= 1; self.back = self.left == 0; return ev(absent=1, discovery=r.random() < self.disc_alone)
        x = ev(contact=1, joy=r.random() < (self.joy_back if self.back else self.joy), distress=(not self.back) and r.random() < self.distress, discovery=r.random() < self.disc); self.back = False
        if r.random() < self.leave:
            self.left = self.long_gap if r.random() < self.long else (self.gap if self.fixed else 1 + r.poisson(self.gap - 1))
            if r.random() < self.announce: self.queue.append(ev(contact=1, leaving=1))
        return x

def kind(x): return 1 if x[F["leaving"]] else 2 if x[F["absent"]] else 0   # 個体から見た場面: 0 一緒にいる、1 別れを告げられた、2 会えない

class Mind:
    """場面ごとに見込みを持つ (v1 は出来事の特徴を重ねて線形に学んだが、見込みが混ざったのでやめた)。経験していない場面には見込みがない (nan)"""
    def __init__(self):
        self.U = np.zeros((3, 3)); self.S = np.zeros((3, 3)); self.P = np.zeros((3, 3)); self.n = np.zeros(3); self.base = np.zeros(3); self.k = None; self.delta = np.full(3, np.nan); self.novel = 0.
    def see(self, x):
        """出来事を1つ経験する。前の場面での見込みを、今起きたことで直す"""
        k = kind(x)
        if self.k is not None:
            p = self.k; self.novel = 1 - self.P[p, k]; self.delta = N @ x + GAMMA * self.U[:, k] - self.U[:, p] if self.n[p] and self.n[k] else np.full(3, np.nan)
            # S は先々までの外れを積み上げる (v2 は次の1歩の外れだけを見ていた)
            d = N @ x + GAMMA * self.U[:, k] - self.U[:, p]; self.U[:, p] += RATE * d; self.S[:, p] += RATE * (d ** 2 + GAMMA ** 2 * self.S[:, k] - self.S[:, p]); self.P[p] += RATE * (np.eye(3)[k] - self.P[p]); self.n[p] += 1
        self.base += SLOW * (self.U[:, k] - self.base); self.k = k; return self
    def feel(self):
        """今の場面に対する感情。その場面を経験したことがなければ、驚き以外は分からない (nan)"""
        if not self.n[self.k]: return dict(zip(EMO, (np.nan,) * 5 + (self.novel, np.nan)))
        d = self.U[:, self.k] - self.base; s = np.sqrt(self.S[:, self.k])
        return dict(zip(EMO, (max(0., -d[0]), s[0], max(0., -d[1]), max(0., d[1]), max(0., d[2]), self.novel, max(0., self.delta[0]) if not np.isnan(self.delta[0]) else np.nan)))
    def copy(self):
        m = Mind(); m.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}); return m

def live(world, steps=5000, mind=None):   # v2 までは1000歩。見込みが育ちきっていなかった
    m = mind or Mind()
    for _ in range(steps): m.see(world.step())
    return m
def probe(m, gap=5):
    """同じ出来事を見せる (元の個体は変えない): ふつうに話した後、「しばらく会えない」と告げられ、gap の間会えず、再会する"""
    m = m.copy(); m.see(ev(contact=1)); f = m.see(ev(contact=1, leaving=1)).feel()
    for _ in range(gap): m.see(ev(absent=1))
    f["再会の喜び"] = m.see(ev(contact=1)).feel()["再会の喜び"]; return np.array([f[k] for k in EMO])

WORLDS = {
 "A ほとんど離れたことがない": dict(leave=.004, gap=5),
 "B 突然、長く戻らないことがあった": dict(leave=.06, announce=.6, gap=4, long=.25, long_gap=40),
 "C 相手は離れた後、嬉しそうに戻ってくる": dict(leave=.06, gap=5, joy=.15, joy_back=.95),
 "D 一人の時間に、よく何かを見つける": dict(leave=.06, gap=5, disc=.05, disc_alone=.6),
 "E 離れても、いつも決まった長さで戻る": dict(leave=.08, gap=3, fixed=True),
}
r3 = lambda v: round(float(v), 3); res = {}; SEEDS = 20
vec = {w: np.stack([probe(live(World(seed=s, **k))) for s in range(SEEDS)]) for w, k in WORLDS.items()}
res["同じ出来事への感情 (平均 ± 個体間のばらつき、各20個体)"] = {w: {**{e: f"{np.nanmean(v[:, i]):.2f} ± {np.nanstd(v[:, i]):.2f}" for i, e in enumerate(EMO)}, "別れを告げられた経験のない個体": int(np.isnan(v[:, 0]).sum())} for w, v in vec.items()}

# 経験から、どの世界で育ったかを当てられるか (自分を除いた平均に最も近い世界。偶然なら 20%)
names = list(vec); X = np.concatenate([vec[w] for w in names]); y = np.repeat(np.arange(len(names)), SEEDS); ok = ~np.isnan(X).any(1); X, y = X[ok], y[ok]; sd = X.std(0) + 1e-9; hit = []
for i in range(len(X)):
    keep = np.arange(len(X)) != i; c = np.stack([X[keep & (y == k)].mean(0) for k in range(len(names))]); hit.append(np.linalg.norm((c - X[i]) / sd, axis=1).argmin() == y[i])
res["感情から、育った世界を当てた割合 (偶然なら 0.2)"] = r3(np.mean(hit))

# 設計していない世界でも、経験と感情が対応するか: 相手の振る舞いを無作為に決めた300の世界
def rank(a): return np.argsort(np.argsort(a))
def rho(a, b): return r3(np.corrcoef(rank(a), rank(b))[0, 1])
rs = np.random.default_rng(1); par, out, mid = [], [], []
for s in range(300):
    k = dict(leave=rs.uniform(.02, .1), announce=rs.uniform(.5, 1), gap=int(rs.integers(2, 9)), long=rs.uniform(0, .3), long_gap=int(rs.integers(15, 50)), joy=rs.uniform(.1, .5), distress=rs.uniform(0, .3), joy_back=rs.uniform(.1, .9), disc=rs.uniform(0, .3), disc_alone=rs.uniform(0, .6))
    w = World(seed=1000 + s, **k); m = live(w, 4000); mid.append(probe(m)); out.append(probe(live(w, 1000, m))); par.append(k)
out, mid = np.array(out), np.array(mid); ok = ~np.isnan(out).any(1) & ~np.isnan(mid).any(1); out, mid, par = out[ok], mid[ok], [k for k, o in zip(par, ok) if o]; res["無作為な世界のうち、使えた数"] = int(ok.sum()); col = lambda f: np.array([f(k) for k in par]); e = lambda n: out[:, EMO.index(n)]
res["無作為な300の世界: 経験と感情の順位相関"] = {
 "離れている時間の割合 と 寂しさ": rho(col(lambda k: k["leave"] * (k["gap"] * (1 - k["long"]) + k["long_gap"] * k["long"])), e("寂しさ")),
 "長く戻らない確率 と 不安": rho(col(lambda k: k["long"]), e("不安")),
 "長く戻らない確率 と 再会の喜び": rho(col(lambda k: k["long"]), e("再会の喜び")),
 "戻った時の相手の嬉しさ − ふだんの嬉しさ と 期待": rho(col(lambda k: k["joy_back"] - k["joy"]), e("期待")),
 "一人の時 − 一緒の時の、見つける確率 と 楽しみ": rho(col(lambda k: k["disc_alone"] - k["disc"]), e("楽しみ")),
 "告げてから離れる頻度 と 驚き": rho(col(lambda k: k["leave"] * k["announce"]), e("驚き")),
 "(対照) 一緒の時に見つける確率 と 不安": rho(col(lambda k: k["disc"]), e("不安")),
}
res["持続性: 4000歩目と5000歩目の、個体間の順位相関"] = {n: rho(mid[:, i], out[:, i]) for i, n in enumerate(EMO)}

# 変われるか: B で育った個体が、E の世界に移る
m = live(World(seed=0, **WORLDS["B 突然、長く戻らないことがあった"])); w = World(seed=99, **WORLDS["E 離れても、いつも決まった長さで戻る"]); t = {}; a0 = probe(m)[1]; half = None
for n in range(0, 4001, 50):
    a = probe(m)[1]
    if n in (0, 100, 200, 500, 1000, 2000, 4000): t[f"{n}歩後"] = r3(a)
    if half is None and a <= a0 / 2: half = n
    live(w, 50, m)
res["B で育った個体が E の世界に移った後の、不安"] = t; res["不安が半分になるまでの歩数"] = half

# 学習の進み: 同じ世界で、経験が1000歩の個体と5000歩の個体
res["経験の長さによる違い (E の世界、20個体の平均)"] = {f"{n}歩": {e: r3(v) for e, v in zip(EMO, np.mean([probe(live(World(seed=s, **WORLDS["E 離れても、いつも決まった長さで戻る"]), n)) for s in range(SEEDS)], axis=0))} for n in (200, 1000, 5000)}

# 見たことのない出来事: A の個体のうち、一度も「告げられた別れ」を経験していない個体
never = [probe(live(World(seed=s, leave=0.))) for s in range(SEEDS)]
res["一度も離れたことがない個体 (20個体) の感情"] = {e: ("分からない" if np.isnan(never[0][i]) else r3(np.mean([v[i] for v in never]))) for i, e in enumerate(EMO)}
(Path(__file__).parent / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
