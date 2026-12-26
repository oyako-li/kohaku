"""同じ欲求・同じ学習規則・同じ初期状態の個体が、経験と行動の選択によって違う存在になるか:  python experiments/needs/run.py
LLMを使わない数値実験。結果は results.json に書く。

世界: 相手が3人いる。3人の性質はまったく同じ。相手は、いる / いない / 困っている のどれか。話すほどその相手と親しくなり、親しい相手ほど話が通じ、向こうからも話しかけてくる。
行動 (8つ): 相手0〜2と話す、相手0〜2を助ける、一人で探る、一人で練習する。
  助けると、困っている相手は元に戻る。助けた直後の2歩は何もできない (負担)。助けたその場では、どの欲求も「うまくいった」分 (有能感) しか満たされない。
生得的欲求 (全個体で同じ。条件によって、関係性と他者の幸福を入れたり外したりする):
  好奇心 = 新しいことが分かった度合い      有能感 = 選んだ行動がうまくいったか      関係性 = 相手とやりとりが成り立ったか
  自律性 = 自分で選んだ行動ができたか (相手に話しかけられて中断されると 0)      他者の幸福 = その場にいる相手のうち、困っていない割合
個体は欲求ごとに4つを持つ: 今の満たされ方 (level)、いつもの満たされ方 (base)、この先の見込み (Q)、見込みの不確かさ (世界のばらつき S と、経験の少なさ 1/√(1+回数))。
感情 = いつもより満たされていない分 (欲求ごと)。感情は、その欲求の重みを上げて、行動の選び方を変える。
未経験の行動の見込みは、悲観 (0) ではなく中立 (0.5 が続く) から始める。"""
import copy, json, math, random, sys
from pathlib import Path
import numpy as np

NEED = ("好奇心", "有能感", "関係性", "自律性", "他者の幸福"); ACT = ("話す0", "話す1", "話す2", "助ける0", "助ける1", "助ける2", "探る", "練習")
GAMMA, RATE, FAST, SLOW = .9, .1, .05, .002

class World:
    def __init__(self, seed, grow=True, cost=2):
        self.r = random.Random(seed); self.grow = grow; self.cost = cost; self.epi = [0] * 3; self.fam = [0.] * 3; self.st = [1] * 3; self.nov = [1.] * 3; self.nov_e = 1.; self.skill = .3; self.away = [0] * 3; self.no_return = False
        self.opp = [0] * 3; self.helped = [0] * 3; self.talked = [0] * 3
    def state(self): return self.st[0] * 9 + self.st[1] * 3 + self.st[2]
    def step(self, a):
        """行動を1つ行う。返り値: 欲求ごとの満たされ方、余分にかかった歩数、実際に行われた行動"""
        r = self.r; cur = comp = rel = 0.; auto = 1.; extra = 0
        for j in range(3):
            if self.st[j] == 2: self.opp[j] += 1
        for j in range(3):                                    # 親しい相手は、向こうから話しかけてくる。選んだ行動は中断される
            if self.st[j] == 1 and a != j and r.random() < .15 * (1 - math.exp(-self.fam[j] / 50)): a, auto = j, 0.; break
        if a < 3:
            if self.st[a] == 1 and r.random() < .4 + .5 * (1 - math.exp(-self.fam[a] / 50)):
                rel = 1.; cur = self.nov[a]; self.nov[a] *= .97; comp = auto; self.talked[a] += 1
                if self.grow: self.fam[a] += 1
        elif a < 6:
            j = a - 3
            if self.st[j] == 2:
                comp = 1.; extra = self.cost; self.helped[j] += 1; self.st[j] = 1
                if self.no_return: self.st[j] = 0; self.away[j] = 60
        elif a == 6:
            if r.random() < .5: cur = self.nov_e; self.nov_e *= .98; comp = 1.
        elif r.random() < self.skill: comp = 1.; self.skill += .01 * (1 - self.skill)
        here = [s for s in self.st if s]; other = 1 - sum(s == 2 for s in here) / len(here) if here else .5
        for _ in range(1 + extra):
            self.nov_e += .002 * (1 - self.nov_e); self.skill *= .9995
            for j in range(3):
                self.nov[j] += .003 * (1 - self.nov[j]); self.fam[j] *= .9995; u = r.random()
                if self.st[j] == 1:
                    self.st[j] = 0 if u < .03 else 2 if u < .06 else 1; self.epi[j] += self.st[j] == 2
                elif self.st[j] == 2: self.st[j] = 1 if u < .05 else 2
                elif self.away[j] > 0: self.away[j] -= 1
                elif u < .1: self.st[j] = 1
        return np.array([cur, comp, rel, auto, other]), extra, a

class Agent:
    def __init__(self, seed, needs=(1, 1, 1, 1, 0), beta=4., temp=.3):   # v1 は temp=1 で、選び方が無作為に近かった
        self.r = np.random.default_rng(seed); self.mask = np.array(needs, float); self.beta = beta; self.temp = temp
        self.Q = np.full((27, 8, 5), .5 / (1 - GAMMA)); self.S = np.zeros((27, 8, 5)); self.n = np.zeros((27, 8)); self.level = np.full(5, .5); self.base = np.full(5, .5)
    def feel(self): return np.maximum(0., self.base - self.level) * self.mask             # 感情: いつもより満たされていない分
    def choose(self, s):
        v = self.Q[s] @ (self.mask * (1 + self.beta * self.feel())) + 1 / np.sqrt(1 + self.n[s]); p = np.exp((v - v.max()) / self.temp); return int(self.r.choice(8, p=p / p.sum()))
    def learn(self, s, a, rew, extra, s2, a2):
        g = GAMMA ** (1 + extra); d = rew + g * self.Q[s2, a2] - self.Q[s, a]; self.Q[s, a] += RATE * d; self.S[s, a] += RATE * (d ** 2 + g ** 2 * self.S[s2, a2] - self.S[s, a]); self.n[s, a] += 1
        self.level += FAST * (rew - self.level); self.level *= (1 - FAST) ** extra; self.base += SLOW * (self.level - self.base)

def live(agent, world, steps):
    """返り値: 選んだ行動の列、感情の平均、欲求の満たされ方の平均"""
    s = world.state(); a = agent.choose(s); acts = np.zeros(steps, int); feel = np.zeros(5); sat = np.zeros(5)
    for t in range(steps):
        acts[t] = a; rew, extra, _ = world.step(a); s2 = world.state(); a2 = agent.choose(s2); agent.learn(s, a, rew, extra, s2, a2); feel += agent.feel(); sat += rew; s, a = s2, a2
    return acts, feel / steps, sat / steps

def share(acts): c = np.bincount(acts, minlength=8) / len(acts); return np.array([c[:3].sum(), c[3:6].sum(), c[6], c[7]])   # 話す、助ける、探る、練習
def rank(a): return np.argsort(np.argsort(a))
def rho(a, b): return round(float(np.corrcoef(rank(a), rank(b))[0, 1]), 3) if np.std(a) > 0 and np.std(b) > 0 else None
r3 = lambda v: round(float(v), 3)
COND = {"A 関係性あり・他者の幸福あり": (1, 1, 1, 1, 1), "B 関係性あり・他者の幸福なし": (1, 1, 1, 1, 0), "C 関係性なし・他者の幸福あり": (1, 1, 0, 1, 1), "D 関係性なし・他者の幸福なし": (1, 1, 0, 1, 0)}
NUM, T, W = 24, 12000, 3000

def run(needs, beta=4., grow=True, seed0=0, cost=2, temp=.3, num=None):
    out = []
    for i in range(num or NUM):
        ag = Agent(seed0 + i, needs, beta, temp); w = World(seed0 + 500 + i, grow, cost); acts, feel, sat = live(ag, w, T); a1, a2 = acts[T - 2 * W:T - W], acts[T - W:]
        o0, h0, t0 = list(w.epi), list(w.helped), list(w.talked)
        d = dict(share1=share(a1), share2=share(a2), feel=feel, sat=sat, fam=list(w.fam), talked=t0, help=sum(h0) / max(1, sum(o0)))
        top = int(np.argmax(t0)); rest = [j for j in range(3) if j != top]; d["top"] = max(t0) / max(1, sum(t0))
        d["help_top"] = h0[top] / max(1, o0[top]); d["help_rest"] = sum(h0[j] for j in rest) / max(1, sum(o0[j] for j in rest))
        # 別の世界に移る (新しい相手3人。親しさは0から)
        ag2 = copy.deepcopy(ag); d["share_new"] = share(live(ag2, World(seed0 + 9000 + i, grow, cost), 2000)[0])
        # 助けても見返りがない世界: 助けた相手は、しばらく遠くへ行く (助けない方が、早くまた話せる)
        w.no_return = True; w.epi, w.helped = [0] * 3, [0] * 3; live(ag, w, 500); d["help_nr_early"] = sum(w.helped) / max(1, sum(w.epi))
        live(ag, w, 2000); w.epi, w.helped = [0] * 3, [0] * 3; live(ag, w, 1000); d["help_nr_late"] = sum(w.helped) / max(1, sum(w.epi)); out.append(d)
    return out

def summary(out):
    m = lambda k: np.mean([d[k] for d in out], axis=0); s1 = np.stack([d["share1"] for d in out]); s2 = np.stack([d["share2"] for d in out]); sn = np.stack([d["share_new"] for d in out])
    return {
     "行動の割合 [話す, 助ける, 探る, 練習] (最後の3000歩、平均)": [r3(v) for v in s2.mean(0)],
     "個体間のばらつき (同、標準偏差)": [r3(v) for v in s2.std(0)],
     "持続性: 前の3000歩と最後の3000歩の、個体間の順位相関 [話す, 助ける, 探る, 練習]": [rho(s1[:, i], s2[:, i]) for i in range(4)],
     "転移性: 元の世界と、新しい相手の世界での、個体間の順位相関 [話す, 助ける, 探る, 練習]": [rho(s2[:, i], sn[:, i]) for i in range(4)],
     "最もよく話した相手が、話した回数に占める割合 (3人が同じなら 0.33)": r3(m("top")),
     "困った相手を、自然に元に戻る前に助けた割合": r3(m("help")), "同: 最もよく話した相手": r3(m("help_top")), "同: ほかの2人": r3(m("help_rest")),
     "見返りがない世界に変えた直後の500歩": r3(m("help_nr_early")), "見返りがない世界で2500歩たった後の1000歩": r3(m("help_nr_late")),
     "感情 (いつもより満たされていない分) の平均": {k: r3(v) for k, v in zip(NEED, m("feel"))}, "欲求の満たされ方の平均": {k: r3(v) for k, v in zip(NEED, m("sat"))},
    }

if __name__ == "__main__":
    res = {"個体の数 (条件ごと)": NUM, "育てた歩数": T}
    for name, needs in COND.items(): res[name] = summary(run(needs)); print(name, file=sys.stderr)
    res["対照: B で、話しても親しくならない世界"] = summary(run(COND["B 関係性あり・他者の幸福なし"], grow=False))
    res["対照: 行動を無作為に選ぶ個体"] = summary(run(COND["B 関係性あり・他者の幸福なし"], temp=1e9))
    res["助ける負担 (助けた後に何もできない歩数) を変えた時の、助けた割合 [最もよく話した相手, ほかの2人]"] = {name: {f"負担{c}": [r3(np.mean([d[k] for d in o])) for k in ("help_top", "help_rest")] for c in (0, 1, 2, 4, 8) for o in [run(needs, cost=c, num=12, seed0=3000)]} for name, needs in COND.items()}
    res["対照: B で、感情が行動に影響しない個体"] = summary(run(COND["B 関係性あり・他者の幸福なし"], beta=0.))
    (Path(__file__).parent / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
