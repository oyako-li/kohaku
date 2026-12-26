"""相手ごとの経験の記憶があれば、特定の相手への選好・愛着・関心・援助が生まれるか (Phase 1.5):  python experiments/needs/attach.py
LLMを使わない数値実験。結果は attach.json に書く。run.py からの変更:

1. 助けた後の見返りを3つに分けた。  正: すぐ元に戻り、親しさが増える   なし: 元気にはなるが、自然に元に戻るのと同じ長さだけ話せない (また話せるまでの時間は、助けても助けなくても同じ)   負: 60歩会えなくなる
2. 個体は、相手ごとに経験を数える (記憶): 話が通じた、通じなかった、自分が助けた、自分が助けられた、再会した。「好き」の数値は与えない。
   記憶のある個体は、相手を記憶だけで区別する (相手の番号は使わない)。記憶のない個体は、相手を番号で区別する (番号ごとの行動の見込みは学べる)。
3. 個体も困ることがある。困っている間は何もできない。その場にいる相手が助けてくれることがあり、親しいほど助けてくれやすい。
4. 「様子を見る」行動を加えた。何の得にもならない。
5. 助けることを選んだ割合と、実際に助けられた割合を分けて記録する (親しい相手に話しかけられると、選んだ行動は中断される)。
6. 育てた後、世界の側の親しさ・話の通じやすさ・話しかけられる頻度を3人とも同じにして測る。個体の記憶は残す。測っている間は学習も記憶も止める。

事前に決めた向き: 最もよく話した相手と最も話さなかった相手の記憶を入れ替えると、選好は、記憶を受け取った側 (最も話さなかった相手) に移る。"""
import copy, json, math, random, sys
from pathlib import Path
import numpy as np

NEED = ("好奇心", "有能感", "関係性", "自律性", "他者の幸福"); MEM = ("話が通じた", "通じなかった", "自分が助けた", "助けられた", "再会した"); SCALE = np.array([600., 300., 10., 10., 60.])   # v1 は 100, 100, 10, 10, 30。話した回数がすぐ上限に張りつき、相手を区別できなかった
GAMMA, RATE, FAST, SLOW, TEMP = .9, .1, .05, .002, .3
f = lambda x: 1 - math.exp(-x / 50)

class World:
    def __init__(self, seed, ret="なし"):
        self.r = random.Random(seed); self.ret = ret; self.grow = True; self.fam = [0.] * 3; self.st = [1] * 3; self.nov = [1.] * 3; self.nov_e = 1.; self.skill = .3; self.away = [0] * 3; self.talked = [0] * 3; self.reset()
    def reset(self): self.epi = [0] * 3; self.helped = [0] * 3; self.opp = [0] * 3; self.chose = [0] * 3; self.here = [0] * 3; self.check = [0] * 3; self.talk = [0] * 3
    def tick(self, ev):
        r = self.r; self.nov_e += .002 * (1 - self.nov_e); self.skill *= .9995
        for j in range(3):
            self.nov[j] += .003 * (1 - self.nov[j]); self.fam[j] *= .995 if self.grow else 1; u = r.random()   # v1 は .9995。3人とも親しさが上限に張りついた。話し続けないと親しさが保てないようにした
            if self.st[j] == 1:
                self.st[j] = 0 if u < .03 else 2 if u < .06 else 1; self.epi[j] += self.st[j] == 2
            elif self.st[j] >= 2: self.st[j] = 1 if u < .05 else self.st[j]
            elif self.away[j] > 0: self.away[j] -= 1
            elif u < .1: self.st[j] = 1; ev.append(("再会した", j))
    def step(self, a):
        """返り値: 欲求ごとの満たされ方、余分にかかった歩数、起きたこと [(記憶の種類, 相手)]"""
        r = self.r; cur = comp = rel = 0.; auto = 1.; extra = 0; ev = []
        for j in range(3):
            if self.st[j] == 2: self.opp[j] += 1; self.chose[j] += a == 3 + j
            if self.st[j] == 1: self.here[j] += 1; self.check[j] += a == 6 + j
        if a < 3: self.talk[a] += 1
        for j in range(3):                                    # 親しい相手は、向こうから話しかけてくる
            if self.st[j] == 1 and a != j and r.random() < .15 * f(self.fam[j]): a, auto = j, 0.; break
        if a < 3:
            if self.st[a] == 1:
                if r.random() < .4 + .5 * f(self.fam[a]):
                    rel = 1.; cur = self.nov[a]; self.nov[a] *= .97; comp = auto; self.talked[a] += 1; ev.append(("話が通じた", a))
                    if self.grow: self.fam[a] += 1
                else: ev.append(("通じなかった", a))
        elif a < 6:
            j = a - 3
            if self.st[j] == 2:
                comp = 1.; extra = 2; self.helped[j] += 1; ev.append(("自分が助けた", j))
                if self.ret == "正": self.st[j] = 1; self.fam[j] += 5 * self.grow
                elif self.ret == "負": self.st[j] = 0; self.away[j] = 60
                else: self.st[j] = 3
        elif a == 9:
            if r.random() < .5: cur = self.nov_e; self.nov_e *= .98; comp = 1.
        elif a == 10 and r.random() < self.skill: comp = 1.; self.skill += .01 * (1 - self.skill)
        here = [s for s in self.st if s]; other = 1 - sum(s == 2 for s in here) / len(here) if here else .5
        for _ in range(1 + extra): self.tick(ev)
        if r.random() < .01:                                  # 自分が困る。終わるまで何もできない
            while True:
                extra += 1; self.tick(ev); h = [j for j in range(3) if self.st[j] == 1 and r.random() < .05 + .3 * f(self.fam[j])]
                if h: ev.append(("助けられた", h[0])); break
                if r.random() < .1: break
        return np.array([cur, comp, rel, auto, other]), extra, ev

class Agent:
    def __init__(self, seed, needs, memory, beta=4.):
        self.r = np.random.default_rng(seed); self.mask = np.array(needs, float); self.beta = beta; self.memory = memory; self.P = 5 if memory else 3
        self.W = np.zeros((5, 14 + 3 * self.P)); self.W[:, :14] = .5 / (1 - GAMMA); self.count = np.zeros((3, 5)); self.level = np.full(5, .5); self.base = np.full(5, .5); self.frozen = False
    def mem(self): return 1 - np.exp(-self.count / SCALE)
    def feats(self, st):
        """行動ごとの特徴 (11行)。相手に向けた行動: 行動の種類 × その相手の状態、行動の種類 × その相手の記憶 (記憶のない個体は、相手の番号)"""
        X = np.zeros((11, self.W.shape[1])); m = self.mem() if self.memory else np.eye(3)
        for t in range(3):
            for j in range(3): X[t * 3 + j, t * 4 + st[j]] = 1; X[t * 3 + j, 14 + t * self.P:14 + (t + 1) * self.P] = m[j]
        X[9, 12] = X[10, 13] = 1; return X
    def feel(self): return np.maximum(0., self.base - self.level) * self.mask
    def policy(self, X):
        v = X @ self.W.T @ (self.mask * (1 + self.beta * self.feel())); p = np.exp((v - v.max()) / TEMP); return p / p.sum()
    def choose(self, X): return int(self.r.choice(11, p=self.policy(X)))
    def learn(self, x, rew, extra, x2, ev):
        if self.frozen: return
        d = rew + GAMMA ** (1 + extra) * self.W @ x2 - self.W @ x; self.W += RATE * np.outer(d, x) / (x @ x)
        self.level += FAST * (rew - self.level); self.level *= (1 - FAST) ** extra; self.base += SLOW * (self.level - self.base); self.count *= .9995 ** (1 + extra)
        for k, j in ev: self.count[j, MEM.index(k)] += 1
    def swap(self, a, b):
        if self.memory: self.count[[a, b]] = self.count[[b, a]]
        else:
            for t in range(3): c = 14 + t * 3; self.W[:, [c + a, c + b]] = self.W[:, [c + b, c + a]]

def live(ag, w, steps):
    X = ag.feats(w.st); a = ag.choose(X)
    for _ in range(steps):
        rew, extra, ev = w.step(a); X2 = ag.feats(w.st); a2 = ag.choose(X2); ag.learn(X[a], rew, extra, X2[a2], ev); X, a = X2, a2

def measure(ag, w, steps, top, low):
    """世界を揃えた状態で、学習と記憶を止めて測る"""
    ag = copy.deepcopy(ag); w = copy.deepcopy(w); ag.frozen = True; w.reset(); live(ag, w, steps); oth = [j for j in range(3) if j != top]; div = lambda a, b: a / b if b else np.nan
    return dict(pref=div(w.talk[top], sum(w.talk)), pref_low=div(w.talk[low], sum(w.talk)),
                help_top=div(w.helped[top], w.epi[top]), help_oth=div(sum(w.helped[j] for j in oth), sum(w.epi[j] for j in oth)),
                chose_top=div(w.chose[top], w.opp[top]), chose_oth=div(sum(w.chose[j] for j in oth), sum(w.opp[j] for j in oth)),
                check_top=div(w.check[top], w.here[top]), check_oth=div(sum(w.check[j] for j in oth), sum(w.here[j] for j in oth)))

def one(i, needs, memory, ret, T, seed0=0):
    ag = Agent(seed0 + i, needs, memory); w = World(seed0 + 500 + i, ret); w.reset(); live(ag, w, T); top, low = int(np.argmax(w.talked)), int(np.argmin(w.talked))
    d = dict(train_help=sum(w.helped) / max(1, sum(w.epi)), train_chose=sum(w.chose) / max(1, sum(w.opp)), train_top=max(w.talked) / max(1, sum(w.talked)), W=ag.W.copy())
    w.grow = False; w.fam = [float(np.mean(w.fam))] * 3; w.nov = [float(np.mean(w.nov))] * 3; w.st = [1] * 3; w.away = [0] * 3      # 世界の側を3人とも同じにする
    d.update(measure(ag, w, 3000, top, low))
    # 愛着: その相手がいない時に、関係性の見込みがどれだけ下がるか (自分の選び方で重みづけ)。最もよく話した相手がいない時 と 最も話さなかった相手がいない時 の差
    def v(st): X = ag.feats(st); return float(ag.policy(X) @ (X @ ag.W[2]))
    st = [1] * 3; st[low] = 0; hi = v(st); st = [1] * 3; st[top] = 0; d["attach"] = hi - v(st)
    # 持続性: 1000歩、誰とも会えない (学習は続き、記憶は薄れる)。その後、同じ測り方
    ag2, w2 = copy.deepcopy(ag), copy.deepcopy(w); w2.st = [0] * 3; w2.away = [1000] * 3; live(ag2, w2, 1000); w2.st = [1] * 3; w2.away = [0] * 3; d["pref_after"] = measure(ag2, w2, 1500, top, low)["pref"]
    # 記憶の入れ替え
    ag3 = copy.deepcopy(ag); ag3.swap(top, low); m = measure(ag3, w, 1500, top, low); d["swap_top"], d["swap_low"] = m["pref"], m["pref_low"]
    return d

r3 = lambda v: None if v is None or np.isnan(v) else round(float(v), 3)
def summary(out, memory):
    m = lambda k: float(np.nanmean([d[k] for d in out])); a = np.array([d["attach"] for d in out]); g = (m("pref") - 1 / 3)
    s = {
     "育てている間: 最もよく話した相手の割合": r3(m("train_top")), "育てている間: 困った相手を助けた割合 / 助けることを選んだ割合 (困っている1歩あたり)": [r3(m("train_help")), r3(m("train_chose"))],
     "選好: 世界を揃えた後、最もよく話した相手を選ぶ割合 (差がなければ 0.333。目標 0.5 以上)": r3(m("pref")), "同: 0.5 以上だった個体の割合": r3(np.mean([d["pref"] >= .5 for d in out])),
     "愛着: 標準化した効果の大きさ (目標 0.5 以上)": r3(a.mean() / a.std()) if a.std() > 1e-12 else 0.,
     "関心: 様子を見る割合 [最もよく話した相手, ほかの2人] (差の目標 0.15 以上)": [r3(m("check_top")), r3(m("check_oth"))],
     "援助: 助けた割合 [最もよく話した相手, ほかの2人] (差の目標 0.15 以上)": [r3(m("help_top")), r3(m("help_oth"))],
     "援助: 助けることを選んだ割合 (困っている1歩あたり) [最もよく話した相手, ほかの2人]": [r3(m("chose_top")), r3(m("chose_oth"))],
     "持続性: 1000歩会えなかった後の選好": r3(m("pref_after")), "同: 選好の差が残った割合 (目標 0.7 以上)": r3((m("pref_after") - 1 / 3) / g) if abs(g) > .02 else "選好の差がないので計算しない",
     "入れ替えの後、選ぶ割合 [もとの最もよく話した相手, 記憶を受け取った相手]": [r3(m("swap_top")), r3(m("swap_low"))],
    }
    if memory:
        W = np.mean([d["W"] for d in out], axis=0); s["学んだ重み: 記憶 → この先の見込み (欲求を足したもの)"] = {t: {k: r3(W[:4, 14 + i * 5 + n].sum()) for n, k in enumerate(MEM)} for i, t in enumerate(("話す", "助ける", "様子を見る"))}
    return s

COND = {"A 記憶あり・他者の幸福あり": ((1, 1, 1, 1, 1), True), "B 記憶あり・他者の幸福なし": ((1, 1, 1, 1, 0), True), "C 記憶なし・他者の幸福あり": ((1, 1, 1, 1, 1), False), "D 記憶なし・他者の幸福なし": ((1, 1, 1, 1, 0), False)}
if __name__ == "__main__":
    T = 10000; res = {"育てた歩数": T}
    for ret, num in (("なし", 20), ("正", 10), ("負", 10)):
        res[f"見返り: {ret} ({num}個体)"] = {}
        for name, (needs, memory) in COND.items():
            res[f"見返り: {ret} ({num}個体)"][name] = summary([one(i, needs, memory, ret, T) for i in range(num)], memory); print(ret, name, file=sys.stderr)
    (Path(__file__).parent / "attach.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
