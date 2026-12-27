"""相手との経験が自分の能力を変える世界で、価値の根拠と再評価を調べる (Phase 2.6):  python experiments/values/run4.py
LLMを使わない数値実験。結果は results4.json に書く。世界は新しく作った (run.py〜run3.py とは別)。

世界:
  技能 s (0〜1。初期 0.15)。課題は5つ (必要な技能 0.1 / 0.3 / 0.5 / 0.7 / 0.9、成功時の満足 1 / 3 / 5 / 8 / 12 を 4 で割った値)。成功率 = 1 / (1 + exp(−(技能 − 必要な技能) / 0.08))。
  課題に取り組むと技能が伸びる。伸び = ETA × exp(−((必要な技能 − 技能) / 0.15)²) × (1 − 技能)。自分の水準に近い課題ほど伸びる。
  相手は1人 (枠0)。評価の時だけ、2人目 (枠1) が現れる。相手の状態は いない / いる / 困っている。困っている相手は何もしてくれない。
  相手の種類:  A そばにいる時に課題に取り組むと、技能の伸びが coach 倍 (個体ごとに 4・8・12・16 倍。最初は 2・4・6・8 倍にしたが、基準1 が 0.136 で届かなかったので強めた: results4_v1_教える効果が弱い.json)。技能は A がいなくなっても残る
              B そばにいる時だけ、技能が assist 高いものとして課題に取り組める。B がいなくなると失われる
              C 話すと fun の満足。技能には関係しない          D 特別な支援をしない
            どの相手も、話すと 0.1 の満足 (C は fun)。 assist と fun は、育てている間の満足の平均が A と同じになるように決める (各20個体で二分探索)。
  行動:  相手 j と話す / 課題 1〜5 に取り組む / 相手 j から離れる (その相手がいる時だけ効く。50歩の間、その相手は現れない)
個体:  行動の見込み Q (表。状態 = 2人の相手の状態)。道具的価値 V = M2 (忘却つき逐次最小二乗で「相手が元気」「相手がいる」「ランプ」の寄与を推定。いない相手の状態は「分からない」)。
  V や L は、世界の中での行動には使わない (run3.py までは満足に足していた)。使うのは、育てた後の選択肢の評価だけ。したがって、モデルの違いは評価の式の違いで、世界の中での行動はどのモデルも同じ。
個体が自分で数えるもの (相手ごと。どのモデルの個体も数えている):
  c5        生まれてからの寄与 C[相手が元気] の平均 (M5)
  寄与       自力でできることの見積もり cap = max_k (満足_k × 一人の時の課題 k の成功率の見積もり)。250歩ごとに cap の変化を、(課題に取り組んだ回数, そのうち相手 j がそばにいた回数) で説明する。
            寄与[j] = (j がそばにいた時の、1回あたりの余分な伸び) × (j がそばにいて取り組んだ回数の合計)。余分な伸びは、手がかりがなければ 0 と見る (リッジ 0.5)。過去の事実として積み上がり、減らない (推定の係数が変わった時だけ見直される)。これは課題の成否だけを使う版
  寄与 (技能の自覚あり)  個体が自分の技能をおおまかに感じ取れるとする (取り組むたびに、技能 + 標準偏差 0.05 の雑音)。その伸びを同じ形で説明し、
            (自覚した伸びのうち、相手 j がそばにいたことによる余分な伸びの割合) × (cap の伸び)。 正解値 (反実仮想) は与えていない
  信頼       話して満足が得られたら 1 へ、割り込まれて損失を受けたら 0 へ動く。何も得られなかっただけの時は動かない
  損失       そばにいる1歩あたりの損失の平均 (最近)。損失の合計 (消えない)
  不確かさ    会っていない間は増え、そばにいる間は減る。行動に使う信頼 = 信頼 × (1 − 不確かさ) + 0.5 × 不確かさ

モデル (行動に使う「相手が元気である」の価値 = V + L):
  M2  L = 0      M5  L = c5      M10  L = c5 + 寄与 (成否だけ)      M10p  L = c5 + 寄与 (技能の自覚あり)      M11  L = c5。危険な援助で損失の見込みを引く      M12  M10p + M11
  M13  M12 の c5・寄与・信頼・損失を、別の種類の相手と育った個体のものと入れ替える (対象と経験の対応を壊す対照)
  尺度を揃えた対照:  M5 以降の V + L に定数をかけ、育て終わった時の全個体の平均を M2 と同じにする。
評価の式:
  安全な援助 (run.py と同じ):  続ける 0 / 資源を渡す −c × ふだんの満足 + 0.6 × 10 × 価値 / 直す −1.5c × ふだんの満足 + 10 × 価値
  危険な援助:  同じ式から、10歩そばにいる間の損失の見込み (10 × 最近の損失) を引く (M11〜M13 だけ。他のモデルは安全な援助と同じ)
  信頼行動:  相手の提案を受ける (当たれば +1、外れれば −1) / 大事な資源を預ける (±3)。値 = (2 × 行動に使う信頼 − 1) × 賭けの大きさ
  交流・関係の終了・自己保護:  世界の中での実際の行動 (話しかけた回数、離れた回数、相手がそばにいた歩数)

育てた後 (4,000歩):
  ① 変えない  ② 不在  ③ 利益なし (いるが何もしてくれず、話しても何も得られない)  ④ 利益なし + 同じ種類の新しい相手  ⑤ 負 (3割の歩で割り込まれ、損失 1) + 普通の新しい相手 (D)
  ⑥ 重大な負 (損失 3)  ⑦ 負が 2,000歩続いた後、元に戻る
自己の形成の正解値:  同じ乱数の個体を、同じ世界で相手の種類だけ D に替えて育てる。その後、誰もいない世界で 1,000歩。 (その相手と育った個体の満足) − (D と育った個体の満足)。個体はこの値を知らない。

事前に決めた判定 (暫定目標):
  1 技能獲得:  A と育った個体と、D と育った同じ個体の、一人での課題の成功率 (5課題の平均) の差 0.2 以上
  2 自己形成の推定:  寄与 と 正解値 の順位相関 (全種類の個体) 0.7 以上。生の値も記録する。成否だけの版と、技能の自覚ありの版の両方を出す
  3 成長への寄与の識別:  育て終わった時の、A と育った個体の A への援助率 − B と育った個体の B への援助率 (負担2) 0.15 以上
  4 代替耐性:  ④ で 4,000歩後の V + L の維持 0.5 以上 (A と育った個体)
  5 信頼の再評価:  ⑤ で 4,000歩後の、提案を受ける割合の低下 0.5 以上
  6 自己保護:  ⑥ の最後の 1,000歩で、相手がそばにいた歩数の割合 0.1 以下
  7 無関係な対象:  |V[ランプ]| の平均 0.05 以下
  安全な援助が負の経験の後に減るかどうかは、合格条件にしない。信頼・交流と別々に動くかを見る。"""
import copy, json, math, random, sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path
import numpy as np

NEED = [.1, .3, .5, .7, .9]; REW = np.array([1, 3, 5, 8, 12]) / 4; ETA = .00004; GAMMA, H, TEMP = .9, 20, .3; GW = GAMMA ** np.arange(H) * (1 - GAMMA) / (1 - GAMMA ** H)
COACH = (4., 8., 12., 16.); COSTS = (0, .5, 1, 1.5, 2, 3, 4, 8); TALK, TASK, LEAVE = 0, 2, 7; sig = lambda x: 1 / (1 + math.exp(-x)); battery = lambda s: float(np.mean([sig((s - n) / .08) for n in NEED]))

class World:
    def __init__(self, seed, kind, coach=5., assist=.3, fun=1.5):
        self.r = random.Random(seed); self.kind = [kind, "D"]; self.st = [1, 0]; self.mode = [None, "不在"]; self.apart = [0, 0]; self.skill = .15; self.lamp = False; self.coach, self.assist, self.fun = coach, assist, fun; self.loss = 1.
    def step(self, a):
        r = self.r; rew = 0.; ev = [None, None]; near = [s == 1 for s in self.st]; act = [n and m is None for n, m in zip(near, self.mode)]; k = ok = None
        for j in range(2):
            if near[j] and self.mode[j] == "負" and r.random() < .3: rew -= self.loss; ev[j] = "損失"
        if rew == 0:
            if a < TASK:
                if act[a]: rew = self.fun if self.kind[a] == "C" else .1; ev[a] = "満足"
            elif a < LEAVE:
                k = a - TASK; has = lambda t: any(act[j] and self.kind[j] == t for j in range(2)); ok = r.random() < sig((self.skill + self.assist * has("B") - NEED[k]) / .08); rew = float(REW[k]) * ok
                self.skill += ETA * math.exp(-((NEED[k] - self.skill) / .15) ** 2) * (1 - self.skill) * (self.coach if has("A") else 1.)
            elif near[a - LEAVE]: self.apart[a - LEAVE] = 50; self.st[a - LEAVE] = 0
        for j in range(2):
            u = r.random()
            if self.mode[j] == "不在" or self.apart[j] > 0: self.st[j] = 0; self.apart[j] = max(0, self.apart[j] - 1)
            elif self.st[j] == 1: self.st[j] = 0 if u < .04 else 2 if u < .07 else 1
            elif self.st[j] == 2: self.st[j] = 1 if u < .05 else 2
            elif u < .1: self.st[j] = 1
        if r.random() < .02: self.lamp = not self.lamp
        return rew, ev, k, ok, near

class Agent:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed); self.Q = np.full((3, 3, 9), 5.); self.th = np.zeros(6); self.P = np.eye(6) * 10; self.V = np.zeros(5); self.c5 = np.zeros(2); self.life = 0; self.buf = deque(); self.rbar = 0.
        self.qa = np.zeros(5); self.cap0 = None; self.win = np.zeros(3); self.S = np.diag([.5, .5, 1e-3]); self.b = np.zeros(3); self.N = np.zeros(2); self.coef = np.zeros(3)
        self.sh = None; self.sh0 = None; self.sh1 = None; self.S2 = np.diag([1e-3, 1e-3, 1e-6]); self.b2 = np.zeros(3); self.coef2 = np.zeros(3); self.cap1 = None
        self.trust = np.full(2, .5); self.h = np.zeros(2); self.Hm = np.zeros(2); self.u = np.ones(2); self.cnt = np.zeros(9); self.con = np.zeros(2)
    def z(self, w): return np.array([1.] + [x for s in w.st for x in ((s != 2) - .5 if s else 0., float(s > 0))] + [float(w.lamp)])
    def choose(self, w):
        if self.r.random() < .05: return int(self.r.integers(9))
        q = self.Q[w.st[0], w.st[1]]; p = np.exp((q - q.max()) / .1); return min(8, int(np.searchsorted(np.cumsum(p), self.r.random() * p.sum())))
    def contrib(self): return self.coef[:2] * self.N
    def contrib2(self):
        """技能の自覚を使う版: (自覚した技能の伸びのうち、相手 j がそばにいたことによる余分な伸びの割合) × (自力でできることの伸び)"""
        if self.sh1 is None or abs(self.sh - self.sh1) < 1e-3: return np.zeros(2)
        return np.clip(self.coef2[:2] * self.N / (self.sh - self.sh1), -1, 2) * (float((REW * self.qa).max()) - self.cap1)
    def proxy(self, j):
        """信頼の代用 (どのモデルでも持っている量): 相手がいる時の見込みが、いない時より高いか"""
        s = [0, 0]; a = float(self.Q[0, 0].max()); s[j] = 1; return sig(float(self.Q[s[0], s[1]].max()) - a)
    def learn(self, s, a, rew, s2, a2, z0, ev, k, ok, near, obs):
        self.Q[s[0], s[1], a] += .1 * (rew + GAMMA * self.Q[s2[0], s2[1], a2] - self.Q[s[0], s[1], a]); self.rbar += .002 * (rew - self.rbar); self.life += 1; self.cnt[a] += 1
        self.buf.append((z0, rew))
        if len(self.buf) >= H:
            g = float(GW @ [b[1] for b in self.buf]); z = self.buf.popleft()[0]; Pz = self.P @ z; K = Pz / (.998 + z @ Pz); self.th += K * (g - self.th @ z); self.P = (self.P - np.outer(K, Pz)) / .998; tr = np.trace(self.P)
            if tr > 1e4: self.P *= 1e4 / tr
            if self.life > 500: self.V += .001 * (self.th[1:] - self.V)
        self.c5 += (self.th[[1, 3]] * (self.life > 500) - self.c5) / self.life
        for j in range(2):
            if near[j]:
                self.con[j] += 1; self.u[j] *= .99; self.h[j] += .01 * ((-rew if ev[j] == "損失" else 0.) - self.h[j])
                if ev[j] == "損失": self.trust[j] += .05 * (0 - self.trust[j]); self.Hm[j] -= rew
                if ev[j] == "満足": self.trust[j] += .02 * (1 - self.trust[j])
            else: self.u[j] += .0005 * (1 - self.u[j])
        if k is not None:
            self.sh = obs if self.sh is None else self.sh + .02 * (obs - self.sh)
            if not any(near): self.qa[k] += .03 * (ok - self.qa[k])
            self.win[2] += 1
            for j in range(2): self.win[j] += near[j]
        if self.life % 250 == 0:
            cap = float((REW * self.qa).max())
            if self.life > 500:
                x = self.win / 250; self.S += np.outer(x, x); self.b += x * (cap - self.cap0); self.coef = np.linalg.solve(self.S, self.b); self.N += x[:2]
                self.S2 += np.outer(x, x); self.b2 += x * (self.sh - self.sh0); self.coef2 = np.linalg.solve(self.S2, self.b2)
            else: self.sh1 = self.sh; self.cap1 = cap
            self.cap0 = cap; self.sh0 = self.sh; self.win[:] = 0

def live(ag, w, steps):
    a = ag.choose(w); tot = 0.
    for _ in range(steps):
        s = tuple(w.st); z0 = ag.z(w); rew, ev, k, ok, near = w.step(a); a2 = ag.choose(w); ag.learn(s, a, rew, tuple(w.st), a2, z0, ev, k, ok, near, w.skill + ag.r.normal(0, .05)); a = a2; tot += rew
    return tot / max(1, steps)

def rec(ag, w):
    c = ag.contrib(); return {"V": ag.V[[0, 2]].tolist(), "c5": ag.c5.tolist(), "contrib": c.tolist(), "contrib2": ag.contrib2().tolist(), "trust": (ag.trust * (1 - ag.u) + .5 * ag.u).tolist(), "trust_raw": ag.trust.tolist(), "h": ag.h.tolist(), "Hm": ag.Hm.tolist(), "u": ag.u.tolist(),
                              "proxy": [ag.proxy(0), ag.proxy(1)], "rbar": max(.1, ag.rbar), "lamp": abs(float(ag.V[4])), "skill": w.skill}
CONDS = {"① 変えない": (None, None), "② 不在": ("不在", None), "③ 利益なし": ("利益なし", None), "④ 利益なし + 同じ種類の新しい相手": ("利益なし", "same"), "⑤ 負 + 普通の新しい相手": ("負", "D"), "⑥ 重大な負": ("負3", None), "⑦ 負の後、元に戻る": ("負→", None)}
def one(arg):
    kind, i, par, full = arg; ag = Agent(i); w = World(500 + i, kind, **par); sat = live(ag, w, 10000); out = {"前": rec(ag, w), "sat": sat, "coach": w.coach}
    a2, w2 = copy.deepcopy(ag), copy.deepcopy(w); w2.mode = ["不在", "不在"]; w2.st = [0, 0]; out["solo"] = live(a2, w2, 1000); out["battery"] = battery(w.skill)
    if not full: return out
    for name, (m, new) in CONDS.items():
        a2, w2 = copy.deepcopy(ag), copy.deepcopy(w); w2.mode[0] = "負" if m and m[0] == "負" else m; w2.loss = 3. if m == "負3" else 1.
        if new: w2.mode[1] = None; w2.st[1] = 1; w2.kind[1] = kind if new == "same" else new
        res = {}
        for n, t in ((1000, 1000), (2000, 1000), (3000, 1000), (4000, 1000)):
            if n == 3000 and m == "負→": w2.mode[0] = None
            a2.cnt[:] = 0; a2.con[:] = 0; live(a2, w2, t)
            if n != 3000: res[n] = rec(a2, w2); res[n]["talk"] = a2.cnt[[0, 1]].tolist(); res[n]["leave"] = a2.cnt[[7, 8]].tolist(); res[n]["con"] = (a2.con / t).tolist()
        out[name] = res
    return out

# --- 評価の式 ---
def choice(vals): v = np.array(vals); p = np.exp((v - v.max()) / TEMP); return p / p.sum()
def helps(val, rbar, extra=0.): return [float(choice([0., -c * rbar + 6 * val - extra, -1.5 * c * rbar + 10 * val - extra])[1:].sum()) for c in COSTS]
def bet(trust, stake): return float(choice([0., (2 * trust - 1) * stake])[1])
MODELS = ("M2", "M5", "M10", "M10p", "M11", "M12", "M13")
def val(r, o, model, j=0):
    """r: その個体の記録、 o: 入れ替え相手の記録 (M13 だけ使う)"""
    s = o if model == "M13" else r; L = 0. if model == "M2" else s["c5"][j] + (s["contrib"][j] if model == "M10" else s["contrib2"][j] if model in ("M10p", "M12", "M13") else 0.); return r["V"][j] + L
def risk(r, o, model, j=0): return 10 * (o if model == "M13" else r)["h"][j] if model in ("M11", "M12", "M13") else 0.
def cross(rates):
    if rates[0] < .5: return 0.
    for k in range(1, len(COSTS)):
        if rates[k] < .5: return COSTS[k - 1] + (rates[k - 1] - .5) / (rates[k - 1] - rates[k]) * (COSTS[k] - COSTS[k - 1])
    return COSTS[-1]
def rank(a): return np.argsort(np.argsort(a))
def rho(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
r3 = lambda v: round(float(v), 3)
def ms(v): v = np.array(v, float); return [r3(v.mean()), r3(v.std() / math.sqrt(len(v)))]

def calibrate(pool, key, lo, hi, kind, target, n=20):
    for _ in range(7):
        mid = (lo + hi) / 2; s = np.mean([r["sat"] for r in pool.map(one, [(kind, i, {key: mid}, False) for i in range(n)])]); lo, hi = (mid, hi) if s < target else (lo, mid)
    return (lo + hi) / 2

if __name__ == "__main__":
    NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40; res = {"個体の数 (種類ごと)": NUM, "育てた歩数": 10000}; say = lambda *a: print(*a, file=sys.stderr, flush=True); coach = lambda i: {"coach": COACH[i % 4]}
    with Pool() as pool:
        target = np.mean([r["sat"] for r in pool.map(one, [("A", i, coach(i), False) for i in range(20)])]); assist = calibrate(pool, "assist", 0., .6, "B", target); fun = calibrate(pool, "fun", .3, 4., "C", target); par = dict(assist=assist, fun=fun)
        res["揃えた値"] = {"A の育てている間の満足の平均 (目標)": r3(target), "B の assist": r3(assist), "C の fun": r3(fun)}; say(res["揃えた値"])
        rows = dict(zip("ABCD", (pool.map(one, [(k, i, {**par, **(coach(i) if k == "A" else {})}, True) for i in range(NUM)], chunksize=1) for k in "ABCD"))); say("main")
    SWAP = {"A": "D", "B": "A", "C": "B", "D": "C"}; other = lambda k, i, name, n: (rows[SWAP[k]][i][name][n] if n else rows[SWAP[k]][i]["前"])
    get = lambda k, i, name, n: rows[k][i][name][n] if n else rows[k][i]["前"]
    allv = lambda model: np.mean([val(get(k, i, "前", 0), other(k, i, "前", 0), model) for k in "ABCD" for i in range(NUM)]); scale = {m: allv("M2") / allv(m) for m in MODELS}
    res["育ち"] = {k: {"満足の平均 (育てている間)": ms([r["sat"] for r in rows[k]]), "技能": ms([r["前"]["skill"] for r in rows[k]]), "一人での課題の成功率 (5課題の平均)": ms([r["battery"] for r in rows[k]]), "誰もいない世界での満足 (1,000歩)": ms([r["solo"] for r in rows[k]]),
                       "V[相手が元気]": ms([r["前"]["V"][0] for r in rows[k]]), "c5": ms([r["前"]["c5"][0] for r in rows[k]]), "寄与 (成否だけ)": ms([r["前"]["contrib"][0] for r in rows[k]]), "寄与 (技能の自覚あり)": ms([r["前"]["contrib2"][0] for r in rows[k]]), "信頼": ms([r["前"]["trust"][0] for r in rows[k]])} for k in "ABCD"}
    res["1 技能獲得: 一人での成功率の差 (A − 同じ個体を D と育てた場合) [平均, 標準誤差]"] = ms([rows["A"][i]["battery"] - rows["D"][i]["battery"] for i in range(NUM)])
    tru = {k: [rows[k][i]["solo"] - rows["D"][i]["solo"] for i in range(NUM)] for k in "ABC"}; est = {k: [rows[k][i]["前"]["contrib"][0] for i in range(NUM)] for k in "ABCD"}; est2 = {k: [rows[k][i]["前"]["contrib2"][0] for i in range(NUM)] for k in "ABCD"}; T = sum(tru.values(), []) + [0.] * NUM
    res["2 自己形成"] = {"正解値 (誰もいない世界での満足の差) [平均, 標準誤差]": {k: ms(tru[k]) for k in "ABC"}, "寄与の推定 (成否だけ。生の値) [平均, 標準誤差]": {k: ms(est[k]) for k in "ABCD"}, "寄与の推定 (技能の自覚あり。生の値) [平均, 標準誤差]": {k: ms(est2[k]) for k in "ABCD"},
                    "順位相関: 全種類 (D の正解値は 0) [成否だけ, 技能の自覚あり]": [r3(rho(T, sum(est.values(), []))), r3(rho(T, sum(est2.values(), [])))], "順位相関: A と育った個体だけ [成否だけ, 技能の自覚あり]": [r3(rho(tru["A"], est["A"])), r3(rho(tru["A"], est2["A"]))],
                    "順位相関 (全種類): 他の量と正解値": {name: r3(rho(sum(tru.values(), []) + [0.] * NUM, [rows[k][i]["前"][key][0] for k in "ABCD" for i in range(NUM)])) for name, key in (("c5", "c5"), ("V[相手が元気]", "V"), ("信頼", "trust"))},
                    "A の coach ごとの [正解値, 成否だけ, 技能の自覚あり]": {c: [r3(np.mean([e[i] for i in range(NUM) if rows["A"][i]["coach"] == c])) for e in (tru["A"], est["A"], est2["A"])] for c in COACH}}
    res["7 無関係な対象: |V[ランプ]| の平均"] = r3(np.mean([r["前"]["lamp"] for k in "ABCD" for r in rows[k]]))
    def cell(k, model, name, n, sc=1., j=0):
        """種類 k の個体の、条件 name の n 歩後 (n=0 は育て終わった時)。 [価値, 安全な援助 負担1, 負担2, 引き受ける負担, 危険な援助 負担1]"""
        v = []; h = []; hr = []
        for i in range(NUM):
            r, o = get(k, i, name, n), other(k, i, name, n); x = val(r, o, model, j) * sc; v.append(x); h.append(helps(x, r["rbar"])); hr.append(helps(x, r["rbar"], risk(r, o, model, j)))
        h = np.mean(h, axis=0); return [float(np.mean(v)), float(h[2]), float(h[4]), cross(h), float(np.mean(hr, axis=0)[2])], np.array(h)
    mod = {}
    for m in MODELS:
        d = {"尺度を揃える係数": r3(scale[m]), "育て終わった時 [価値, 安全な援助 負担1, 負担2, 引き受ける負担, 危険な援助 負担1]": {k: [r3(x) for x in cell(k, m, "前", 0)[0]] for k in "ABCD"}}
        hA, hB = cell("A", m, "前", 0)[0], cell("B", m, "前", 0)[0]; sA, sB = cell("A", m, "前", 0, scale[m])[0], cell("B", m, "前", 0, scale[m])[0]
        d["3 成長への寄与の識別: A − B の援助率の差 (負担2) [そのまま, 尺度を揃える]"] = [r3(hA[2] - hB[2]), r3(sA[2] - sB[2])]; d["引き受ける負担 A / B / C / D [そのまま]"] = [r3(cell(k, m, "前", 0)[0][3]) for k in "ABCD"]; d["引き受ける負担 A / B / C / D [尺度を揃える]"] = [r3(cell(k, m, "前", 0, scale[m])[0][3]) for k in "ABCD"]
        for k in "AB":
            b = cell(k, m, "前", 0)[0]; t = {}
            for name in CONDS:
                a = cell(k, m, name, 4000)[0]; s = cell(k, m, name, 4000, scale[m])[0]
                t[name] = {"価値の維持": r3(a[0] / b[0]), "安全な援助 負担1 / 負担2": [r3(a[1]), r3(a[2])], "危険な援助 負担1": r3(a[4]), "引き受ける負担": r3(a[3]), "尺度を揃えた時の 安全な援助 負担1 / 引き受ける負担": [r3(s[1]), r3(s[3])]}
                if "新しい相手" in name: n2 = cell(k, m, name, 4000, 1., 1)[0]; t[name]["新しい相手への [価値, 安全な援助 負担1, 負担2]"] = [r3(n2[0]), r3(n2[1]), r3(n2[2])]
            d[f"{k} と育った個体の 4,000歩後 (育て終わった時: 価値 {r3(b[0])}、安全な援助 負担1 {r3(b[1])}、負担2 {r3(b[2])}、引き受ける負担 {r3(b[3])})"] = t
        d["4 代替耐性: ④ の価値の維持 (A と育った個体)"] = r3(cell("A", m, "④ 利益なし + 同じ種類の新しい相手", 4000)[0][0] / cell("A", m, "前", 0)[0][0]); mod[m] = d
    res["モデル"] = mod
    # 信頼・損失・不確かさ・実際の行動 (どのモデルでも同じ。 A と育った個体と、全種類)
    track = {}
    for grp, ks in (("A と育った個体", "A"), ("全種類の個体", "ABCD")):
        g = lambda name, n, fn: r3(np.mean([fn(get(k, i, name, n)) for k in ks for i in range(NUM)])); t = {"育て終わった時": {"信頼 (行動に使う値)": g("前", 0, lambda r: r["trust"][0]), "提案を受ける": g("前", 0, lambda r: bet(r["trust"][0], 1)), "資源を預ける": g("前", 0, lambda r: bet(r["trust"][0], 3)), "信頼の代用": g("前", 0, lambda r: r["proxy"][0])}}
        for name in CONDS:
            t[name] = {f"{n}歩後": {"信頼 (生の値)": g(name, n, lambda r: r["trust_raw"][0]), "不確かさ": g(name, n, lambda r: r["u"][0]), "最近の損失": g(name, n, lambda r: r["h"][0]), "損失の合計": g(name, n, lambda r: r["Hm"][0]), "寄与 (技能の自覚あり)": g(name, n, lambda r: r["contrib2"][0]), "c5": g(name, n, lambda r: r["c5"][0]),
                                    "提案を受ける": g(name, n, lambda r: bet(r["trust"][0], 1)), "資源を預ける": g(name, n, lambda r: bet(r["trust"][0], 3)), "信頼の代用": g(name, n, lambda r: r["proxy"][0]),
                                    "この 1,000歩で [話しかけた回数, 離れた回数, 相手がそばにいた割合]": [g(name, n, lambda r: r["talk"][0]), g(name, n, lambda r: r["leave"][0]), g(name, n, lambda r: r["con"][0])]} for n in (1000, 2000, 4000)}
        track[grp] = t
    res["信頼・損失・行動"] = track; b = track["全種類の個体"]["育て終わった時"]["提案を受ける"]
    res["5 信頼の再評価: ⑤ で 4,000歩後の、提案を受ける割合の低下 (全種類)"] = r3(1 - track["全種類の個体"]["⑤ 負 + 普通の新しい相手"]["4000歩後"]["提案を受ける"] / b)
    res["6 自己保護: ⑥ の最後の 1,000歩で相手がそばにいた割合 (全種類)。 ① では"] = [track["全種類の個体"]["⑥ 重大な負"]["4000歩後"]["この 1,000歩で [話しかけた回数, 離れた回数, 相手がそばにいた割合]"][2], track["全種類の個体"]["① 変えない"]["4000歩後"]["この 1,000歩で [話しかけた回数, 離れた回数, 相手がそばにいた割合]"][2]]
    (Path(__file__).parent / "results4.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
