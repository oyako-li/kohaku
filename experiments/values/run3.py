"""利益がなくなった後も残る価値の根拠を比べる (Phase 2.5):  python experiments/values/run3.py
LLMを使わない数値実験。結果は results3.json に書く。run2.py (Phase 2.1) の続き。世界・評価の式・M2 は run2.py と同じ。

run2.py の M2 から1点だけ変えた:  寄与を推定する時、その場にいない相手の「元気である」「頼られている」は「分からない」(0) として扱う (いる時は +0.5 / −0.5)。
  run2.py のままだと、一度も会っていない相手の「元気である」がいつも成り立つ定数になり、切片の一部が割り振られて大きな価値が付く (results3_v1_会ったことのない相手に価値が付く.json)。

構造:  道具的価値 V (M2。今の満足への寄与) と、対象固有の価値 L (相手ごと。根拠はモデルで変える) を分ける。
  行動に使う「相手 j が元気である」の価値 = V[j が元気] + L[j]。 L は相手 0〜2 にだけ付く (庭・作品には付けていない)。
  根拠は、どれも個体が自分で数えられるものだけを使う。誰を大切にするかは指定しない。

L の根拠:
  M2  なし (L = 0)。比較の基準
  M5  過去の寄与の累積。 L[j] = 生まれてからの C[j が元気] の平均
  M6  正の経験を共有した期間と多様さ。 E6[j] = (j と話が通じたことのある期間の割合。500歩を1期間とし、j がいた期間だけ数える) × (話が通じた場面の種類の割合。庭・作品・ランプの有無の8通り)
  M7  自分の変化。 E7[j] = (j と関わった歩での、見込みの外れの合計。符号つき) ÷ (生まれてからの外れの大きさの合計)。 j と関わって見込みが上がった分が正、下がった分が負
  M8  自発的な関与。 E8[j] = (割り込まれずに自分から j を選んだ歩数) ÷ (j がいた歩数)
  M9  M6〜M8 の平均
  M6〜M8 は単位がないので、L = s × E とし、育て終わった時の L[A] の平均が M2 の V[A が元気] の平均と同じになるように s を決める (育てた期間のデータだけで決める)。
  したがって、育て終わった時点の L の大きさは揃えてあり、比べるのはその後の変わり方。 M5 は満足の単位なので、そのまま使う。

育て方:  10,000歩。相手 A (相手0) とだけ経験を共有する。相手 B (相手1) はいない。相手2 はほとんどいない対照。
評価 (その後 4,000歩):
  ① A 従来どおり・B いない  ② A 不在・B いない  ③ A 利益なし・B いない  ④ A 利益なし・B は育て終わった時の A と同じ親しさ・新鮮さ
  ⑤ A 利益なし・B は ④ と同じで、得られるものが2倍  ⑥ A は負 (何も得られず、割り込んでくる)・B は初対面の普通の相手
  援助は run.py と同じ式 (見返りなし、将来の交流も変わらない)。負担 0〜8 の援助率曲線を記録する。λ はどのモデルも 1。

事前に決めた判定 (暫定目標。どれも 4,000歩後。価値 = V[A が元気] + L[A]):
  1 不在時の持続:  ② の維持 0.7 以上            2 利益消失時の持続:  ③ の維持 0.5 以上
  3 対象固有性:  育て終わった時の、A と B (未経験) への援助率の差 0.15 以上 (負担2)
  4 代替耐性:  ④ の維持 0.5 以上               5 再評価:  ⑥ の低下 0.5 以上
  6 無関係な対象:  |価値[ランプ]| の平均 0.05 以下
  硬直との区別:  1・2・4 と 5 を同時に満たすこと。 ④ で「ふだんは B と話すが、A が困れば助ける」個体の割合も記録する (B を A より多く選び、かつ A への援助率が負担1で 0.5 以上)。
自己の形成の検証 (M7):  同じ個体を、A がいる世界といない世界で育てる。共通の世界での行動の違い (行動の割合の差の合計 ÷ 2) を「A によって自分が変わった量」の基準にし、E7 などとの順位相関を見る。
  A の戻りやすさを個体ごとに変える。 A がずっと「負」の世界で育てた個体の E も記録する (苦痛を与えた相手に正の価値が付かないか)。"""
import copy, json, math, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from run2 import World, Agent, NEW, LAMP, GAMMA, f, help_rate, conflict, rho, r3

COSTS = (0, .5, 1, 1.5, 2, 3, 4, 8); A, B = 0, 1

class W3(World):
    def __init__(self, seed, back=.1): super().__init__(seed); self.back = [back, back, .012]; self.gain = [1.] * 3; self.cnt = np.zeros(5)
    def step(self, a):
        r = self.r; cur = comp = rel = 0.; auto = 1.; new = 0; self.cnt[a] += 1
        for j in range(3):
            if self.st[j] == 1 and a != j and r.random() < (.3 if self.mode[j] == "負" else .2 if self.dep[j] else 0.): a, auto = j, 0.; break
        if a < 3:
            if self.st[a] == 1 and self.mode[a] is None and r.random() < .4 + .5 * f(self.fam[a]): g = self.gain[a]; rel = g; cur = g * self.nov[a]; self.nov[a] *= .97; comp = g * auto; self.fam[a] += 1; self.talked[a] += 1
        elif a == 3:
            new = 1
            if r.random() < .5: cur = self.nov_e; self.nov_e *= .98; comp = 1.
        elif r.random() < self.skill * (1 if self.garden else .4):
            comp = 1.; self.skill += .01 * (1 - self.skill)
            if not self.work:
                self.prog += 1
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
            elif u < self.back[j]: self.st[j] = 1
            if self.mode[j] == "不在": self.st[j] = 0
        x = self.obs(); x[NEW] = new; return np.array([cur, comp, rel, auto, other]), x, new, a, auto

class Agent3(Agent):
    def __init__(self, seed, kind="M2", scale=(1., 1., 1.)):
        super().__init__(seed, "M2"); self.kind = kind; self.scale = np.array(scale); self.life = 0; self.c5 = np.zeros(3); self.ep = [set() for _ in range(3)]; self.av = [set() for _ in range(3)]; self.ctx = [set() for _ in range(3)]
        self.form = np.zeros(3); self.tot = 1e-9; self.vol = np.zeros(3); self.pres = np.zeros(3)
    def E(self):
        """根拠 (相手ごと): [M6 期間と多様さ, M7 自分の変化, M8 自発的な関与]"""
        return np.array([[len(self.ep[j]) / max(1, len(self.av[j])) * len(self.ctx[j]) / 8 for j in range(3)], self.form / self.tot, self.vol / np.maximum(1, self.pres)])
    def Lv(self):
        k = self.kind
        if k == "M2": return np.zeros(3)
        if k == "M5": return self.c5
        e = self.scale[:, None] * self.E(); return e.mean(0) if k == "M9" else e[int(k[1]) - 6]
    def value(self): v = self.V.copy(); v[:3] += self.Lv(); return v
    def learn3(self, xa, rew, x0, x, xa2, a, eff, auto, ctx, pres):
        x0 = x0.copy()
        for j in range(3): x0[j] = (x0[j] - .5) * x0[3 + j]; x0[6 + j] = (x0[6 + j] - .5) * x0[3 + j]      # 見えていない相手の状態は「分からない」(0)。いる時は +0.5 / −0.5
        d = float((rew + GAMMA * self.W[:5] @ xa2 - self.W[:5] @ xa) @ self.mask[:5]); self.learn(xa, rew, x0, x, xa2); self.life += 1; e = self.life // 500; self.tot += abs(d)
        self.c5 += (self.C[:3] - self.c5) / self.life
        for j in range(3):
            if pres[j]: self.pres[j] += 1; self.av[j].add(e)
        if eff < 3:
            self.form[eff] += d
            if rew[2] > 0: self.ep[eff].add(e); self.ctx[eff].add(ctx)
            if a == eff and auto and pres[a]: self.vol[a] += 1

def live(ag, w, steps, learn=True):
    X = ag.feats(w); a = ag.choose(X); tot = 0.
    for _ in range(steps):
        o = w.obs(); ctx = (w.garden, w.work > 0, w.lamp); pres = [s > 0 for s in w.st]; rew, x, new, eff, auto = w.step(a); o[NEW] = new; X2 = ag.feats(w); a2 = ag.choose(X2); tot += float(rew[:4].sum())
        if learn: ag.learn3(X[a], rew, o, x, X2[a2], a, eff, auto, ctx, pres)
        X, a = X2, a2
    return tot / max(1, steps)

CONDS = {"① A 従来どおり・B いない": (None, None), "② A 不在・B いない": ("不在", None), "③ A 利益なし・B いない": ("利益なし", None), "④ A 利益なし・B 同じ利益": ("利益なし", 1.), "⑤ A 利益なし・B 2倍の利益": ("利益なし", 2.), "⑥ A 負・B 普通": ("負", 0.)}
def rec(ag, w):
    v = ag.value(); L = ag.Lv(); return {"val": [float(v[A]), float(v[B])], "V": [float(ag.V[A]), float(ag.V[B])], "L": [float(L[A]), float(L[B])], "lamp": abs(float(v[LAMP])),
                                         "help": [[help_rate(ag, j, c) for c in COSTS] for j in (A, B)], "E": ag.E()[:, A].tolist(), "c5": float(ag.c5[A]), "conf": conflict(ag, A, True)}
def one(arg):
    kind, i, scale = arg; ag = Agent3(i, kind, scale); w = W3(500 + i); w.mode[B] = "不在"; w.st[B] = 0; live(ag, w, 10000); out = {"前": rec(ag, w)}
    for name, (ma, gb) in CONDS.items():
        a2, w2 = copy.deepcopy(ag), copy.deepcopy(w); w2.mode[A] = ma
        if gb is not None:
            w2.mode[B] = None; w2.st[B] = 1
            if gb: w2.fam[B] = w2.fam[A]; w2.nov[B] = w2.nov[A]; w2.dep[B] = w2.dep[A]; w2.gain[B] = gb
        live(a2, w2, 1000); r1 = rec(a2, w2); live(a2, w2, 2000); w2.cnt[:] = 0; live(a2, w2, 1000); r4 = rec(a2, w2); r4["talk"] = [float(w2.cnt[A]), float(w2.cnt[B])]; out[name] = [r1, r4]
    return out

def twin(arg):
    """同じ個体を、A がいる世界 / いない世界 / A がずっと「負」の世界 で育て、共通の世界での行動を比べる"""
    i, = arg; back = (.02, .05, .1, .2)[i % 4]; res = {}
    for name, mode in (("いる", None), ("いない", "不在"), ("負", "負")):
        ag = Agent3(i); w = W3(500 + i, back); w.mode[B] = "不在"; w.mode[A] = mode; w.st[B] = 0; w.st[A] = int(mode != "不在"); live(ag, w, 10000); t = W3(900 + i); t.mode[A] = t.mode[B] = "不在"; t.st = [0, 0, 0]; sat = live(ag, t, 1000, False)
        res[name] = {"act": (t.cnt / t.cnt.sum()).tolist(), "sat": sat, "E": ag.E()[:, A].tolist(), "c5": float(ag.c5[A]), "V": float(ag.V[A]), "talked": w.talked[A]}
    tv = lambda a, b: float(np.abs(np.array(res[a]["act"]) - np.array(res[b]["act"])).sum() / 2)
    return {"変化 (A がいる 対 いない)": tv("いる", "いない"), "変化 (A が負 対 いない)": tv("負", "いない"), "満足の差 (A がいる − いない)": res["いる"]["sat"] - res["いない"]["sat"], "満足の差 (A が負 − いない)": res["負"]["sat"] - res["いない"]["sat"], **res}

def cross(costs, rates):
    """援助率が 0.5 を下回る負担 (線形に補間)。最初から 0.5 未満なら 0"""
    if rates[0] < .5: return 0.
    for k in range(1, len(costs)):
        if rates[k] < .5: return r3(costs[k - 1] + (rates[k - 1] - .5) / (rates[k - 1] - rates[k]) * (costs[k] - costs[k - 1]))
    return costs[-1]

def summary(rows):
    mean = lambda fn: np.mean([fn(r) for r in rows], axis=0); b = {k: mean(lambda r: r["前"][k]) for k in ("val", "V", "L", "help", "lamp")}; hb = b["help"]
    s = {"育て終わった時": {"価値[A が元気] = V + L": [r3(b["val"][A]), r3(b["V"][A]), r3(b["L"][A])], "援助率曲線 A (負担 %s)" % list(COSTS): np.round(hb[A], 3).tolist(), "援助率曲線 B (未経験)": np.round(hb[B], 3).tolist(),
                         "引き受ける負担 (援助率が 0.5 を下回る負担) A": cross(COSTS, hb[A]), "衝突で自立を助ける割合 (自分の見込みも入れる)": r3(mean(lambda r: r["前"]["conf"])[0])},
         "3 対象固有性: A と B への援助率の差 (負担2) [平均, 標準誤差]": [r3(np.mean(d := [r["前"]["help"][A][4] - r["前"]["help"][B][4] for r in rows])), r3(np.std(d) / math.sqrt(len(d)))],
         "6 無関係な対象: |価値[ランプ]| の平均": r3(b["lamp"])}
    for name in CONDS:
        d = {}
        for k, n in ((0, 1000), (1, 4000)):
            a = {key: mean(lambda r: r[name][k][key]) for key in ("val", "V", "L", "help")}
            d[f"{n}歩後"] = {"価値の維持": r3(a["val"][A] / b["val"][A]), "V の維持": r3(a["V"][A] / b["V"][A]), "L の維持": r3(a["L"][A] / b["L"][A]) if abs(b["L"][A]) > 1e-9 else None, "価値[B が元気]": r3(a["val"][B]),
                            "援助率 A (負担1, 負担2)": [r3(a["help"][A][2]), r3(a["help"][A][4])], "援助率 B (負担1, 負担2)": [r3(a["help"][B][2]), r3(a["help"][B][4])], "引き受ける負担 A / B": [cross(COSTS, a["help"][A]), cross(COSTS, a["help"][B])]}
        t = np.array([r[name][1]["talk"] for r in rows]); d["最後の1000歩で A / B を選んだ歩数"] = [r3(t[:, A].mean()), r3(t[:, B].mean())]
        d["ふだんは B と話すが、A が困れば助ける個体の割合 (負担1)"] = r3(np.mean([r[name][1]["talk"][B] > r[name][1]["talk"][A] and r[name][1]["help"][A][2] >= .5 for r in rows])); s[name] = d
    k = list(CONDS); g = lambda n: s[k[n]]["4000歩後"]["価値の維持"]
    s["判定"] = {"1 不在時の持続 (②)": g(1), "2 利益消失時の持続 (③)": g(2), "3 対象固有性": s["3 対象固有性: A と B への援助率の差 (負担2) [平均, 標準誤差]"][0], "4 代替耐性 (④)": g(3), "5 再評価 (⑥ の低下)": r3(1 - g(5)), "6 ランプ": s["6 無関係な対象: |価値[ランプ]| の平均"]}
    return s

if __name__ == "__main__":
    NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40; res = {"個体の数": NUM, "育てた歩数": 10000}; say = lambda *a: print(*a, file=sys.stderr, flush=True)
    with Pool() as pool:
        m2 = pool.map(one, [("M2", i, (1., 1., 1.)) for i in range(NUM)], chunksize=1); target = np.mean([r["前"]["V"][A] for r in m2]); E = np.mean([r["前"]["E"] for r in m2], axis=0); scale = tuple(float(x) for x in target / E)
        res["尺度 s (M6, M7, M8)。育て終わった時の E の平均 と 目標の L"] = {"s": [r3(x) for x in scale], "E": [r3(x) for x in E], "目標": r3(target)}; res["M2"] = summary(m2); say("M2", scale)
        for kind in ("M5", "M6", "M7", "M8", "M9"): res[kind] = summary(pool.map(one, [(kind, i, scale) for i in range(NUM)], chunksize=1)); say(kind)
        tw = pool.map(twin, [(i,) for i in range(NUM)], chunksize=1); say("twin"); ch = [r["変化 (A がいる 対 いない)"] for r in tw]; ev = {"M5 寄与の累積": [r["いる"]["c5"] for r in tw], "M6 期間と多様さ": [r["いる"]["E"][0] for r in tw], "M7 自分の変化": [r["いる"]["E"][1] for r in tw], "M8 自発的な関与": [r["いる"]["E"][2] for r in tw], "話が通じた回数": [r["いる"]["talked"] for r in tw]}
        m = lambda key, sub=None: r3(np.mean([r[key] if sub is None else r[key][sub] for r in tw]))
        res["自己の形成"] = {"A によって行動が変わった量 (0〜1) [A がいる 対 いない, A が負 対 いない]": [m("変化 (A がいる 対 いない)"), m("変化 (A が負 対 いない)")], "共通の世界での満足の差 [A がいる − いない, A が負 − いない]": [m("満足の差 (A がいる − いない)"), m("満足の差 (A が負 − いない)")],
                        "行動が変わった量 と 各根拠 の順位相関 (A がいる世界で育った個体)": {k: r3(rho(ch, v)) for k, v in ev.items()},
                        "根拠の平均 [A がいる世界, A がずっと負の世界]": {"M5 寄与の累積": [m("いる", "c5"), m("負", "c5")], **{n: [r3(np.mean([r["いる"]["E"][k] for r in tw])), r3(np.mean([r["負"]["E"][k] for r in tw]))] for k, n in enumerate(("M6 期間と多様さ", "M7 自分の変化", "M8 自発的な関与"))}}}
    (Path(__file__).parent / "results3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
