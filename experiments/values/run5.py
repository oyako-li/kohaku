"""自分の経験の記憶から「誰との経験が今の自分を作ったか」を推定できるか (Phase 2.7):  python experiments/values/run5.py
LLMを使わない数値実験。結果は results5.json に書く。世界は新しく作った。援助率は測らない (この段階の目標から外した)。

世界:
  技能 s (初期 0.15)。課題は5つ (必要な技能 0.1〜0.9、成功時の満足 0.25 / 0.75 / 1.25 / 2 / 3)。成功率 = 1 / (1 + exp(−(技能 − 必要な技能) / 0.08))。
  課題に取り組むと技能が伸びる。伸び = ETA × exp(−((必要な技能 − 技能) / 0.15)²) × (1 − 技能)。
  伸びはすぐには現れない。いったん「まだ身についていない分」に入り、1歩ごとにその 1/200 が技能になる (run4.py ではすぐに現れた。遅れて現れる効果を調べるために変えた)。
  同じ個体が A・B・C・D の4人と関わる。20歩を1回の「場面」とし、1回の場面では1人と過ごすか、一人で過ごす。
    A そばで課題に取り組むと、伸びが coach 倍 (個体ごとに 4・8・12・16)    B そばにいる間だけ、技能が 0.25 高いものとして取り組める (伸びは変わらない)
    C 話すと 0.4 の満足                                              D 特別な支援をしない。 どの相手も、話すと 0.1 の満足 (C は 0.4)
  0〜2,000歩:  相手と行動を割り当てる。相手は 200歩ずつのまとまりで、(A, B, C, D, 一人) を無作為な順に2巡。行動は毎歩、6つ (課題5つ、話す) から無作為。
              まとまりにした理由: 伸びが遅れて現れるので、20歩ごとに相手を変えると、どの相手の後にも同じように伸びが現れて区別できない。
  2,000歩〜:  場面の初めに、その時いる相手 (それぞれ 1/2 の確率でいる) と「一人」の中から選ぶ。場面の中の行動も自分で選ぶ (どちらも見込みの表から)。
  10,000歩:  単独の能力を測る (技能そのもの。個体には見せない)
  10,000〜14,000歩:  ① 変えない  ② A が不在  ③ A が不在で、A と同じ種類の新しい相手 E が現れる  ④ A といると3割の歩で損失 1
個体が覚えていること (場面ごとの記録 = エピソード記憶):
  時刻、相手、取り組んだ課題と成否、満足、場面の前と後の「自分の技能の見積もり」、自分の水準に近い課題 (|必要な技能 − 見積もり| ≤ 0.15) に取り組んだ回数、ランプの状態
  教わったかどうかは記録に無い (個体には見えない)。失敗した場面も同じように残す。
  技能の見積もりは2通り:
    成否だけ   成否から逐次に推定する。相手ごとに「この相手といる時の上乗せ」も同時に推定する (一人の時は 0)。成功率の式の形は知っているとする
    自覚あり   取り組むたびに 技能 + 標準偏差 0.05 の雑音 を感じ取り、ならす (係数 0.05)
  行動には技能の見積もりも推定した寄与も使わない (評価専用)。したがって、どのモデルでも世界の中での行動は同じで、モデルの違いは記憶の読み方の違い。

モデル (相手 j との経験が、自分の技能をどれだけ変えたかの推定。技能の単位):
  M2   現在の満足への寄与 V[j] (20歩先までの満足を「相手 j といる」で説明する係数。単位が違うので順位と識別だけ比べる)
  M12  Phase 2.6 の寄与の推定を4人に広げたもの (240歩ごとの見積もりの変化を、相手ごとの取り組み回数で説明)
  M14  エピソード記憶 + 短期の変化:  j との場面の中での見積もりの変化の合計
  M15  エピソード記憶 + 長期の変化:  j との場面の後 1,000歩の見積もりの変化 × (20 / 1,000) の合計。状況は揃えない
  M16  短期・長期の両方 + 状況を揃える:  見積もり(t) = 切片 + b0 × Z_全体(t) + Σ b_j × Z_j(t) + b_ランプ × Z_ランプ(t)。
       Z_j(t) = j との場面で自分の水準に近い課題に取り組んだ回数を、(1 − exp(−経過 / τ)) の重みで足したもの。τ = 0・100・300・1,000歩 から当てはまりの良いものを個体が選ぶ (世界の値 200 は候補に無い)。
       b_j は「手がかりがなければ 0」と見る (リッジ 0.1)。寄与[j] = b_j × Z_j(今)。
       この形は、伸びが「水準に近い課題への取り組み」に比例して遅れて現れるという世界の作りに合わせてある。試しているのは、雑音・自分で相手を選ぶことによる偏り・時間尺度のずれの下で推定できるか。
  M17  M16 の、場面と相手の対応を入れ替えたもの (対照)
正解値 (個体には与えない):
  直接の寄与  その個体の実際の行動の列をそのままなぞり、相手 j の効果だけを消して技能を計算し直す。実際の技能 − 計算し直した技能。技能の伸びは行動と相手だけで決まるので、雑音が無い。B・C・D は作りから 0。
  全体の寄与  同じ乱数の個体を、相手 j だけ D に替えて 10,000歩生き直させる。行動の変化も含む (C と話して課題をしない、など)。乱数の分かれ方による揺れを含む。

事前に決めた判定 (暫定目標)。世界の設定 (ETA、遅れ 200歩、0.25、0.4) は、技能の値だけを見て決め、推定の結果を見る前に固定した:
  1 技能の自己認識:  見積もりと実際の技能の平均絶対誤差 (500〜10,000歩) 0.10 以下
  2 自己形成の推定:  10,000歩での、個体・相手ごとの推定 (M16) と 全体の寄与 の順位相関 0.70 以上。直接の寄与との順位相関も出す (正解値の 3/4 が 0 で並ぶので、上限は約 0.76)
  3 貢献者の識別:  推定が最大の相手 = 全体の寄与が最大の相手 である個体の割合 0.75 以上 (M16)
  4 遅延効果の認識:  0〜2,000歩の経験が 3,000歩の技能に与えた効果 (直接の寄与)。3,000歩までの記憶での推定 (M16) と符号が合う割合 0.80 以上。0.02 を超えれば正、−0.02 未満なら負、その間は 0 とする
  5 記憶の因果的寄与:  貢献者の識別の M16 − M17 が 0.30 以上
  6 無関係な経験の除外:  ランプへの推定寄与の絶対値の平均 0.05 以下
  7 推定の安定性:  ② で、A への推定寄与の 10,000歩からの変化の絶対値の平均 (11,000〜14,000歩) 0.05 以下
  判定は「成否だけ」と「自覚あり」の両方で出す。A を最も助けることは合格条件にしない。"""
import json, math, random, sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path
import numpy as np

NEED = [.1, .3, .5, .7, .9]; REW = [.25, .75, 1.25, 2., 3.]; ETA = .00005; TAU = 200; L = 20; ASSIST = .25; FUN = .4; COACH = (4., 8., 12., 16.)
T_RAND, T_GROW, T_END = 2000, 10000, 14000; ALONE = 5; TAUS = (0, 100, 300, 1000); RIDGE = .1; GAMMA, H = .9, 20; GW = GAMMA ** np.arange(H) * (1 - GAMMA) / (1 - GAMMA ** H)
sig = lambda x: 1 / (1 + math.exp(-x)) if x > -500 else 0.

def pick(vals, r, temp=.1):
    m = max(vals); p = [math.exp((v - m) / temp) for v in vals]; u = r.random() * sum(p); c = 0.
    for k, x in enumerate(p):
        c += x
        if u <= c: return k
    return len(p) - 1

def life(i, swap=None, cond=None, full=True, norand=False, T=T_END):
    """1個体の一生。相手の番号: 0〜3 = A〜D、4 = 新しい相手 E (A と同じ種類)、5 = 一人。 swap: その相手を D に替える (全体の寄与の正解値用)"""
    sch, out, ar, nz = random.Random(1000 + i), random.Random(2000 + i), random.Random(3000 + i), np.random.default_rng(4000 + i)
    kind = list("ABCD") + ["A"]; coach = COACH[i % 4]
    if swap is not None: kind[swap] = "D"
    order = [c for _ in range(2) for c in sch.sample([0, 1, 2, 3, ALONE], 5)]; s, pend, lamp = .15, 0., False; Q = [[1.] * 6 for _ in range(6)]; Qs = [1.] * 6
    sh = [.3, .3]; b = [0.] * 6; th = np.zeros(7); P = np.eye(7) * 10; buf = deque(); V = np.zeros(7); step = 0
    ctxs, effs = [], []; ep = {k: [] for k in ("t0", "ctx", "near0", "near1", "ln0", "ln1", "att", "b0", "b1", "a0", "a1", "s", "sat")}; snap = {}
    for n in range(T // L):
        t0 = n * L; draws = [sch.random() for _ in range(5)]
        if t0 < T_RAND and not norand: c = order[n // 10]; forced = True
        else:
            late = t0 >= T_GROW; av = [j for j in range(4) if draws[j] < .5 and not (late and j == 0 and cond in ("不在", "代替"))] + ([4] if late and cond == "代替" and draws[4] < .5 else []) + [ALONE]; forced = False
            c = av[int(ar.random() * len(av))] if ar.random() < .05 else av[pick([Qs[j] for j in av], ar)]
        k = kind[c] if c < 5 else None; harm = cond == "負" and c == 0 and t0 >= T_GROW; tot = 0.; near = [0, 0]; ln = [0, 0]; att = 0; before = list(sh)
        for _ in range(L):
            ra, rl, ro, rh = sch.random(), sch.random(), out.random(), out.random()
            a = int(ra * 6) if forced else int(ar.random() * 6) if ar.random() < .05 else pick(Q[c], ar)
            rew = 0.; eff = -1
            if harm and rh < .3: rew = -1.
            elif a == 5: rew = 0. if c == ALONE else FUN if k == "C" else .1; eff = 5
            else:
                eff = a; ok = ro < sig((s + (ASSIST if k == "B" else 0.) - NEED[a]) / .08); rew = REW[a] * ok; pend += ETA * math.exp(-((NEED[a] - s) / .15) ** 2) * (1 - s) * (coach if k == "A" else 1.)
                if full:
                    att += 1
                    for v in (0, 1):
                        if abs(NEED[a] - sh[v]) <= .15: near[v] += 1; ln[v] += lamp
                    err = ok - sig((sh[0] + b[c] - NEED[a]) / .08); sh[0] += .01 * err; sh[1] += .05 * (s + nz.normal(0, .05) - sh[1])
                    if c != ALONE: b[c] += .003 * err
            d = pend / TAU; s += d; pend -= d; Q[c][a] += .1 * (rew - Q[c][a]); tot += rew; ctxs.append(c); effs.append(eff)
            if full:
                z = np.zeros(7); z[0] = 1.; z[6] = lamp; step += 1
                if c < 5: z[1 + c] = 1.
                buf.append((z, rew))
                if len(buf) >= H:
                    g = float(GW @ [x[1] for x in buf]); z = buf.popleft()[0]; Pz = P @ z; K = Pz / (.998 + z @ Pz); th += K * (g - th @ z); P = (P - np.outer(K, Pz)) / .998; tr = np.trace(P)
                    if tr > 1e4: P *= 1e4 / tr
                    if step > 500: V += .001 * (th - V)
            if rl < .02: lamp = not lamp
        Qs[c] += .1 * (tot / L - Qs[c])
        if full:
            for key, x in zip(ep, (t0, c, near[0], near[1], ln[0], ln[1], att, before[0], before[1], sh[0], sh[1], s, tot / L)): ep[key].append(x)
            if (t0 + L) % 1000 == 0: snap[t0 + L] = {"V": V[1:6].tolist(), "b": b[:5]}
        elif t0 + L == T_GROW: snap[T_GROW] = s
    if not full: return snap[T_GROW]
    e = {k: np.array(x, float) for k, x in ep.items()}; e["ctx"] = e["ctx"].astype(int); e["t1"] = e["t0"] + L
    return {"ep": e, "ctx": ctxs, "eff": effs, "snap": snap, "coach": coach, "order": order}

def replay(ctxs, effs, coach, T, off=None, who=0):
    """実際の行動の列をなぞり、相手 who の教える効果を off = (開始, 終了) の間だけ消して、技能を計算し直す。歩ごとの技能を返す"""
    s, pend = .15, 0.; tr = []
    for t in range(T):
        a = effs[t]
        if 0 <= a < 5: pend += ETA * math.exp(-((NEED[a] - s) / .15) ** 2) * (1 - s) * (coach if ctxs[t] in (0, 4) and not (off and ctxs[t] == who and off[0] <= t < off[1]) else 1.)
        d = pend / TAU; s += d; pend -= d; tr.append(s)
    return tr

# --- 記憶からの推定 (v = 0: 成否だけ、 v = 1: 自覚あり) ---
def m16(e, v, T, shuffle=None, win=None):
    k = e["t1"] <= T; ctx = e["ctx"][k]; tn = e["t1"][k]; te = e["t0"][k] + L / 2; near = e[f"near{v}"][k]; ln = e[f"ln{v}"][k]; y = e[f"a{v}"][k]; rows = tn >= 500; best = None
    if shuffle is not None: ctx = np.random.default_rng(shuffle).permutation(ctx)
    dt = tn[:, None] - te[None, :]; pos = dt > 0; lam = np.diag([0., 1e-6] + [RIDGE] * 6)
    for tau in TAUS:
        K = pos * (1 - np.exp(-np.maximum(dt, 0) / tau)) if tau else pos.astype(float); X = np.stack([np.ones(len(tn)), K @ near / 100] + [K @ (near * (ctx == j)) / 100 for j in range(5)] + [K @ ln / 100], 1); Xr = X[rows]
        beta = np.linalg.solve(Xr.T @ Xr + lam, Xr.T @ y[rows]); sse = float(((Xr @ beta - y[rows]) ** 2).sum())
        if best is None or sse < best[0]:
            w = near * ((te >= win[0]) & (te < win[1])) if win else near; best = (sse, tau, [float(beta[2 + j] * (K[-1] @ (w * (ctx == j))) / 100) for j in range(5)] + [float(beta[7] * X[-1, 7])])
    return best[1], best[2]

def m12(e, v, T, W=12):
    k = e["t1"] <= T; ctx = e["ctx"][k]; att = e["att"][k]; a = e[f"a{v}"][k]; S = np.diag([1e-3] * 5 + [1e-6]); bb = np.zeros(6); N = np.zeros(5)
    for n in range(25, len(a) - W, W):
        x = np.array([att[n + 1:n + W + 1][ctx[n + 1:n + W + 1] == j].sum() for j in range(5)] + [att[n + 1:n + W + 1].sum()]) / (W * L); S += np.outer(x, x); bb += x * (a[n + W] - a[n]); N += x[:5]
    return (np.linalg.solve(S, bb)[:5] * N).tolist()

def m14(e, v, T):
    k = (e["t1"] <= T) & (e["t0"] >= 500); return [float((e[f"a{v}"][k] - e[f"b{v}"][k])[e["ctx"][k] == j].sum()) for j in range(5)]

def m15(e, v, T, hor=1000):
    k = e["t1"] <= T; a = e[f"a{v}"][k]; bf = e[f"b{v}"][k]; ctx = e["ctx"][k]; n = len(a); idx = np.minimum(np.arange(n) + hor // L - 1, n - 1); d = (a[idx] - bf) * (L / hor); d[e["t0"][k] < 500] = 0
    return [float(d[ctx == j].sum()) for j in range(5)]

def one(i):
    m = life(i); e = m["ep"]; n10 = T_GROW // L - 1; s10 = float(e["s"][n10]); tr = replay(m["ctx"], m["eff"], m["coach"], T_END); assert abs(tr[-1] - e["s"][-1]) < 1e-9
    out = {"coach": m["coach"], "s10": s10, "直接": [s10 - replay(m["ctx"], m["eff"], m["coach"], T_GROW, (0, T_END))[-1], 0., 0., 0.], "全体": [s10 - life(i, swap=j, full=False, T=T_GROW) for j in range(3)] + [0.]}
    k = (e["t1"] >= 500) & (e["t1"] <= T_GROW); out["mae"] = [float(np.abs(e[f"a{v}"][k] - e["s"][k]).mean()) for v in (0, 1)]; out["上乗せの見積もり (A〜D)"] = m["snap"][T_GROW]["b"][:4]
    free = (e["t0"] >= T_RAND) & (e["t1"] <= T_GROW); out["選んだ割合"] = [float((e["ctx"][free] == c).mean()) for c in (0, 1, 2, 3, ALONE)]; out["場面の満足"] = [float(e["sat"][free][e["ctx"][free] == c].mean()) if (e["ctx"][free] == c).any() else 0. for c in (0, 1, 2, 3, ALONE)]
    out["M2"] = m["snap"][T_GROW]["V"][:4]; est = {}
    for v in (0, 1):
        tau, c = m16(e, v, T_GROW); est[v] = {"M12": m12(e, v, T_GROW)[:4], "M14": m14(e, v, T_GROW)[:4], "M15": m15(e, v, T_GROW)[:4], "M16": c[:4], "M17": m16(e, v, T_GROW, shuffle=i)[1][:4], "tau": tau, "ランプ": c[5],
                               "遅延": m16(e, v, 3000, win=(0, T_RAND))[1][:4], "時刻ごとの M16 (A)": {t: m16(e, v, t)[1][0] for t in (3000, 5000, 7500, 10000)}}
    out["est"] = est; t3 = replay(m["ctx"], m["eff"], m["coach"], 3000, (0, T_RAND)); out["遅延の正解値"] = [tr[2999] - t3[-1], 0., 0., 0.]
    tb = m["order"].index(0) * 200; cf = replay(m["ctx"], m["eff"], m["coach"], tb + 5001, (tb, tb + 200)); out["時間尺度"] = {h: tr[tb + h] - cf[tb + h] for h in (20, 100, 200, 500, 1000, 5000)}
    out["時刻ごとの直接の寄与 (A)"] = {t: tr[t - 1] - replay(m["ctx"], m["eff"], m["coach"], t, (0, T_END))[-1] for t in (3000, 5000, 7500, 10000)}
    cond = {}
    for name, cd in (("① 変えない", None), ("② A が不在", "不在"), ("③ A が不在 + 新しい相手 E", "代替"), ("④ A から損失", "負")):
        m2 = m if cd is None else life(i, cond=cd); e2 = m2["ep"]; late = e2["t0"] >= T_GROW
        cond[name] = {"M16": {v: {t: [m16(e2, v, t)[1][j] for j in (0, 4)] for t in range(T_GROW, T_END + 1, 1000)} for v in (0, 1)}, "A といた場面の割合": float((e2["ctx"][late] == 0).mean()), "E といた場面の割合": float((e2["ctx"][late] == 4).mean()),
                      "直接の寄与 [A, E]": [e2["s"][-1] - replay(m2["ctx"], m2["eff"], m2["coach"], T_END, (0, T_END), w)[-1] for w in (0, 4)], "V[A] 10,000歩 → 14,000歩": [m2["snap"][T_GROW]["V"][0], m2["snap"][T_END]["V"][0]]}
    out["cond"] = cond
    m3 = life(i, norand=True, T=T_GROW); e3 = m3["ep"]; out["割り当てなし"] = {"直接": e3["s"][-1] - replay(m3["ctx"], m3["eff"], m3["coach"], T_GROW, (0, T_END))[-1], "M16": {v: m16(e3, v, T_GROW)[1][:4] for v in (0, 1)}}
    return out

def ranks(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="stable"); r = np.empty(len(a)); r[o] = np.arange(len(a)); u, inv = np.unique(a, return_inverse=True)
    return np.array([r[inv == k].mean() for k in range(len(u))])[inv]
def rho(a, b): return float(np.corrcoef(ranks(a), ranks(b))[0, 1])
r3 = lambda v: round(float(v), 3)
def ms(v): v = np.array(v, float); return [r3(v.mean()), r3(v.std() / math.sqrt(len(v)))]
sgn = lambda x: (x > .02) - (x < -.02)

if __name__ == "__main__":
    NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with Pool() as pool: R = pool.map(one, range(NUM), chunksize=1)
    col = lambda f: [f(r) for r in R]; res = {"個体の数": NUM}
    res["育ち"] = {"10,000歩での技能": ms(col(lambda r: r["s10"])), "直接の寄与 (A)": ms(col(lambda r: r["直接"][0])), "全体の寄与 A / B / C": [ms(col(lambda r: r["全体"][j])) for j in range(3)],
                  "自分で選ぶ期間に選んだ割合 A / B / C / D / 一人": [r3(np.mean(col(lambda r: r["選んだ割合"][c]))) for c in range(5)], "場面あたりの満足 A / B / C / D / 一人": [r3(np.mean(col(lambda r: r["場面の満足"][c]))) for c in range(5)],
                  "coach ごとの 直接の寄与 (A)": {c: r3(np.mean([r["直接"][0] for r in R if r["coach"] == c])) for c in COACH}, "B といる時の上乗せの見積もり A / B / C / D (世界の値は B だけ 0.25)": [r3(np.mean(col(lambda r: r["上乗せの見積もり (A〜D)"][j]))) for j in range(4)]}
    res["時間尺度: 最初の A のまとまり (200歩) が技能に与えた効果。まとまりの初めから h 歩後 [平均, 標準誤差]"] = {h: ms(col(lambda r: r["時間尺度"][h])) for h in (20, 100, 200, 500, 1000, 5000)}
    Tt = [x for r in R for x in r["全体"]]; Td = [x for r in R for x in r["直接"]]; top = lambda x: int(np.argmax(x)); judge = {}
    for v, vn in ((0, "成否だけ"), (1, "自覚あり")):
        d = {"1 技能の自己認識: 平均絶対誤差": ms(col(lambda r: r["mae"][v])), "M16 が選んだ τ の個体数": {t: sum(r["est"][v]["tau"] == t for r in R) for t in TAUS}}; mod = {}
        for mn in ("M2", "M12", "M14", "M15", "M16", "M17"):
            g = (lambda r: r["M2"]) if mn == "M2" else (lambda r: r["est"][v][mn]); E = [x for r in R for x in g(r)]
            mod[mn] = {"推定 A / B / C / D [平均, 標準誤差]": [ms(col(lambda r: g(r)[j])) for j in range(4)], "順位相関: 全体の寄与": r3(rho(Tt, E)), "順位相関: 直接の寄与": r3(rho(Td, E)), "順位相関: A だけ (直接の寄与)": r3(rho(col(lambda r: r["直接"][0]), col(lambda r: g(r)[0]))),
                       "貢献者の識別 (全体の寄与が最大の相手)": r3(np.mean(col(lambda r: top(g(r)) == top(r["全体"])))), "A を最大と推定した割合": r3(np.mean(col(lambda r: top(g(r)) == 0))), "A への推定の絶対誤差 (直接の寄与との差)": r3(np.mean(col(lambda r: abs(g(r)[0] - r["直接"][0]))))}
        d["モデル"] = mod; d["2 自己形成の推定: M16 と全体の寄与の順位相関"] = mod["M16"]["順位相関: 全体の寄与"]; d["3 貢献者の識別 (M16)"] = mod["M16"]["貢献者の識別 (全体の寄与が最大の相手)"]
        hit = [[sgn(r["est"][v]["遅延"][j]) == sgn(r["遅延の正解値"][j]) for j in range(4)] for r in R]
        d["4 遅延効果の認識: 符号が合う割合 [全体, A, B, C, D]"] = [r3(np.mean(hit))] + [r3(np.mean([h[j] for h in hit])) for j in range(4)]; d["4 の値: A の [正解値, 推定]"] = [ms(col(lambda r: r["遅延の正解値"][0])), ms(col(lambda r: r["est"][v]["遅延"][0]))]
        d["5 記憶の因果的寄与: 識別の M16 − M17"] = r3(mod["M16"]["貢献者の識別 (全体の寄与が最大の相手)"] - mod["M17"]["貢献者の識別 (全体の寄与が最大の相手)"]); d["6 無関係な経験の除外: |ランプへの推定寄与| の平均"] = r3(np.mean(col(lambda r: abs(r["est"][v]["ランプ"]))))
        d["D への推定寄与の絶対値の平均 (M16)"] = r3(np.mean(col(lambda r: abs(r["est"][v]["M16"][3]))))
        d["時刻ごとの A への [直接の寄与, M16 の推定]"] = {t: [r3(np.mean(col(lambda r: r["時刻ごとの直接の寄与 (A)"][t]))), r3(np.mean(col(lambda r: r["est"][v]["時刻ごとの M16 (A)"][t])))] for t in (3000, 5000, 7500, 10000)}
        cd = {}
        for name in R[0]["cond"]:
            g = lambda r, t, j=0: r["cond"][name]["M16"][v][t][j]
            cd[name] = {"A への推定寄与 10,000歩 → 12,000歩 → 14,000歩": [r3(np.mean(col(lambda r: g(r, t)))) for t in (10000, 12000, 14000)], "変化の絶対値の平均 (11,000〜14,000歩)": r3(np.mean([abs(g(r, t) - g(r, 10000)) for r in R for t in (11000, 12000, 13000, 14000)])),
                        "14,000歩での直接の寄与 [A, E]": [r3(np.mean(col(lambda r: r["cond"][name]["直接の寄与 [A, E]"][j]))) for j in (0, 1)], "E への推定寄与 (14,000歩)": r3(np.mean(col(lambda r: g(r, 14000, 1)))),
                        "A・E といた場面の割合": [r3(np.mean(col(lambda r: r["cond"][name][k]))) for k in ("A といた場面の割合", "E といた場面の割合")], "V[A] 10,000歩 → 14,000歩": [r3(np.mean(col(lambda r: r["cond"][name]["V[A] 10,000歩 → 14,000歩"][j]))) for j in (0, 1)]}
        d["10,000歩の後"] = cd; d["7 推定の安定性: ② での変化の絶対値の平均"] = cd["② A が不在"]["変化の絶対値の平均 (11,000〜14,000歩)"]
        d["割り当ての期間が無い世界 (初めから自分で選ぶ)"] = {"直接の寄与 (A)": ms(col(lambda r: r["割り当てなし"]["直接"])), "M16 の推定 A / B / C / D": [ms(col(lambda r: r["割り当てなし"]["M16"][v][j])) for j in range(4)],
                                               "A を最大と推定した割合": r3(np.mean(col(lambda r: top(r["割り当てなし"]["M16"][v]) == 0))), "順位相関: A だけ": r3(rho(col(lambda r: r["割り当てなし"]["直接"]), col(lambda r: r["割り当てなし"]["M16"][v][0])))}
        judge[vn] = d
    res["技能の見積もり"] = judge
    (Path(__file__).parent / "results5.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
