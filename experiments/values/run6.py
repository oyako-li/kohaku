"""自己形成の原因の推定と「分からない」の認識 (Phase 2.7b):  python experiments/values/run6.py
LLMを使わない数値実験。結果は results6.json に書く。世界と個体の行動は run5.py と同じ (同じ乱数なら同じ一生)。変えたのは記憶の読み方だけ。

技能の観測 (行動には使わない):
  S0 成否のみ (run5.py の「成否だけ」と同じ逐次推定)    S1 誤差の大きい自己観測 (取り組むたびに 技能 + 標準偏差 0.15 の雑音。係数 0.05 でならす)
  S2 誤差の小さい自己観測 (標準偏差 0.05。run5.py の「自覚あり」)    S3 正確な技能値 (推定器の上限を見るためだけに使う)
推定する対象 (14):  相手 A・B・C・D と、無関係な対象 10種。無関係な対象の「経験」= その対象が点いている時に、水準に近い課題に取り組んだ回数。
  無関係な対象:  0 常時点灯  1 周期 400歩  2 周期 2,000歩  3 無作為 (毎歩 0.02 で切り替わる)  4 無作為 (0.002)  5 無作為 (毎歩 独立に 1/2)
               6 最初の 2,000歩だけ点灯  7 最初の A のまとまりと重なって点灯 (その 100歩前から 100歩後まで)  8 5,000歩以降だけ点灯  9 無作為 (0.0005)
モデル (どれも、対象ごとに「水準に近い取り組み 100回あたりの効果」と、その標準偏差を出す。寄与 = 効果 × その対象との取り組みのうち、もう技能になった分):
  M16  技能の見積もりの水準を、積み上がった経験で説明 (run5.py と同じ。標準偏差は当てはめの残りから出した単純な値)
  M18  技能の見積もりの変化量 (100歩ごと) を、同じ 100歩の経験で説明。遅れは考えない
  M19  変化量 + 遅れ:  100歩ごとの変化量を、「その 100歩の間に技能になった分」で説明。遅れ τ は 0・100・300・1,000歩から当てはまりで選ぶ。窓を 20〜1,000歩に変えた結果も出す
  M20  エピソード単位の類似経験比較:  記憶を 200歩ごとに区切り、その対象との取り組みが半分以上の区切りを取り出す。開始時の技能の見積もり・時期・取り組みの回数 (その区切りと、後の 500歩) が近く、
       後の 500歩にその対象との取り組みが無い区切りを 3つ探し、500歩後の技能の伸びの差を、取り組み 1回あたりに直す。標準偏差は区切りの間のばらつきから。比べる区切りが 2つ未満なら「分からない」(標準偏差 無限大)
  M21  状態空間モデル:  隠れた状態 = (技能、まだ身についていない分、対象ごとの効果、S0 では相手ごとの上乗せ)。場面ごとに予測し、観測 (S0: 成否そのもの、S1〜S3: その場面の自己観測の平均) で更新する (拡張カルマンフィルタ)。
       効果の事前の見方は 0 ± 0.05。τ は予測の当たり方で選ぶ。標準偏差は事後の分散から。観測の雑音の大きさは、場面の中のばらつきから個体が見積もる
  M22  最良モデルの、場面と相手の対応を入れ替えたもの。最良モデル = M18〜M21 のうち、S2 で貢献者の識別が最大のもの (同じなら全対象の誤差が小さいもの)。この規則は結果を見る前に決めた
  式の形 (水準に近い取り組みに比例し、遅れて現れる) は run5.py と同じく世界の作りに合わせてある。
判断:  推定 − 1.96 × 標準偏差 > 0 なら「正の寄与を支持」、推定 + 1.96 × 標準偏差 < 0 なら「負の寄与を支持」、どちらでもなければ「分からない」
正解値:  直接の寄与 (行動の列をなぞり、その相手の効果だけ消す。B・C・D と無関係な対象は 0) と、全体の寄与 (相手を D に替えて生き直す)。別々に採点する。
  モデルが推定しているのは直接の寄与 (その相手との取り組みが技能に与えた効果)。相手がいることで行動が変わる効果は、どのモデルの式にも入っていない。
未学習の遅延時間:  世界の遅れを 50歩、800歩に変えた一生 (どちらも τ の候補に無い)
行動の予測 (世界には影響させない):  10,000歩以降の、A がいる場面で、「効果の推定が最大の相手を選ぶ」規則なら誰を選ぶか。実際の選択、不確かさを使う規則 (正の寄与を支持した相手だけ)、正解値を使う規則と比べる

事前に決めた判定 (暫定目標)。既存の 7基準は run5.py と同じ定義 (6 は無関係な対象 10種の平均)。最良モデルで判定し、他のモデルの値も出す:
  1 技能の自己認識 0.10 以下    2 全体の寄与との順位相関 0.70 以上    3 貢献者の識別 0.75 以上    4 遅延効果の符号の一致 0.80 以上
  5 識別の 最良 − M22 が 0.30 以上    6 無関係な対象への推定寄与の絶対値 0.05 以下    7 A が不在の間の推定の変化 0.05 以下
  8 誤帰属率:  無関係な対象に「正の寄与を支持」と判断した割合 0.05 以下          9 不確かさの較正:  95%区間に正解値が入る割合 0.90〜0.98 (相手 A〜D。直接の寄与と全体の寄与を別々に)
  10 寄与の推定誤差:  全対象 (14) の推定と直接の寄与の平均絶対誤差 0.05 以下     11 時間的な汎化:  遅れ 50歩・800歩の世界での貢献者の識別 (A を最大と推定) 0.70 以上 (両方)
  12 負の対照:  無関係な対象 10種のそれぞれで、誤帰属 0.05 以下
  貢献者の識別では、推定の最大が 0 以下か同点の時は「識別できていない」と数える (最初の実行では同点を A と数えていた: results6_v1_同点をAと数えた.json)。
  主実験は S2。S0・S1 は比較、S3 は上限。"""
import json, math, random, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from run5 import NEED, REW, ETA, L, ASSIST, FUN, COACH, T_RAND, T_GROW, T_END, ALONE, TAUS, RIDGE, sig, pick, ranks, rho, r3, ms, sgn

SD = (None, .15, .05, 0.); SN = ("S0 成否のみ", "S1 誤差の大きい自己観測", "S2 誤差の小さい自己観測", "S3 正確な技能値"); NT = 15; PART = [0, 1, 2, 3]; OBJ = list(range(5, 15)); TG = PART + OBJ
ON = ("常時点灯", "周期 400歩", "周期 2,000歩", "無作為 0.02", "無作為 0.002", "無作為 毎歩", "最初の 2,000歩", "最初の A のまとまりと重なる", "5,000歩以降", "無作為 0.0005")

def life(i, tau=200, swap=None, cond=None, T=T_END, light=False):
    """run5.life と同じ一生 (乱数の使い方も同じ)。歩ごとの (相手, 行動, 成否, 技能) を残す"""
    sch, out, ar = random.Random(1000 + i), random.Random(2000 + i), random.Random(3000 + i); kind = list("ABCD") + ["A"]; coach = COACH[i % 4]
    if swap is not None: kind[swap] = "D"
    order = [c for _ in range(2) for c in sch.sample([0, 1, 2, 3, ALONE], 5)]; s, pend = .15, 0.; Q = [[1.] * 6 for _ in range(6)]; Qs = [1.] * 6; ctxs, effs, oks, sk, ses = [], [], [], [], []
    for n in range(T // L):
        t0 = n * L; draws = [sch.random() for _ in range(5)]
        if t0 < T_RAND: c = order[n // 10]; forced = True; av = None
        else:
            late = t0 >= T_GROW; av = [j for j in range(4) if draws[j] < .5 and not (late and j == 0 and cond in ("不在", "代替"))] + ([4] if late and cond == "代替" and draws[4] < .5 else []) + [ALONE]; forced = False
            c = av[int(ar.random() * len(av))] if ar.random() < .05 else av[pick([Qs[j] for j in av], ar)]
        k = kind[c] if c < 5 else None; harm = cond == "負" and c == 0 and t0 >= T_GROW; tot = 0.; ses.append((t0, av, c))
        for _ in range(L):
            ra, rl, ro, rh = sch.random(), sch.random(), out.random(), out.random(); a = int(ra * 6) if forced else int(ar.random() * 6) if ar.random() < .05 else pick(Q[c], ar); rew = 0.; eff = -1; ok = False
            if harm and rh < .3: rew = -1.
            elif a == 5: rew = 0. if c == ALONE else FUN if k == "C" else .1; eff = 5
            else: eff = a; ok = ro < sig((s + (ASSIST if k == "B" else 0.) - NEED[a]) / .08); rew = REW[a] * ok; pend += ETA * math.exp(-((NEED[a] - s) / .15) ** 2) * (1 - s) * (coach if k == "A" else 1.)
            d = pend / tau; s += d; pend -= d; Q[c][a] += .1 * (rew - Q[c][a]); tot += rew
            if not light: ctxs.append(c); effs.append(eff); oks.append(ok); sk.append(s)
        Qs[c] += .1 * (tot / L - Qs[c])
    return s if light else {"ctx": ctxs, "eff": effs, "ok": oks, "sk": sk, "ses": ses, "coach": coach, "order": order, "tau": tau}

def replay(m, T, who=0):
    """実際の行動の列をなぞり、相手 who (0 = A、4 = E) の教える効果を消して技能を計算し直す"""
    s, pend = .15, 0.; ctx, eff, coach, tau = m["ctx"], m["eff"], m["coach"], m["tau"]
    for t in range(T):
        a = eff[t]
        if 0 <= a < 5: pend += ETA * math.exp(-((NEED[a] - s) / .15) ** 2) * (1 - s) * (coach if ctx[t] in (0, 4) and ctx[t] != who else 1.)
        d = pend / tau; s += d; pend -= d
    return s

def objects(i, order, T=T_END):
    r = np.random.default_rng(5000 + i); t = np.arange(T); on = np.zeros((T, 10)); tb = order.index(0) * 200; tog = lambda p: (np.cumsum(r.random(T) < p) + (r.random() < .5)) % 2
    on[:, 0] = 1; on[:, 1] = (t // 200) % 2; on[:, 2] = (t // 1000) % 2; on[:, 3] = tog(.02); on[:, 4] = tog(.002); on[:, 5] = r.random(T) < .5; on[:, 6] = t < 2000; on[:, 7] = (t >= tb - 100) & (t < tb + 300); on[:, 8] = t >= 5000; on[:, 9] = tog(.0005)
    return on

def prep(m, i, T):
    """一生の記録から、観測条件ごとのエピソード記憶 (場面ごとの記録) を作る"""
    rng = np.random.default_rng(4000 + i); ne = T // L; on = objects(i, m["order"]); ctx, eff, okl, sk = m["ctx"], m["eff"], m["ok"], m["sk"]; sh = [.3] * 4; b = [0.] * 6
    E = [{"near": np.zeros(ne), "irr": np.zeros((ne, 10)), "a": np.zeros(ne), "om": np.zeros(ne), "on": np.zeros(ne), "sq": np.zeros(ne), "att": [[] for _ in range(ne)]} for _ in range(4)]
    for t in range(T):
        a = eff[t]; ep = t // L; s = sk[t - 1] if t else .15; sh[3] = s
        if 0 <= a < 5:
            c = ctx[t]; nd = NEED[a]; z = rng.normal()
            for v in range(4):
                d = E[v]
                if abs(nd - sh[v]) <= .15: d["near"][ep] += 1; d["irr"][ep] += on[t]
                if v == 0:
                    err = okl[t] - sig((sh[0] + b[c] - nd) / .08); sh[0] += .01 * err; d["att"][ep].append((nd, okl[t], c))
                    if c != ALONE: b[c] += .003 * err
                else:
                    o = s + SD[v] * z; d["om"][ep] += o; d["on"][ep] += 1; d["sq"][ep] += o * o
                    if v < 3: sh[v] += .05 * (o - sh[v])
        if t % L == L - 1:
            sh[3] = sk[t]
            for v in range(4): E[v]["a"][ep] = sh[v]
    cx = np.array([ctx[n * L] for n in range(ne)]); se = np.array([sk[n * L + L - 1] for n in range(ne)])
    for v in range(4):
        d = E[v]; d["ctx"] = cx; d["s"] = se; n = d["on"]; k = n > 1; d["om"] = np.where(n > 0, d["om"] / np.maximum(n, 1), 0.); d["sig2"] = float((d["sq"][k] - n[k] * d["om"][k] ** 2).sum() / max(1., (n[k] - 1).sum())) if v else 0.; d["v"] = v; d["b"] = b[:5]
    return E

# --- 推定器。どれも (τ, 効果[15], 標準偏差[15]) を返す。対象の番号: 0〜3 = A〜D、4 = E、5〜14 = 無関係な対象 ---
def design(e, T, tau, ctx=None):
    ne = int(T // L); ctx = e["ctx"][:ne] if ctx is None else ctx[:ne]; near = e["near"][:ne]; te = np.arange(ne) * L + L / 2; tn = (np.arange(ne) + 1.) * L; dt = tn[:, None] - te[None, :]; pos = dt > 0
    K = pos * (1 - np.exp(-np.maximum(dt, 0) / tau)) if tau else pos.astype(float); U = np.column_stack([near] + [near * (ctx == j) for j in range(5)] + [e["irr"][:ne]]) / 100
    return K @ U, U, K, tn

def contrib(e, fit, T, win=None, ctx=None):
    """寄与 = 効果 × (その対象との取り組みのうち、時刻 T までに技能になった分)。 win: その期間の経験だけを数える"""
    tau, beta, sd = fit; Z, U, K, tn = design(e, T, tau, ctx); w = U[:, 1:] * (((tn - L / 2 >= win[0]) & (tn - L / 2 < win[1]))[:, None] if win else 1.); z = K[-1] @ w
    return beta * z, np.where(z > 0, sd * z, 0.)

def m16(e, T, ctx=None):
    best = None; y = e["a"][:int(T // L)]; lam = np.diag([0., 1e-6] + [RIDGE] * NT)
    for tau in TAUS:
        Z, U, K, tn = design(e, T, tau, ctx); rows = tn >= 500; X = np.column_stack([np.ones(len(tn)), Z])[rows]; A = np.linalg.inv(X.T @ X + lam); beta = A @ X.T @ y[rows]; sse = float(((X @ beta - y[rows]) ** 2).sum())
        if best is None or sse < best[0]: best = (sse, tau, beta[2:], np.sqrt(sse / max(1, rows.sum() - 17) * np.diag(A)[2:]))
    return best[1:]

def m19(e, T, W=100, taus=TAUS, ctx=None):
    best = None; ne = int(T // L); idx = np.arange(25, ne + 1, W // L) - 1; y = np.diff(e["a"][:ne][idx]); lam = np.diag([1e-6] + [RIDGE] * NT)
    for tau in taus:
        X = np.diff(design(e, T, tau, ctx)[0][idx], axis=0); A = np.linalg.inv(X.T @ X + lam); beta = A @ X.T @ y; sse = float(((X @ beta - y) ** 2).sum())
        if best is None or sse < best[0]: best = (sse, tau, beta[1:], np.sqrt(sse / max(1, len(y) - 16) * np.diag(A)[1:]))
    return best[1:]

def m20(e, T, ctx=None, Wn=10, Hn=25):
    ne = int(T // L); ctx = e["ctx"][:ne] if ctx is None else ctx[:ne]; near = e["near"][:ne]; a = e["a"][:ne]; U = np.column_stack([near * (ctx == j) for j in range(5)] + [e["irr"][:ne]]); st = np.arange(20, ne - Hn + 1, Wn); beta = np.zeros(NT); sd = np.full(NT, np.inf)
    if len(st) < 4: return 0, beta, sd
    d = a[st + Hn - 1] - a[st - 1]; nw = np.array([near[x:x + Wn].sum() for x in st]); nh = np.array([near[x:x + Hn].sum() for x in st]); F = np.column_stack([a[st - 1], st * L / 1000., nw / 100, nh / 100]); F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    for k in range(NT):
        uw = np.array([U[x:x + Wn, k].sum() for x in st]); uh = np.array([U[x:x + Hn, k].sum() for x in st]); tr = np.where((uw >= .5 * nw) & (uw > 0))[0]; co = np.where(uh <= (0 if k < 5 else .1 * nh))[0]
        if len(tr) == 0 or len(co) == 0: continue
        df = np.array([(d[x] - d[co[np.argsort(((F[co] - F[x]) ** 2).sum(1))[:3]]].mean()) / uw[x] for x in tr]) * 100; beta[k] = df.mean()
        if len(df) >= 2: sd[k] = df.std(ddof=1) / math.sqrt(len(df))
    return 0, beta, sd

def m21(e, Ts, ctx=None):
    """拡張カルマンフィルタ。状態 = [技能, まだ身についていない分, 全体の効果, 対象ごとの効果 (15), (S0 だけ) 相手ごとの上乗せ (5)]。 {T: (τ, 効果, 標準偏差)} を返す"""
    v = e["v"]; ne = int(max(Ts) // L); ctx = e["ctx"][:ne] if ctx is None else ctx[:ne]; near = e["near"][:ne]; U = np.column_stack([near] + [near * (ctx == j) for j in range(5)] + [e["irr"][:ne]]) / 100; D = 18 + (5 if v == 0 else 0); res = {T: None for T in Ts}
    for tau in TAUS:
        al = 1 - math.exp(-L / tau) if tau else 1.; x = np.zeros(D); x[0] = .3; P = np.diag([.04, 4e-4] + [.0025] * 16 + ([.04] * 5 if v == 0 else [])); ll = 0.; F = np.eye(D); F[0, 1] = al; F[1, 1] = 1 - al
        for ep in range(ne):
            if v == 0:
                for nd, ok, c in e["att"][ep]:
                    h = min(.98, max(.02, sig((x[0] + (x[18 + c] if c < 5 else 0.) - nd) / .08))); g = h * (1 - h) / .08; Hp = g * (P[0] + (P[18 + c] if c < 5 else 0.)); S = g * (Hp[0] + (Hp[18 + c] if c < 5 else 0.)) + h * (1 - h); Kg = Hp / S
                    x += Kg * (ok - h); P -= np.outer(Kg, Hp); ll += math.log(h if ok else 1 - h)
            elif e["on"][ep] > 0:
                S = P[0, 0] + e["sig2"] / e["on"][ep] + 1e-8; r = e["om"][ep] - x[0]; Kg = P[:, 0] / S; x += Kg * r; P -= np.outer(Kg, P[0]); ll -= .5 * (math.log(2 * math.pi * S) + r * r / S)
            F[0, 2:18] = al * U[ep]; F[1, 2:18] = (1 - al) * U[ep]; x = F @ x; P = F @ P @ F.T; P[0, 0] += 1e-8; T = (ep + 1) * L
            if T in res and (res[T] is None or ll > res[T][0]): res[T] = (ll, tau, x[3:18].copy(), np.sqrt(np.maximum(np.diag(P)[3:18], 0)))
    return {T: r[1:] for T, r in res.items()}

FITS = {"M16": m16, "M18": lambda e, T, ctx=None: m19(e, T, taus=(0,), ctx=ctx), "M19": m19, "M20": m20, "M21": lambda e, T, ctx=None: m21(e, [T], ctx)[T]}; NEW = ("M18", "M19", "M20", "M21")
pk = lambda cs: [[float(x) if np.isfinite(x) else 1e9 for x in a] for a in cs]

def one(i):
    m = life(i); E = prep(m, i, T_END); s10 = m["sk"][T_GROW - 1]; dA = s10 - replay(m, T_GROW); out = {"coach": m["coach"], "直接": [dA, 0., 0., 0.], "全体": [s10 - life(i, swap=j, T=T_GROW, light=True) for j in range(3)] + [0.]}
    out["遅延の正解値"] = [m["sk"][2999] - (lambda mm: replay(mm, 3000, -1))({**m, "ctx": [c if t >= T_RAND else (ALONE if c == 0 else c) for t, c in enumerate(m["ctx"][:3000])]}), 0., 0., 0.]
    lat = [(av, c) for t0, av, c in m["ses"] if t0 >= T_GROW and 0 in av]; out["実際に A を選んだ割合 (A がいる場面)"] = float(np.mean([c == 0 for av, c in lat])); perm = np.random.default_rng(i).permutation(E[0]["ctx"][:T_GROW // L]); V = {}
    for v in range(4):
        e = E[v]; k = (np.arange(len(e["a"])) + 1) * L; k = (k >= 500) & (k <= T_GROW); d = {"mae": float(np.abs(e["a"][k] - e["s"][k]).mean()), "sig2": e["sig2"]}; kf = m21(e, [3000, T_GROW])
        for mn, f in FITS.items():
            fit = kf[T_GROW] if mn == "M21" else f(e, T_GROW); c, sd = contrib(e, fit, T_GROW); f3 = kf[3000] if mn == "M21" else f(e, 3000); d[mn] = {"c": pk([c])[0], "sd": pk([sd])[0], "tau": fit[0], "beta": pk([fit[1]])[0], "bsd": pk([fit[2]])[0], "遅延": pk([contrib(e, f3, 3000, win=(0, T_RAND))[0][:4]])[0]}
            if mn in NEW: d[mn]["入れ替え"] = pk([contrib(e, f(e, T_GROW, ctx=perm), T_GROW, ctx=perm)[0][:4]])[0]
        d["M19 の窓"] = {W: pk([contrib(e, m19(e, T_GROW, W=W), T_GROW)[0][:4]])[0] for W in (20, 100, 200, 500, 1000)}
        # 行動の予測: A がいる場面で、効果の推定が最大の相手を選ぶ規則なら誰を選ぶか (一人 = 0)
        for mn in FITS:
            b, s = np.array(d[mn]["beta"]), np.array(d[mn]["bsd"]); pt = []; un = []
            for av, c in lat:
                p = [j for j in av if j < 4]; j = max(p, key=lambda j: b[j]); pt.append(j if b[j] > 0 else ALONE); q = [j for j in p if b[j] - 1.96 * s[j] > 0]; un.append(max(q, key=lambda j: b[j]) if q else ALONE)
            d[mn]["行動"] = [float(np.mean([x == 0 for x in pt])), float(np.mean([x in (1, 2, 3) for x in pt])), float(np.mean([x == 0 for x in un])), float(np.mean([x in (1, 2, 3) for x in un]))]
        V[v] = d
    out["V"] = V; cond = {}
    for name, cd in (("① 変えない", None), ("② A が不在", "不在"), ("③ A が不在 + 新しい相手 E", "代替"), ("④ A から損失", "負")):
        m2 = m if cd is None else life(i, cond=cd); E2 = E if cd is None else prep(m2, i, T_END); Ts = list(range(T_GROW, T_END + 1, 1000)); cc = {"直接 [A, E] (14,000歩)": [m2["sk"][-1] - replay(m2, T_END, w) for w in (0, 4)]}
        for v in range(4):
            kf = m21(E2[v], Ts); cc[v] = {mn: {T: [float(x) for x in np.array(pk([contrib(E2[v], kf[T] if mn == "M21" else f(E2[v], T), T)[0]])[0])[[0, 4]]] for T in Ts} for mn, f in FITS.items()}
            cc[v]["判断 (14,000歩) A"] = {mn: (lambda c, s: int(c[0] - 1.96 * s[0] > 0))(*contrib(E2[v], kf[T_END] if mn == "M21" else f(E2[v], T_END), T_END)) for mn, f in FITS.items()}
        cond[name] = cc
    out["cond"] = cond; gen = {}
    for tw in (50, 800):
        m3 = life(i, tau=tw, T=T_GROW); E3 = prep(m3, i, T_GROW); gen[tw] = {"直接": m3["sk"][-1] - replay(m3, T_GROW), **{v: {mn: {"c": pk([contrib(E3[v], f(E3[v], T_GROW), T_GROW)[0][:4]])[0], "tau": f(E3[v], T_GROW)[0]} for mn, f in FITS.items()} for v in range(4)}}
    out["gen"] = gen; return out

if __name__ == "__main__":
    NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with Pool() as pool: R = pool.map(one, range(NUM), chunksize=1)
    col = lambda f: [f(r) for r in R]; top = lambda x: int(np.argmax(x)); topE = lambda x: (lambda a: int(np.argmax(a)) if a.max() > 0 and (a == a.max()).sum() == 1 else -1)(np.array(x)); mean = lambda f: r3(np.mean(col(f))); res = {"個体の数": NUM, "直接の寄与 (A)": ms(col(lambda r: r["直接"][0])), "全体の寄与 A / B / C": [ms(col(lambda r: r["全体"][j])) for j in range(3)]}
    Tt = [x for r in R for x in r["全体"]]; Td = [x for r in R for x in r["直接"]]; allres = {}
    for v in range(4):
        g = lambda r, mn: r["V"][v][mn]; ident = lambda mn, key="c": float(np.mean(col(lambda r: topE(g(r, mn)[key][:4]) == top(r["全体"])))); mae = lambda mn: float(np.mean([abs(g(r, mn)["c"][k] - (r["直接"][k] if k < 4 else 0.)) for r in R for k in TG]))
        best = max(NEW, key=lambda mn: (ident(mn), -mae(mn))); d = {"最良モデル (この観測条件で選んだ場合)": best, "1 技能の自己認識: 平均絶対誤差": mean(lambda r: r["V"][v]["mae"]), "個体が見積もった観測の雑音 (標準偏差)": mean(lambda r: math.sqrt(max(0, r["V"][v]["sig2"])))}; mod = {}
        for mn in FITS:
            c = lambda r, k: g(r, mn)["c"][k]; s = lambda r, k: g(r, mn)["sd"][k]; posj = lambda r, k: c(r, k) - 1.96 * s(r, k) > 0; cov = lambda r, k, t: abs(c(r, k) - t) <= 1.96 * s(r, k); E = [c(r, k) for r in R for k in PART]
            hit = [[sgn(g(r, mn)["遅延"][j]) == sgn(r["遅延の正解値"][j]) for j in range(4)] for r in R]; cd = R[0]["cond"]
            x = {"推定 A / B / C / D [平均, 標準誤差]": [ms(col(lambda r: c(r, k))) for k in PART], "標準偏差の平均 A / B / C / D": [r3(np.mean([min(s(r, k), 9.99) for r in R])) for k in PART], "選んだ τ の個体数": {t: sum(g(r, mn)["tau"] == t for r in R) for t in TAUS},
                 "2 順位相関: 全体の寄与": r3(rho(Tt, E)), "順位相関: 直接の寄与": r3(rho(Td, E)), "順位相関: A だけ (直接の寄与)": r3(rho(col(lambda r: r["直接"][0]), col(lambda r: c(r, 0)))), "3 貢献者の識別": r3(ident(mn)),
                 "4 遅延効果: 符号が合う割合 [全体, A]": [r3(np.mean(hit)), r3(np.mean([h[0] for h in hit]))], "6 無関係な対象への推定寄与の絶対値の平均": r3(np.mean([abs(c(r, k)) for r in R for k in OBJ])),
                 "7 推定の安定性: ② での変化の絶対値の平均": r3(np.mean([abs(r["cond"]["② A が不在"][v][mn][T][0] - r["cond"]["② A が不在"][v][mn][T_GROW][0]) for r in R for T in (11000, 12000, 13000, 14000)])),
                 "判断: A に「正の寄与を支持」": mean(lambda r: posj(r, 0)), "判断: B / C / D に「正の寄与を支持」": [mean(lambda r: posj(r, k)) for k in (1, 2, 3)], "8 誤帰属率 (無関係な対象 全体)": r3(np.mean([posj(r, k) for r in R for k in OBJ])),
                 "12 負の対照: 対象ごとの誤帰属": {ON[k - 5]: mean(lambda r: posj(r, k)) for k in OBJ}, "対象ごとの推定寄与の絶対値": {ON[k - 5]: mean(lambda r: abs(c(r, k))) for k in OBJ},
                 "9 較正: 95%区間に正解値が入る割合 [相手・直接, 相手・全体, A だけ・直接, 無関係な対象]": [r3(np.mean([cov(r, k, r["直接"][k]) for r in R for k in PART])), r3(np.mean([cov(r, k, r["全体"][k]) for r in R for k in PART])), mean(lambda r: cov(r, 0, r["直接"][0])), r3(np.mean([cov(r, k, 0.) for r in R for k in OBJ]))],
                 "「分からない」(標準偏差が無限大) の割合 [A, 相手全体]": [mean(lambda r: s(r, 0) > 1e8), r3(np.mean([s(r, k) > 1e8 for r in R for k in PART]))],
                 "10 寄与の推定誤差: 平均絶対誤差 [全対象・直接, 相手・直接, 相手・全体]": [r3(mae(mn)), r3(np.mean([abs(c(r, k) - r["直接"][k]) for r in R for k in PART])), r3(np.mean([abs(c(r, k) - r["全体"][k]) for r in R for k in PART]))],
                 "11 時間的な汎化: A を最大と推定した割合 [遅れ 50歩, 800歩]。選んだ τ の平均": [[r3(np.mean([topE(r["gen"][tw][v][mn]["c"]) == 0 for r in R])) for tw in (50, 800)], [r3(np.mean([r["gen"][tw][v][mn]["tau"] for r in R])) for tw in (50, 800)]],
                 "行動の予測 (A がいる場面): 推定が最大の相手を選ぶ規則 [A を選ぶ, B・C・D を選ぶ]、正の寄与を支持した相手だけ選ぶ規則 [A, B・C・D]": [[mean(lambda r: g(r, mn)["行動"][j]) for j in (0, 1)], [mean(lambda r: g(r, mn)["行動"][j]) for j in (2, 3)]],
                 "10,000歩の後: A への推定寄与 10,000 → 14,000歩、14,000歩で A に「正の寄与を支持」": {name: [[r3(np.mean([r["cond"][name][v][mn][T][0] for r in R])) for T in (T_GROW, T_END)], r3(np.mean([r["cond"][name][v]["判断 (14,000歩) A"][mn] for r in R]))] for name in cd},
                 "③ での E への推定寄与 (14,000歩)。直接の寄与は": [r3(np.mean([r["cond"]["③ A が不在 + 新しい相手 E"][v][mn][T_END][1] for r in R])), r3(np.mean([r["cond"]["③ A が不在 + 新しい相手 E"]["直接 [A, E] (14,000歩)"][1] for r in R]))]}
            if mn in NEW: x["識別: 対応を入れ替えた場合"] = r3(ident(mn, "入れ替え")); x["5 記憶の因果的寄与: 識別の差"] = r3(ident(mn) - ident(mn, "入れ替え"))
            if mn == "M19": x["窓ごとの 貢献者の識別 / A への推定の平均"] = {W: [r3(np.mean(col(lambda r: topE(r["V"][v]["M19 の窓"][W]) == top(r["全体"])))), r3(np.mean(col(lambda r: r["V"][v]["M19 の窓"][W][0])))] for W in (20, 100, 200, 500, 1000)}
            mod[mn] = x
        d["モデル"] = mod; allres[SN[v]] = d
    res["最良モデル (S2 で決める。M22 はこれの入れ替え)"] = allres[SN[2]]["最良モデル (この観測条件で選んだ場合)"]; res["実際に A を選んだ割合 (10,000歩以降、A がいる場面)"] = mean(lambda r: r["実際に A を選んだ割合 (A がいる場面)"]); res["観測条件"] = allres
    (Path(__file__).parent / "results6.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
