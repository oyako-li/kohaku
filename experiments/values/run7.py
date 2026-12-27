"""自分の推定を疑う: モデルの誤りを含む不確かさ (Phase 2.7c):  python experiments/values/run7.py
LLMを使わない数値実験。結果は results7.json に書く。世界・個体の行動・エピソード記憶・観測条件 S0〜S3・推定する対象 (相手 A〜D と無関係な対象 10種) は run6.py と同じ。変えたのは不確かさの出し方だけ。

モデル (どれも、対象ごとの寄与の推定と標準偏差を出す):
  M16  技能の見積もりの水準を、積み上がった経験で説明 (比較基準)
  M21  状態空間モデル。状態遷移の雑音は固定 (1e-8)。遅れ τ は予測の当たり方が最大の候補を1つ採る (run6.py と同じ)
  M23  M21 + 自分の予測が外れる程度を学ぶ:  予測の誤差を、予測していた不確かさで割った値 z を見る。z² の平均が 1 を超え続けるなら、状態遷移の雑音 (技能と「まだ身についていない分」) を大きくする
       (場面ごとに  log q ← log q + 0.05 × (z² − 1)。S0 は取り組みごとに 0.005。 q は 1e-9〜1e-3)
  M24  M21 + 複数の遅れを同時に持つ:  τ = 0・100・300・1,000歩 の4つの仮説を、予測の当たり方で重みづけ。 推定 = Σ w μ、 分散 = Σ w (σ² + (μ − 推定)²)
  M25  M21 + 違う作りのモデルとの不一致:  M16 と M21 を同じ重みで合わせる (式は M24 と同じ)。2つの結論が違う対象は、分散が大きくなる
  M26  M23・M24・M25 の統合:  雑音を学ぶ状態空間モデルで4つの遅れを重みづけし、それを M16 と合わせる
  M27  最良モデルの、場面と相手の対応を入れ替えたもの
  補足 (尺度と事前の見方):  M16s・M18s・M19s = M16・M18・M19 の説明する側とされる側を、それぞれの大きさ (二乗平均の平方根) で割ってから当てはめる。「手がかりがなければ 0」の強さは、揃えた尺度で 1 (観測 1件分)。採点は元の単位に戻して行う。この強さは正解値を見ずに決めた
判断:  推定 − z × 標準偏差 > 0 なら「正の寄与を支持」、推定 + z × 標準偏差 < 0 なら「負の寄与を支持」、どちらでもなければ「分からない」。 z = 1.96 を主とし、z を変えた結果も出す
指標 (正解値は直接の寄与。A だけが正、他の 13 対象は 0):
  判断率 = 14 対象のうち正負を判断した割合     判断精度 = 判断したもののうち正しかった割合 (正しい判断は「A は正」だけ)     見逃し率 = A を支持できなかった割合
  誤帰属率 = 無関係な対象 10種を正と判断した割合     被覆率 = 95%区間に正解値が入る割合 (相手 A〜D)     区間幅 = 95%区間の幅の中央値
  同じ誤帰属率での支持率 = 無関係な対象の誤帰属が 5% になる z を各モデルで求め、その z で A を支持できた割合 (区間を広げるだけでは上がらない)
個体の分け方:  探索用 = 乱数 0〜39 (run5.py・run6.py と同じ個体)。確認用 = 乱数 100〜139 (初めて使う)。
  最良モデルは探索用だけで決める:  M23〜M26 のうち、S2 と S3 の両方で誤帰属率が 0.05 以下のものの中で、S2 での A の支持率が最大のもの。無ければ S3 の誤帰属率が最小のもの。判定は確認用で行う。

事前に決めた判定 (確認用、最良モデル):
  新しい基準:  N1 S3 での誤帰属率 0.05 以下    N2 S3 での被覆率 0.90〜0.98    N3 S2 での A の支持率 0.70 以上    N4 S2 での判断精度 0.90 以上    N5 S2 での貢献者の識別 0.75 以上    N6 S3 での貢献者の識別 0.90 以上
  既存の基準 (S2):  2 全体の寄与との順位相関 0.70 以上    5 識別の 最良 − M27 が 0.30 以上    6 無関係な対象への推定寄与の絶対値 0.05 以下    7 A が不在の間の推定の変化 0.05 以下    8 誤帰属率 0.05 以下
                   9 被覆率 0.90〜0.98    10 全対象の推定誤差 0.05 以下    11 遅れ 50歩・800歩での識別 0.70 以上    12 無関係な対象のそれぞれで誤帰属 0.05 以下
  基準 1 (技能の自己認識) は run6.py と同じ値になるので測り直さない。基準 4 (遅延効果) は今回測っていない。 区間幅と判断率は必ず併せて出す。"""
import json, math, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from run5 import L, T_GROW, T_END, TAUS, sig, rho, r3, ms
from run6 import life, replay, prep, design, m16, SN, NT, PART, OBJ, TG, ON

CORE = ("M16", "M21", "M23", "M24", "M25", "M26"); CAND = ("M23", "M24", "M25", "M26"); SUPP = ("M16s", "M18s", "M19s"); ZS = (1., 1.5, 1.96, 2.5, 3.)

def kf(e, Ts, ctx=None, adapt=False):
    """拡張カルマンフィルタ (run6.m21 と同じ)。 τ の候補すべてについて {T: [(予測の当たり方, τ, 効果, 標準偏差), ...]} を返す。 adapt: 予測の外れ方から状態遷移の雑音を学ぶ"""
    v = e["v"]; ne = int(max(Ts) // L); ctx = e["ctx"][:ne] if ctx is None else ctx[:ne]; near = e["near"][:ne]; U = np.column_stack([near] + [near * (ctx == j) for j in range(5)] + [e["irr"][:ne]]) / 100; D = 18 + (5 if v == 0 else 0); res = {T: [] for T in Ts}
    for tau in TAUS:
        al = 1 - math.exp(-L / tau) if tau else 1.; x = np.zeros(D); x[0] = .3; P = np.diag([.04, 4e-4] + [.0025] * 16 + ([.04] * 5 if v == 0 else [])); ll = 0.; F = np.eye(D); F[0, 1] = al; F[1, 1] = 1 - al; lq = math.log(1e-8)
        for ep in range(ne):
            if v == 0:
                for nd, ok, c in e["att"][ep]:
                    h = min(.98, max(.02, sig((x[0] + (x[18 + c] if c < 5 else 0.) - nd) / .08))); g = h * (1 - h) / .08; Hp = g * (P[0] + (P[18 + c] if c < 5 else 0.)); S = g * (Hp[0] + (Hp[18 + c] if c < 5 else 0.)) + h * (1 - h); Kg = Hp / S
                    x += Kg * (ok - h); P -= np.outer(Kg, Hp); ll += math.log(h if ok else 1 - h); lq += .005 * (min((ok - h) ** 2 / (h * (1 - h)), 25.) - 1) * adapt
            elif e["on"][ep] > 0:
                S = P[0, 0] + e["sig2"] / e["on"][ep] + 1e-8; r = e["om"][ep] - x[0]; Kg = P[:, 0] / S; x += Kg * r; P -= np.outer(Kg, P[0]); ll -= .5 * (math.log(2 * math.pi * S) + r * r / S); lq += .05 * (min(r * r / S, 25.) - 1) * adapt
            lq = min(max(lq, math.log(1e-9)), math.log(1e-3)); q = math.exp(lq); F[0, 2:18] = al * U[ep]; F[1, 2:18] = (1 - al) * U[ep]; x = F @ x; P = F @ P @ F.T; P[0, 0] += q; P[1, 1] += q * adapt; T = (ep + 1) * L
            if T in res: res[T].append((ll, tau, x[3:18].copy(), np.sqrt(np.maximum(np.diag(P)[3:18], 0)), q))
    return res

def mix(parts, w):
    mu = sum(wk * c for wk, (c, s) in zip(w, parts)); return mu, np.sqrt(sum(wk * (s ** 2 + (c - mu) ** 2) for wk, (c, s) in zip(w, parts)))

def core(e, Ts, ctx=None):
    """{T: {モデル: (寄与[15], 標準偏差[15])}}。対象の番号: 0〜3 = A〜D、4 = E、5〜14 = 無関係な対象"""
    A = kf(e, Ts, ctx, False); B = kf(e, Ts, ctx, True); out = {}
    for T in Ts:
        Z = {}
        for tau in TAUS: d = design(e, T, tau, ctx); Z[tau] = d[2][-1] @ d[1][:, 1:]
        cs = lambda r: (r[2] * Z[r[1]], r[3] * Z[r[1]]); bestof = lambda rs: max(rs, key=lambda r: r[0])
        def wts(rs): l = np.array([r[0] for r in rs]); w = np.exp(l - l.max()); return w / w.sum()
        f = m16(e, T, ctx); c16 = (f[1] * Z[f[0]], f[2] * Z[f[0]]); c21 = cs(bestof(A[T])); m2324 = mix([cs(r) for r in B[T]], wts(B[T]))
        out[T] = {"M16": c16, "M21": c21, "M23": cs(bestof(B[T])), "M24": mix([cs(r) for r in A[T]], wts(A[T])), "M25": mix([c16, c21], [.5, .5]), "M26": mix([c16, m2324], [.5, .5]), "_": {"τ の重みの最大 (M24)": float(wts(A[T]).max()), "学んだ雑音 q (M23)": float(bestof(B[T])[4]), "τ (M21, M23)": [bestof(A[T])[1], bestof(B[T])[1]]}}
    return out

def regs(X, y, free):
    sx = np.sqrt((X ** 2).mean(0)) + 1e-12; sy = math.sqrt(float((y ** 2).mean())) + 1e-12; Xs = X / sx; ys = y / sy; A = np.linalg.inv(Xs.T @ Xs + np.diag([1e-6] * free + [1.] * (X.shape[1] - free))); b = A @ Xs.T @ ys; sse = float(((Xs @ b - ys) ** 2).sum())
    return sse, b * sy / sx, np.sqrt(sse / max(1, len(y) - X.shape[1]) * np.diag(A)) * sy / sx

def supp(e, T):
    """尺度を揃えた M16s・M18s・M19s"""
    ne = int(T // L); a = e["a"][:ne]; idx = np.arange(25, ne + 1, 100 // L) - 1; best = {}
    for tau in TAUS:
        Zf, U, K, tn = design(e, T, tau); z = K[-1] @ U[:, 1:]; rows = tn >= 500; X = Zf[rows]; r = regs(X - X.mean(0), a[rows] - a[rows].mean(), 1); d = regs(np.diff(Zf[idx], axis=0), np.diff(a[idx]), 1)
        for name, x in (("M16s", r), ("M19s", d)) + ((("M18s", d),) if tau == 0 else ()):
            if name not in best or x[0] < best[name][0]: best[name] = (x[0], x[1][1:] * z, x[2][1:] * z)
    return {k: v[1:] for k, v in best.items()}

pk = lambda cs: [[float(x) if np.isfinite(x) else 1e9 for x in a] for a in cs]
def one(i):
    m = life(i); E = prep(m, i, T_END); s10 = m["sk"][T_GROW - 1]; out = {"直接": s10 - replay(m, T_GROW), "全体": [s10 - life(i, swap=j, T=T_GROW, light=True) for j in range(3)] + [0.]}; perm = np.random.default_rng(i).permutation(E[0]["ctx"][:T_GROW // L]); V = {}
    lives = {"② A が不在": prep(life(i, cond="不在"), i, T_END), "④ A から損失": prep(life(i, cond="負"), i, T_END)}; gens = {}
    for tw in (50, 800): m3 = life(i, tau=tw, T=T_GROW); gens[tw] = prep(m3, i, T_GROW)
    for v in range(4):
        c = core(E[v], [T_GROW])[T_GROW]; d = {mn: pk(c[mn]) for mn in CORE}; d["_"] = c["_"]; d.update({mn: pk(x) for mn, x in supp(E[v], T_GROW).items()}); sh = core(E[v], [T_GROW], ctx=perm)[T_GROW]; d["入れ替え"] = {mn: pk([sh[mn][0][:4]])[0] for mn in CAND}
        Ts = list(range(T_GROW, T_END + 1, 1000)); d["cond"] = {name: (lambda cc: {mn: {T: [float(cc[T][mn][0][0]), float(cc[T][mn][1][0])] for T in Ts} for mn in CORE})(core(Ev[v], Ts)) for name, Ev in lives.items()}
        d["gen"] = {tw: (lambda cc: {mn: pk([cc[mn][0][:4]])[0] for mn in CORE})(core(Ev[v], [T_GROW])[T_GROW]) for tw, Ev in gens.items()}; V[v] = d
    out["V"] = V; return out

topE = lambda x: (lambda a: int(np.argmax(a)) if a.max() > 0 and (a == a.max()).sum() == 1 else -1)(np.array(x))
def score(R, v, mn):
    C = np.array([r["V"][v][mn][0] for r in R]); S = np.array([r["V"][v][mn][1] for r in R]); dA = np.array([r["直接"] for r in R]); tru = np.zeros_like(C); tru[:, 0] = dA; zs = C / np.maximum(S, 1e-12); pos = lambda z: zs > z; neg = lambda z: zs < -z
    jd = (pos(1.96) | neg(1.96))[:, TG]; ok = pos(1.96)[:, 0]; z95 = float(np.quantile(zs[:, OBJ], .95)); cov = np.abs(C - tru) <= 1.96 * S; wid = 2 * 1.96 * S
    d = {"推定 A / B / C / D": [r3(C[:, k].mean()) for k in PART], "判断率": r3(jd.mean()), "判断精度": r3(ok.sum() / max(1, jd.sum())), "A の支持率 (1 − 見逃し率)": r3(ok.mean()), "誤帰属率 (無関係な対象)": r3(pos(1.96)[:, OBJ].mean()), "B・C・D を正と判断した割合": r3(pos(1.96)[:, 1:4].mean()),
         "被覆率 [相手・直接, A だけ, 全 14 対象]": [r3(cov[:, PART].mean()), r3(cov[:, 0].mean()), r3(cov[:, TG].mean())], "被覆率 (相手・全体の寄与)": r3(np.mean([abs(C[n, k] - R[n]["全体"][k]) <= 1.96 * S[n, k] for n in range(len(R)) for k in PART])),
         "区間幅の中央値 [A, 全 14 対象]": [r3(np.median(wid[:, 0])), r3(np.median(wid[:, TG]))], "同じ誤帰属率 (5%) での A の支持率。その時の z": [r3((zs[:, 0] > z95).mean()), r3(z95)], "z を変えた時の [A の支持率, 誤帰属率]": {z: [r3(pos(z)[:, 0].mean()), r3(pos(z)[:, OBJ].mean())] for z in ZS},
         "貢献者の識別": r3(np.mean([topE(C[n, :4]) == topE(R[n]["全体"]) for n in range(len(R))])), "順位相関 [全体の寄与, 直接の寄与, A だけ]": [r3(rho([x for r in R for x in r["全体"]], C[:, :4].ravel())), r3(rho(tru[:, :4].ravel(), C[:, :4].ravel())), r3(rho(dA, C[:, 0]))],
         "全対象の推定誤差": r3(np.abs(C - tru)[:, TG].mean()), "無関係な対象への推定寄与の絶対値": r3(np.abs(C[:, OBJ]).mean()), "対象ごとの誤帰属": {ON[k - 5]: r3(pos(1.96)[:, k].mean()) for k in OBJ}}
    if mn in CORE:
        g = lambda name, T, j=0: np.array([r["V"][v]["cond"][name][mn][T][j] for r in R]); d["7 A が不在の間の推定の変化"] = r3(np.mean([np.abs(g("② A が不在", T) - g("② A が不在", T_GROW)).mean() for T in (11000, 12000, 13000, 14000)]))
        d["10,000 → 14,000歩の A への推定寄与、14,000歩での A の支持率"] = {name: [[r3(g(name, T).mean()) for T in (T_GROW, T_END)], r3((g(name, T_END) - 1.96 * g(name, T_END, 1) > 0).mean())] for name in ("② A が不在", "④ A から損失")}
        d["11 遅れ 50歩 / 800歩での識別 (A を最大と推定)"] = [r3(np.mean([topE(r["V"][v]["gen"][tw][mn]) == 0 for r in R])) for tw in (50, 800)]
    if mn in CAND: d["対応を入れ替えた時の識別"] = r3(np.mean([topE(r["V"][v]["入れ替え"][mn]) == topE(r["全体"]) for r in R]))
    return d

if __name__ == "__main__":
    NUM = int(sys.argv[1]) if len(sys.argv) > 1 else 40; ids = list(range(NUM)) + list(range(100, 100 + NUM))
    with Pool() as pool: R = pool.map(one, ids, chunksize=1)
    sets = {"探索用 (乱数 0〜)": R[:NUM], "確認用 (乱数 100〜)": R[NUM:]}; res = {"個体の数 (探索用, 確認用)": [NUM, NUM]}; tab = {sn: {SN[v]: {mn: score(Rs, v, mn) for mn in CORE + SUPP} for v in range(4)} for sn, Rs in sets.items()}
    ex = tab["探索用 (乱数 0〜)"]; fp = lambda mn, v: ex[SN[v]][mn]["誤帰属率 (無関係な対象)"]; okc = [mn for mn in CAND if fp(mn, 2) <= .05 and fp(mn, 3) <= .05]; best = max(okc, key=lambda mn: ex[SN[2]][mn]["A の支持率 (1 − 見逃し率)"]) if okc else min(CAND, key=lambda mn: fp(mn, 3))
    res["最良モデル (探索用で決めた)"] = best; res["最良モデルの決まり方"] = "S2 と S3 の両方で誤帰属率 0.05 以下のものがあった" if okc else "S2 と S3 の両方で誤帰属率 0.05 以下のものが無かったので、S3 の誤帰属率が最小のものにした"
    cf = tab["確認用 (乱数 100〜)"]; b2, b3 = cf[SN[2]][best], cf[SN[3]][best]; rng = lambda x, lo, hi: bool(lo <= x <= hi)
    res["判定 (確認用、最良モデル) [値, 合格]"] = {"N1 S3 での誤帰属率": [b3["誤帰属率 (無関係な対象)"], b3["誤帰属率 (無関係な対象)"] <= .05], "N2 S3 での被覆率": [b3["被覆率 [相手・直接, A だけ, 全 14 対象]"][0], rng(b3["被覆率 [相手・直接, A だけ, 全 14 対象]"][0], .9, .98)],
        "N3 S2 での A の支持率": [b2["A の支持率 (1 − 見逃し率)"], b2["A の支持率 (1 − 見逃し率)"] >= .7], "N4 S2 での判断精度": [b2["判断精度"], b2["判断精度"] >= .9], "N5 S2 での貢献者の識別": [b2["貢献者の識別"], b2["貢献者の識別"] >= .75], "N6 S3 での貢献者の識別": [b3["貢献者の識別"], b3["貢献者の識別"] >= .9],
        "2 全体の寄与との順位相関": [b2["順位相関 [全体の寄与, 直接の寄与, A だけ]"][0], b2["順位相関 [全体の寄与, 直接の寄与, A だけ]"][0] >= .7], "5 識別の 最良 − M27": [r3(b2["貢献者の識別"] - b2["対応を入れ替えた時の識別"]), b2["貢献者の識別"] - b2["対応を入れ替えた時の識別"] >= .3],
        "6 無関係な対象への推定寄与の絶対値": [b2["無関係な対象への推定寄与の絶対値"], b2["無関係な対象への推定寄与の絶対値"] <= .05], "7 A が不在の間の推定の変化": [b2["7 A が不在の間の推定の変化"], b2["7 A が不在の間の推定の変化"] <= .05], "8 誤帰属率": [b2["誤帰属率 (無関係な対象)"], b2["誤帰属率 (無関係な対象)"] <= .05],
        "9 被覆率 [直接, 全体]": [[b2["被覆率 [相手・直接, A だけ, 全 14 対象]"][0], b2["被覆率 (相手・全体の寄与)"]], rng(b2["被覆率 [相手・直接, A だけ, 全 14 対象]"][0], .9, .98) and rng(b2["被覆率 (相手・全体の寄与)"], .9, .98)], "10 全対象の推定誤差": [b2["全対象の推定誤差"], b2["全対象の推定誤差"] <= .05],
        "11 遅れ 50歩 / 800歩での識別": [b2["11 遅れ 50歩 / 800歩での識別 (A を最大と推定)"], min(b2["11 遅れ 50歩 / 800歩での識別 (A を最大と推定)"]) >= .7], "12 無関係な対象のそれぞれで誤帰属 (最大)": [max(b2["対象ごとの誤帰属"].values()), max(b2["対象ごとの誤帰属"].values()) <= .05]}
    for sn, Rs in sets.items():
        res[sn] = {"直接の寄与 (A)": ms([r["直接"] for r in Rs]), "全体の寄与 A / B / C": [ms([r["全体"][j] for r in Rs]) for j in range(3)], "観測条件": {SN[v]: {"τ の重みの最大の平均 (M24)": r3(np.mean([r["V"][v]["_"]["τ の重みの最大 (M24)"] for r in Rs])), "学んだ雑音 q の中央値 (M23)": float(np.median([r["V"][v]["_"]["学んだ雑音 q (M23)"] for r in Rs])),
                   "選んだ τ の平均 [M21, M23]": [r3(np.mean([r["V"][v]["_"]["τ (M21, M23)"][j] for r in Rs])) for j in (0, 1)], "モデル": tab[sn][SN[v]]} for v in range(4)}}
    (Path(__file__).parent / "results7.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
