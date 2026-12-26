"""平常からの「方向」と「大きさ」に分けると、感情の種類は見分けられるか:  python experiments/face/direction.py
結果は direction.json に書く。
1. 種類の識別を、強さ別に。A: 5軸の距離  B: 5軸+親和の距離  C: 平常からの5軸の方向  D: 平常からの5軸+親和の方向
2. 軸から顔を作った時の誤差を、強さ別に
3. 種類が分かっている時に、顔を作れるか (同じ種類の、ほかの強さの見本から)"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parents[1]))
from kohaku import face as F

D = F.DATA; OPEN = [s for s in D["samples"] if s["display"] == "open"]; CH = D["active_channels"]; rng = list(D["state_ranges"].items())
def state(s, aff=True):
    v = [(s["state"]["axes"][k] - lo) / (hi - lo) for k, (lo, hi) in rng[:5]]
    return np.array(v + ([s["state"]["affinity"]["partner"]] if aff else []))
def coef(s): return np.array([s["blendshapes"][c] for c in CH])
E = [s for s in OPEN if s["label"] != "平常"]; lab = np.array([s["label"] for s in E]); x = np.array([s["intensity"] for s in E]); LV = sorted(set(x)); Y = np.stack([coef(s) for s in E]); Y0 = coef(F.NEUTRAL)
r3 = lambda v: round(float(v), 3); res = {"強さの段階": [float(v) for v in LV], "見本の数 (強さごと)": int((x == LV[0]).sum())}

# 1. 種類の識別
def by_level(hit): return {**{f"強さ{v:g}": r3(np.mean(hit[x == v])) for v in LV}, "全体": r3(np.mean(hit))}
for name, aff, direc in (("A 5軸の距離", False, False), ("B 5軸+親和の距離", True, False), ("C 5軸の方向", False, True), ("D 5軸+親和の方向", True, True)):
    X = np.stack([state(s, aff) for s in E]); X0 = state(F.NEUTRAL, aff)
    if direc:
        V = X - X0; U = V / np.linalg.norm(V, axis=1, keepdims=True); S = U @ U.T
        np.fill_diagonal(S, -np.inf); res[name] = by_level(lab[S.argmax(1)] == lab)
        # 同じ種類の見本 (強さ違い) を候補から外しても、別の種類とどれだけ離れているか
        other = np.where(lab[:, None] != lab[None, :], S, -np.inf); same = np.where((lab[:, None] == lab[None, :]) & ~np.eye(len(E), dtype=bool), S, np.inf)
        res[name + ": 同じ種類の、強さ違いの見本との向きの一致 (最小)"] = r3(same.min()); res[name + ": 別の種類との向きの一致 (最大)"] = r3(other.max())
        j = np.unravel_index(other.argmax(), other.shape); res[name + ": 最も向きが近い別の種類"] = [E[j[0]]["id"], E[j[1]]["id"]]
        close = sorted({tuple(sorted((lab[i], lab[k]))) + (r3(max(other[np.ix_(lab == lab[i], lab == lab[k])].max(), -1)),) for i in range(len(E)) for k in range(len(E)) if lab[i] < lab[k]}, key=lambda t: -t[2])[:6]
        res[name + ": 向きが近い種類の組 (上位6)"] = close
        res[name + ": 大きさと、見本の強さの相関"] = r3(np.corrcoef(np.linalg.norm(V, axis=1), x)[0, 1])
        res[name + ": 強さ1の見本の大きさ (最小〜最大)"] = [r3(np.linalg.norm(V, axis=1)[x == LV[-1]].min()), r3(np.linalg.norm(V, axis=1)[x == LV[-1]].max())]
    else:
        Xa = np.vstack([X, X0]); la = np.append(lab, "平常"); d = np.linalg.norm(Xa[None] - X[:, None], axis=2); d[np.arange(len(E)), np.arange(len(E))] = np.inf; res[name] = by_level(la[d.argmin(1)] == lab)

# 2. 軸から顔を作った時の誤差、強さ別 (平常の見本も学習に使う)
Xa = np.vstack([np.stack([state(s) for s in E]), state(F.NEUTRAL)]); Ya = np.vstack([Y, Y0]); la = np.append(lab, "平常"); n = len(E)
def knn(Xt, Yt, q, k=3):
    d = np.linalg.norm(Xt - q, axis=1); i = d.argsort()[:k]; w = 1 / (d[i] + 1e-6); return (Yt[i] * w[:, None]).sum(0) / w.sum()
def lev(e): return {**{f"強さ{v:g}": r3(e[x == v].mean()) for v in LV}, "全体": r3(e.mean())}
one = np.array([np.abs(knn(np.delete(Xa, i, 0), np.delete(Ya, i, 0), Xa[i]) - Y[i]).mean() for i in range(n)])
grp = np.array([np.abs(knn(Xa[la != lab[i]], Ya[la != lab[i]], Xa[i]) - Y[i]).mean() for i in range(n)])
res["軸から顔を作った時の誤差 (1件を除く)"] = lev(one); res["軸から顔を作った時の誤差 (その種類を丸ごと除く)"] = lev(grp); res["参考: 平常の顔を出した時の誤差"] = lev(np.abs(Y - Y0).mean(1))
res["誤差 ÷ 平常の顔の誤差 (その種類を丸ごと除く。1なら、何もしないのと同じ)"] = {f"強さ{v:g}": r3(grp[x == v].mean() / np.abs(Y - Y0).mean(1)[x == v].mean()) for v in LV}

# 3. 種類が分かっている時: 同じ種類の、ほかの強さの見本から作る。顔 = 平常 + (強さの比) × (その種類の、平常からの変化)
def from_type(i, use):   # use: 使う見本の強さ
    k = [j for j in range(n) if lab[j] == lab[i] and x[j] in use]; g = np.mean([(Y[j] - Y0) / x[j] for j in k], axis=0); return np.clip(Y0 + x[i] * g, 0, 1)
t = {}
for v in LV:
    idx = np.where(x == v)[0]; others = [u for u in LV if u != v]
    t[f"強さ{v:g} を、ほかの2段階から"] = r3(np.mean([np.abs(from_type(i, others) - Y[i]).mean() for i in idx]))
t[f"強さ{LV[-1]:g} を、強さ{LV[0]:g} だけから"] = r3(np.mean([np.abs(from_type(i, [LV[0]]) - Y[i]).mean() for i in np.where(x == LV[-1])[0]]))
res["種類が分かっている時の顔の誤差"] = t
lin = np.array([np.abs((Y[i] - Y0) / x[i] - (Y[j] - Y0) / x[j]).max() for i in range(n) for j in range(n) if lab[i] == lab[j] and i < j])
res["同じ種類の中で、強さ1あたりの変化がどれだけ違うか (係数の差の最大)"] = r3(lin.max())
(HERE / "direction.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))

# 4. 方向による識別は、軸の値に誤差があるとどれだけ崩れるか。種類ごとの向き (強さ1の見本) を手本にして、誤差を足した状態の種類を当てる
rs = np.random.default_rng(0); X = np.stack([state(s, False) for s in E]); X0 = state(F.NEUTRAL, False); P = X[x == LV[-1]] - X0; P /= np.linalg.norm(P, axis=1, keepdims=True); pl = lab[x == LV[-1]]; noise = {}
for sd in (.01, .02, .05, .1):
    hit = np.zeros(n)
    for _ in range(500):
        V = X + rs.normal(0, sd, X.shape) - X0; hit += pl[(V / np.linalg.norm(V, axis=1, keepdims=True) @ P.T).argmax(1)] == lab
    noise[f"誤差の標準偏差 {sd:g}"] = by_level(hit / 500)
res["5軸の方向で種類を当てた割合 (軸の値に誤差を足した時。軸は0〜1に直してある)"] = noise
# 強さに比例しない係数
bad = sorted({(E[i]["label"], CH[int(np.abs((Y[i] - Y0) / x[i] - (Y[j] - Y0) / x[j]).argmax())], r3(np.abs((Y[i] - Y0) / x[i] - (Y[j] - Y0) / x[j]).max())) for i in range(n) for j in range(n) if lab[i] == lab[j] and i < j and np.abs((Y[i] - Y0) / x[i] - (Y[j] - Y0) / x[j]).max() > .02}, key=lambda t: -t[2])
res["強さに比例しない係数 [種類, 係数, 差]"] = bad
(HERE / "direction.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps({k: res[k] for k in list(res)[-2:]}, ensure_ascii=False, indent=1))
