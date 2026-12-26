"""5軸 (+親和) は、表情を決めるのに十分か:  python experiments/face/axes.py
Portable Face の58件で確かめる。結果は axes.json に書く。
1. 軸の上で、違う種類の感情が重なっていないか (軸から種類を当てられるか)
2. 軸だけから、顔 (表情の係数30個) を作れるか。見たことのない種類の感情でも作れるか"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parents[1]))
from kohaku import face as F

D = F.DATA; S = [s for s in D["samples"]]; OPEN = [s for s in S if s["display"] == "open"]; CH = D["active_channels"]
rng = list(D["state_ranges"].items())
def state(s, aff=True):
    v = [(s["state"]["axes"][k] - lo) / (hi - lo) for k, (lo, hi) in rng[:5]]
    return np.array(v + ([s["state"]["affinity"]["partner"]] if aff else []))
def coef(s): return np.array([s["blendshapes"][c] for c in CH])
res = {}

# 1. 軸から種類を当てる: 自分以外で最も近い見本の種類が、自分と同じか (平常を除く57件。同じ種類の見本は、強さ違いであと2件ある)
for name, aff in (("5軸+親和", True), ("5軸だけ", False)):
    X = np.stack([state(s, aff) for s in OPEN]); lab = [s["label"] for s in OPEN]; hit = []; pairs = []
    for i, s in enumerate(OPEN):
        if s["label"] == "平常": continue
        d = np.linalg.norm(X - X[i], axis=1); d[i] = np.inf; j = int(d.argmin()); hit.append(lab[j] == lab[i])
        if lab[j] != lab[i]: pairs.append((s["id"], OPEN[j]["id"], round(float(d[j]), 3), round(float(np.abs(coef(s) - coef(OPEN[j])).mean()), 3)))
    res[f"種類を当てた割合 ({name})"] = round(float(np.mean(hit)), 3); res[f"取り違えた組 ({name}) [自分, 最も近い見本, 軸の距離, 顔の係数の平均の差]"] = pairs

# 同じ軸で顔が違う組 (表し方の違い)
same = [(a["id"], b["id"], round(float(np.abs(coef(a) - coef(b)).mean()), 3)) for a in S for b in S if a["id"] < b["id"] and np.allclose(state(a), state(b))]
res["軸がまったく同じで、顔が違う組 [見本, 見本, 顔の係数の平均の差]"] = same

# 2. 軸から顔を作る。線形 (リッジ回帰) と、近い見本3件の平均。1件を除いて当てる / その種類を丸ごと除いて当てる
X = np.stack([state(s) for s in OPEN]); Y = np.stack([coef(s) for s in OPEN]); lab = np.array([s["label"] for s in OPEN])
def ridge(Xa, Ya, Xb, lam=1e-2):
    A = np.c_[Xa, np.ones(len(Xa))]; W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ya); return np.clip(np.c_[Xb, np.ones(len(Xb))] @ W, 0, 1)
def knn(Xa, Ya, Xb, k=3):
    out = []
    for x in Xb:
        d = np.linalg.norm(Xa - x, axis=1); i = d.argsort()[:k]; w = 1 / (d[i] + 1e-6); out.append((Ya[i] * w[:, None]).sum(0) / w.sum())
    return np.array(out)
for how, groups in (("1件を除く", [[i] for i in range(len(OPEN))]), ("その種類を丸ごと除く", [list(np.where(lab == l)[0]) for l in sorted(set(lab)) if l != "平常"])):
    for name, f in (("線形", ridge), ("近い見本3件", knn)):
        err = []
        for g in groups:
            keep = [i for i in range(len(OPEN)) if i not in g]; err.append(np.abs(f(X[keep], Y[keep], X[g]) - Y[g]).mean(1))
        res[f"軸から顔を作った時の誤差 ({how}、{name})"] = round(float(np.concatenate(err).mean()), 3)
res["参考: 何も当てずに平常の顔を出した時の誤差"] = round(float(np.abs(Y - coef(F.NEUTRAL)).mean()), 3)
res["参考: 何も当てずに全見本の平均の顔を出した時の誤差"] = round(float(np.abs(Y - Y.mean(0)).mean()), 3)
(HERE / "axes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
