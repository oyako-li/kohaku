"""感情を表情にする。内部の感情 (持つこと) と、表情 (表すこと) を別の段階にする。

表情のデータは Portable Face (oyako-li/portable-face-expressions、合成データ)。対話AIの6軸の状態と、ARKit の名前の表情の係数・
頭の傾き・視線などを対応付けた58件 (平常1件 + 19種類 × 弱・中・強)。kohaku/assets/PortableFace.json はその写し。

作り方: コハクの感情1つ1つを、データの中の同じ (または最も近い) 種類の表情に対応させ、感情の強さでその種類の弱・中・強の間を補間する。
複数の感情がある時は、平常からの差を、感情の強さで重みをつけて平均する (足し合わせると、目や口が振り切れた顔になるため)。新しい係数は作らない。対応表 (LABEL) だけが、ここで決めたもの。
出力は Portable Face のサンプルと同じ形なので、同じ道具 (Live2D への変換、Blender への適用) にそのまま渡せる。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DATA = json.loads((Path(__file__).parent / "assets" / "PortableFace.json").read_text("utf-8"))
SAMPLES = {s["id"]: s for s in DATA["samples"]}
NEUTRAL = SAMPLES["neutral_00"]
# コハクの感情 → Portable Face の種類。名前が同じものが4つ、近いものを当てたものが2つ (安らぎ→安堵、沈み→悲しみ)
LABEL = {"安らぎ": "安堵", "関心": "好奇心", "心配": "心配", "寂しさ": "寂しさ", "驚き": "驚き", "沈み": "悲しみ"}
GROUPS = ("blendshapes", "head_deg", "gaze", "extras")
LEVELS = {lab: sorted((s for s in DATA["samples"] if s["label"] == lab and s["display"] == "open"), key=lambda s: s["intensity"]) for lab in set(LABEL.values())}
RANGE = dict(blendshapes=(0, 1), gaze=tuple(DATA["gaze_range"]), head_deg=(-30, 30))


def at(label, x):
    """ある種類の表情の、強さ x (0〜1) の時の値。平常・弱・中・強の間を直線でつなぐ"""
    pts = [NEUTRAL] + LEVELS[label]; x = max(0., min(1., x))
    for a, b in zip(pts, pts[1:]):
        if x <= b["intensity"]:
            w = (x - a["intensity"]) / (b["intensity"] - a["intensity"]); mix = lambda f: {k: f(a)[k] + w * (f(b)[k] - f(a)[k]) for k in f(a)}
            return dict({g: mix(lambda s: s[g]) for g in GROUPS}, axes=mix(lambda s: s["state"]["axes"]))
    return dict({g: dict(pts[-1][g]) for g in GROUPS}, axes=dict(pts[-1]["state"]["axes"]))


def nearest(axes, affinity):
    """6軸の状態に最も近い、データの中の表情"""
    def vec(ax, af): return [(v - lo) / (hi - lo) for (name, (lo, hi)), v in zip(DATA["state_ranges"].items(), list(ax.values()) + [af])]
    q = vec(axes, affinity); return min((s for s in DATA["samples"] if s["display"] == "open"), key=lambda s: math.dist(q, vec(s["state"]["axes"], s["state"]["affinity"]["partner"])))


def express(emotions, affinity=.6, expressiveness=1.):
    """感情 {名前: 強さ} → 表情 (Portable Face のサンプルと同じ形)。
    expressiveness: どれだけ表に出すか。0 なら平常の顔のまま、1 なら感じた強さのとおり。数値1つ (全部の感情に同じ) か、{感情の名前: 数値} (感情ごと。
    書いていない感情は "既定" の値、それもなければ 1)。個体ごとに違ってよい。内部の感情は変えない。
    返り値の felt は感じた強さ、shown は顔に出した強さ。この2つを比べれば、何を抑え、何を出したかが分かる"""
    gain = (lambda k: expressiveness.get(k, expressiveness.get("既定", 1.))) if isinstance(expressiveness, dict) else (lambda k: expressiveness)
    out = {g: dict(NEUTRAL[g]) for g in GROUPS}; axes = dict(NEUTRAL["state"]["axes"]); felt = {k: round(float(v), 3) for k, v in emotions.items() if k in LABEL}; shown = {k: max(0., min(1., v * gain(k))) for k, v in felt.items()}
    total = sum(shown.values())
    for name, x in shown.items():
        if not x: continue
        f = at(LABEL[name], x); w = x / total                               # 強い感情ほど、顔に占める割合が大きい
        for g in GROUPS:
            for k in out[g]: out[g][k] += w * (f[g][k] - NEUTRAL[g][k])
        for k in axes: axes[k] += w * (f["axes"][k] - NEUTRAL["state"]["axes"][k])
    for g in GROUPS:                                                     # 足し合わせた結果を、データの範囲に収める
        for k in out[g]:
            lo, hi = RANGE.get(g) or DATA["extra_ranges"][k]; out[g][k] = round(max(lo, min(hi, out[g][k])), 6)
    axes = {k: round(max(lo, min(hi, axes[k])), 4) for k, (lo, hi) in list(DATA["state_ranges"].items())[:5]}
    top = max(shown, key=shown.get) if shown and max(shown.values()) > 0 else None; near = nearest(axes, affinity)
    ref = LEVELS[LABEL[top]][min(2, int(shown[top] * 3))] if top else NEUTRAL
    return dict(id="kohaku_live", label=LABEL[top] if top else "平常", intensity=round(shown[top], 3) if top else 0, display="open", near=near["id"], felt=felt, shown={k: round(v, 3) for k, v in shown.items()},
                state=dict(axes=axes, affinity=dict(partner=round(affinity, 3))), timing_ms=dict(ref["timing_ms"]), **out)


def summary(face, n=5):
    """人が読める短い説明"""
    w = sorted(((k, v) for k, v in face["blendshapes"].items() if v > .03), key=lambda x: -x[1])[:n]
    held = [f"{k} {face['felt'][k]:.2f}→{v:.2f}" for k, v in face["shown"].items() if face["felt"][k] - v > .05]
    return f"{face['label']} {face['intensity']:.2f} (近い見本: {face['near']})  " + " ".join(f"{k}={v:.2f}" for k, v in w) + (f"  抑えた: {'、'.join(held)}" if held else "")
