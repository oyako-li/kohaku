"""セルの実験:  python experiments/cell/train.py
問い1: 記憶と状態は、相手の次の発言の予測に役立つか (部品を外したものと、ふつうのGRUと、学習しない基準と比べる)
問い2: 経験によって個体は変わるか (ある相手との経験で学習を続けた個体は、その相手を、ほかの相手よりよく予測するようになるか)
データは make_data.py が作った合成の会話。結果は results.json に書く。
(保存してある results.json は、遅い状態が加算型だった時のもの。今の既定は有界型で、精度はほぼ同じ: review.json)"""
import copy, hashlib, json, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parents[1]))
from kohaku.cell import Cell, GRUBaseline, info_nce

DEV = "cuda" if torch.cuda.is_available() else "cpu"; T = 24; FIRST = 12          # 評価するのは4日目以降の発言 (FIRST番目以降) の予測


def embed(texts):
    """bge-m3 (Ollama) で埋め込む。結果は手元に取っておく"""
    key = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]; f = HERE / f"emb_{key}.npy"
    if f.exists(): return np.load(f)
    out = []
    for i in range(0, len(texts), 64):
        r = urllib.request.Request("http://127.0.0.1:11434/api/embed", json.dumps(dict(model="bge-m3", input=texts[i:i + 64])).encode(), {"content-type": "application/json"})
        out += json.load(urllib.request.urlopen(r, timeout=300))["embeddings"]
    a = np.array(out, np.float32); np.save(f, a); return a


def load():
    users = [json.loads(l) for l in (HERE / "data.jsonl").open()]; users = [u for u in users if len(u["utterances"]) == T]
    e = torch.tensor(embed([x["text"] for u in users for x in u["utterances"]])).view(len(users), T, -1); e = F.normalize(e, dim=-1)
    hours = torch.tensor([[(x["day"] - 1) * 24 + 9 + 3 * sum(y["day"] == x["day"] for y in u["utterances"][:i]) for i, x in enumerate(u["utterances"])] for u in users], dtype=torch.float32)
    dt = torch.cat([torch.zeros(len(users), 1), (hours[:, 1:] - hours[:, :-1]).clamp(min=0)], 1)
    return users, e.to(DEV), dt.to(DEV)


def past_mask(n_users, t_len=T - 1):
    """予測 (相手u, 時点t) の候補から、その相手の「既に言った発言」を外す。行: 予測、列: 候補 (どちらも相手×時点を並べたもの。候補は時点 t+1 の発言)"""
    u = torch.arange(n_users).repeat_interleave(t_len); t = torch.arange(t_len).repeat(n_users)
    return ((u[:, None] == u[None, :]) & (t[None, :] < t[:, None])).to(DEV)


def scores(pred, e):
    """pred: (B, T-1, d) 時点 t での次の予測。候補は、同じ組の全員の、時点 1.. の発言。→ 各予測での正解の順位 (B, T-1)"""
    b = e.shape[0]; cand = e[:, 1:].reshape(b * (T - 1), -1); s = pred.reshape(b * (T - 1), -1) @ cand.T; s = s.masked_fill(past_mask(b), float("-inf"))
    right = s.gather(1, torch.arange(len(s), device=DEV)[:, None]); return ((s > right).sum(1) + 1).view(b, T - 1)


def metrics(rank):
    r = rank[:, FIRST - 1:].float().flatten(); return dict(top1=(r == 1).float().mean().item(), top5=(r <= 5).float().mean().item(), mrr=(1 / r).mean().item())


def fit(model, e, dt, tr, va, steps=400, lr=1e-3, wd=.05):
    """学習用の相手で学習し、確認用の相手での成績が最もよかった時点の重みを返す"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd); best, keep = -1, None; mask = past_mask(len(tr))
    for i in range(steps):
        model.train(); pred, _ = model(e[tr], dt[tr]); loss = info_nce(pred[:, :-1].reshape(-1, e.shape[-1]), e[tr][:, 1:].reshape(-1, e.shape[-1]), mask=mask)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        if i % 10 == 9:
            model.eval()
            with torch.no_grad(): m = metrics(scores(model(e[va], dt[va])[0][:, :-1], e[va]))["mrr"]
            if m > best: best, keep = m, copy.deepcopy(model.state_dict())
    model.load_state_dict(keep); return model.eval()


def baselines(e, dt, te):
    x = e[te]; cur = x[:, :-1]; mean = F.normalize(torch.cumsum(x, 1) / torch.arange(1, T + 1, device=DEV)[None, :, None], dim=-1)[:, :-1]
    dec, acc = [], torch.zeros_like(x[:, 0])
    for t in range(T - 1): acc = acc * torch.exp(-dt[te][:, t] / 48.)[:, None] + x[:, t]; dec.append(F.normalize(acc, dim=-1))
    return {"基準: 今の発言をそのまま": metrics(scores(cur, x)), "基準: これまでの発言の平均": metrics(scores(mean, x)), "基準: 新しいものを重くした平均": metrics(scores(torch.stack(dec, 1), x))}


def adapt(model, e_u, dt_u, pool, upto, steps=30, lr=3e-4):
    """ある相手との経験 (最初の upto 個の発言) で、学習を続ける。ほかの人の発言 pool を「言わなかったこと」の例に使う"""
    m = copy.deepcopy(model); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.); m.train()
    for _ in range(steps):
        pred, _ = m(e_u[None, :upto], dt_u[None, :upto]); p = pred[0, :-1]; tgt = e_u[1:upto]; logits = p @ torch.cat([tgt, pool]).T / .05
        late = torch.arange(upto - 1, device=DEV)[None, :] < torch.arange(upto - 1, device=DEV)[:, None]; logits[:, :upto - 1] = logits[:, :upto - 1].masked_fill(late, float("-inf"))
        loss = F.cross_entropy(logits, torch.arange(upto - 1, device=DEV)); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def main(seeds=5):
    users, e, dt = load(); n = len(users); print(f"相手 {n}人 × 発言 {T}個、埋め込み {e.shape[-1]}次元、{DEV}", flush=True); res = dict(n=n, seeds=seeds, 問い1={}, 問い2={})
    kinds = {"セル (記憶+状態)": lambda: Cell(), "セル (記憶だけ)": lambda: Cell(state=False), "セル (状態だけ)": lambda: Cell(memory=False), "セル (どちらもなし)": lambda: Cell(memory=False, state=False), "GRU": lambda: GRUBaseline()}
    runs = {k: [] for k in kinds}; base = []; indiv = []
    for seed in range(seeds):
        g = torch.Generator().manual_seed(seed); perm = torch.randperm(n, generator=g).tolist(); te, va, tr = perm[:n // 4], perm[n // 4:n // 4 + n // 6], perm[n // 4 + n // 6:]; torch.manual_seed(seed)
        base.append(baselines(e, dt, te)); t0 = time.time()
        for k, make in kinds.items():
            m = fit(make().to(DEV), e, dt, tr, va)
            with torch.no_grad(): runs[k].append(metrics(scores(m(e[te], dt[te])[0][:, :-1], e[te])))
            if k == "セル (記憶+状態)": full = m
        # 問い2: 各相手との最初の4日分 (16発言) で学習を続けた個体を、全員の5〜6日目の予測で比べる
        pool = e[tr][:, 1:].reshape(-1, e.shape[-1]); upto = 16; ms = [adapt(full, e[u], dt[u], pool, upto) for u in te]
        def late(model):                                                   # → (相手ごとの、5〜6日目の予測の平均逆順位)
            with torch.no_grad(): return (1 / scores(model(e[te], dt[te])[0][:, :-1], e[te])[:, upto - 1:].float()).mean(1)
        mat = torch.stack([late(m) for m in ms]); before = late(full); diag = mat.diag(); off = (mat.sum(0) - diag) / (len(te) - 1)     # 行: 個体、列: 予測する相手
        indiv.append(dict(学習前=before.mean().item(), その相手と過ごした個体=diag.mean().item(), ほかの相手と過ごした個体=off.mean().item(), 相手ごとに_自分の個体が上=(diag > off).float().mean().item()))
        print(f"seed {seed}: {time.time() - t0:.0f}秒  " + "  ".join(f"{k} {runs[k][-1]['mrr']:.3f}" for k in kinds), flush=True)
    avg = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}; sd = lambda rows, k: round(float(np.std([r[k] for r in rows])), 3)
    for k in base[0]: res["問い1"][k] = avg([b[k] for b in base])
    for k in kinds: res["問い1"][k] = dict(avg(runs[k]), mrr_sd=sd(runs[k], "mrr"))
    res["問い2"] = dict(avg(indiv), 候補の数=len(te) * (T - 1))
    (HERE / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
