"""レビューで挙がった点を数値で確かめる:  python experiments/cell/review.py
1. 安定性: 入力が続いた時の、遅い状態と記憶の行列の大きさ (加算型と有界型)
2. 有界型にすると、予測の精度は変わるか
3. 個体の固有性はどこにあるか: 個体の学習重み・記憶・遅い状態を、別の個体のものと入れ替えて、相手の予測がどれだけ落ちるかを見る
結果は review.json に書く。"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parents[1])); sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location("tr", HERE / "train.py"); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
from kohaku.cell import Cell
from kohaku.personal import Personal
T, DEV, UPTO = tr.T, tr.DEV, 16


def stability(cell, e_u):
    """1人の発言を繰り返し、0.5時間おきに入れ続ける"""
    out = {}
    with torch.no_grad():
        for n in (24, 240, 2400):
            x = e_u.repeat(n // T, 1)[None]; dt = torch.full((1, n), .5, device=DEV); sigma, s = cell.init(1)
            for t in range(n): _, sigma, s = cell.step(x[:, t], dt[:, t], sigma, s)
            out[n] = dict(状態の最大=round(s.abs().max().item(), 2), 状態の平均の大きさ=round(s.abs().mean().item(), 2), 記憶の行列の大きさ=round(sigma.norm().item(), 1))
    return out


def late_rank(preds, e_te):
    """preds: (相手の数, T-1-(UPTO-1), d) 時点 UPTO-1.. での次の予測 → 平均逆順位 (相手ごと)"""
    b = e_te.shape[0]; cand = e_te[:, 1:].reshape(b * (T - 1), -1); mask = tr.past_mask(b).view(b, T - 1, -1)[:, UPTO - 1:]
    s = (preds @ cand.T).masked_fill(mask, float("-inf")); idx = (torch.arange(b, device=DEV)[:, None] * (T - 1) + torch.arange(UPTO - 1, T - 1, device=DEV)[None, :])
    right = s.gather(2, idx[..., None]); return (1 / ((s > right).sum(2) + 1).float()).mean(1)


def run_with(cell_w, src_mem, src_state, e_te, dt_te):
    """相手 i の5〜6日目を予測する。重みは cell_w[i]、記憶は相手 src_mem[i] との4日間から、状態は相手 src_state[i] との4日間から作る"""
    out = []
    with torch.no_grad():
        for i in range(e_te.shape[0]):
            c = cell_w[i]; sigma = c.replay(e_te[src_mem[i]][None, :UPTO - 1], dt_te[src_mem[i]][None, :UPTO - 1])[1][0]; s = c.replay(e_te[src_state[i]][None, :UPTO - 1], dt_te[src_state[i]][None, :UPTO - 1])[1][1]; ps = []
            for t in range(UPTO - 1, T - 1): p, sigma, s = c.step(e_te[i][None, t], dt_te[i][None, t], sigma, s); ps.append(p[0])
            out.append(torch.stack(ps))
    return late_rank(torch.stack(out), e_te)


def main(seeds=5):
    users, e, dt = tr.load(); n = len(users); res = dict(安定性={}, 有界型の精度=[], 入れ替え=[]); rows = []
    for seed in range(seeds):
        g = torch.Generator().manual_seed(seed); perm = torch.randperm(n, generator=g).tolist(); te, va, trn = perm[:n // 4], perm[n // 4:n // 4 + n // 6], perm[n // 4 + n // 6:]
        torch.manual_seed(seed); base = tr.fit(Cell(bounded=False).to(DEV), e, dt, trn, va); torch.manual_seed(seed); bnd = tr.fit(Cell(bounded=True).to(DEV), e, dt, trn, va)
        with torch.no_grad(): res["有界型の精度"].append(dict(加算型=tr.metrics(tr.scores(base(e[te], dt[te])[0][:, :-1], e[te]))["mrr"], 有界型=tr.metrics(tr.scores(bnd(e[te], dt[te])[0][:, :-1], e[te]))["mrr"]))
        if seed == 0: res["安定性"] = dict(加算型=stability(base, e[te[0]]), 有界型=stability(bnd, e[te[0]]))
        e_te, dt_te = e[te], dt[te]; pool = e[trn][:, 1:].reshape(-1, e.shape[-1]); m = len(te); own = list(range(m)); other = [(i + 1 + seed) % m for i in own]     # other: 別の相手 (自分とは必ず違う)
        cells = [Personal(base).learn(e_te[i, :UPTO], dt_te[i, :UPTO], range(UPTO), pool, seed=seed).cell() for i in own]; base_cells = [base] * m; other_cells = [cells[j] for j in other]
        r = {}
        for wname, w in (("自分", cells), ("別の個体", other_cells), ("共通基盤のまま", base_cells)):
            for mname, ms in (("自分", own), ("別の個体", other)):
                for sname, ss in (("自分", own), ("別の個体", other)): r[f"重み:{wname} 記憶:{mname} 状態:{sname}"] = run_with(w, ms, ss, e_te, dt_te).mean().item()
        rows.append(r); print(f"seed {seed}: " + "  ".join(f"{v:.3f}" for v in r.values()), flush=True)
    res["入れ替え"] = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}; res["有界型の精度"] = {k: round(float(np.mean([r[k] for r in res["有界型の精度"]])), 3) for k in ("加算型", "有界型")}
    res["個体の学習重みの個数"] = Personal(base).size(); res["共通基盤の重みの個数"] = sum(p.numel() for p in base.parameters())
    (HERE / "review.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
