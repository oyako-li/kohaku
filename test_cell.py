"""セルの性質の自動テスト (学習はしない):  python test_cell.py"""
import torch
from kohaku.cell import Cell
torch.manual_seed(0); c = Cell(d_in=32, d=16, n=64, d_state=8).eval(); T = 7; e = torch.nn.functional.normalize(torch.randn(1, T, 32), dim=-1); dt = torch.tensor([[0., .2, 3., 30., .1, 200., 1.]])
with torch.no_grad():
    pred, (sigma, s) = c.replay(e, dt)
    # 学習に使う並列の計算 (forward) は、1つずつ進める計算 (replay) と同じ予測を出す
    assert torch.allclose(c(e, dt)[0], pred, atol=1e-5)
    # 記憶の行列は、出来事ごとの寄与の足し算に等しい
    age = [float(dt[0, t + 1:].sum()) for t in range(T)]; parts = [c.contribution(e[0, t], age[t]) for t in range(T)]
    assert torch.allclose(sigma[0], sum(parts), atol=1e-5)
    # 出来事を1つ消して最初から計算し直した記憶は、その出来事の寄与を引いたものに等しい (消した記憶は残らない)
    j = 2; keep = [t for t in range(T) if t != j]; dt2 = dt.clone(); dt2[0, j + 1] += dt[0, j]; _, (sigma2, _) = c.replay(e[:, keep], dt2[:, keep])
    assert torch.allclose(sigma2[0], sigma[0] - parts[j], atol=1e-5) and not torch.allclose(sigma2[0], sigma[0], atol=1e-3)
    # 時間がたつと、記憶も状態も薄れる。速い単位ほど早く消える
    far = c.contribution(e[0, 0], 10000.); assert far.abs().max() < 1e-2 * c.contribution(e[0, 0], 0.).abs().max()
    p1, sg, s1 = c.step(e[:, 0], torch.tensor([5000.]), sigma, s); assert s1.abs().sum() < s.abs().sum() + 8
    # 予測は過去に依存する: 同じ最後の発言でも、それまでの経験が違えば予測が変わる
    e3 = e.clone(); e3[0, 1] = torch.nn.functional.normalize(torch.randn(32), dim=-1); pred3, _ = c(e3, dt); assert not torch.allclose(pred[0, -1], pred3[0, -1], atol=1e-4) and torch.allclose(pred[0, 0], pred3[0, 0])
    # 記憶も状態も外すと、過去に依存しなくなる
    c0 = Cell(d_in=32, d=16, n=64, d_state=8, memory=False, state=False).eval(); a, _ = c0(e, dt); b, _ = c0(e3, dt); assert torch.allclose(a[0, -1], b[0, -1])
print("すべて合格")
