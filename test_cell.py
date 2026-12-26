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
# 有界型の状態は、どれだけ頻繁に入力が来ても −1〜1 に収まる。加算型は、入力の頻度しだいで大きくなる (上限は 1/(1−減衰))
many = torch.nn.functional.normalize(torch.randn(1, 300, 32), dim=-1); quick = torch.full((1, 300), .01)
with torch.no_grad():
    ca = Cell(d_in=32, d=16, n=64, d_state=8, bounded=False).eval(); ca.load_state_dict(c.state_dict()); sa = ca.replay(many, quick)[1][1]; cb = c; sb = cb.replay(many, quick)[1][1]
    assert sb.abs().max() <= 1 and torch.allclose(cb(many, quick)[0], cb.replay(many, quick)[0], atol=1e-5)
    bound = 1 / (1 - torch.exp(-.01 * c.state_rate.exp())); assert (sa.abs() <= bound + 1e-3).all() and sa.abs().max() > sb.abs().max()

# 個体の学習重み: 学習前は共通基盤と同じ。学習すると変わる。同じ経験からは同じ重みができる
from kohaku.personal import Personal
torch.manual_seed(1); pool = torch.nn.functional.normalize(torch.randn(40, 32), dim=-1); ids = list(range(T)); p = Personal(c, rank=2)
with torch.no_grad(): assert torch.allclose(p.cell()(e, dt)[0], pred, atol=1e-6)
p.learn(e[0], dt[0], ids, pool, steps=5); w1 = {k: v.clone() for k, v in p.weights().items()}
with torch.no_grad(): assert not torch.allclose(p.cell()(e, dt)[0], pred, atol=1e-4)
assert all(torch.equal(v, w1[k]) for k, v in Personal(c, rank=2).learn(e[0], dt[0], ids, pool, steps=5).weights().items())
# 出来事を消して学習し直した重みは、その出来事を最初から経験しなかった個体の重みと同じ (消した経験は重みに残らない)
keep = [t for t in range(T) if t != 2]; dt2 = dt.clone(); dt2[0, 3] += dt[0, 2]
p.learn(e[0, keep], dt2[0, keep], keep, pool, steps=5); never = Personal(c, rank=2).learn(e[0, keep], dt2[0, keep], keep, pool, steps=5)
assert all(torch.equal(v, never.weights()[k]) for k, v in p.weights().items()) and any(not torch.equal(v, w1[k]) for k, v in p.weights().items()) and p.history["ids"] == keep
assert all(torch.equal(v, dict(c.named_parameters())[k]) for k, v in c.state_dict().items()) and p.size() < sum(x.numel() for x in c.parameters())      # 共通基盤は変わらない
print("すべて合格")
