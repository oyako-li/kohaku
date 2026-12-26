"""個体の学習重み。重みを4つの層に分ける。

  共通基盤の重み   Cell。たくさんの相手のデータで学習した「生まれつき」。個体ごとには変えない
  個体の学習重み   Personal (このファイル)。共通基盤への小さな差分。その個体の経験だけで学習する
  結びつきの記憶   Cell の σ。出来事ごとに足し込む
  遅い状態        Cell の s。出来事ごとに動く

個体の学習重みは、「どの出来事で、どの設定で学習したか」(history) から、いつでも同じものを作り直せる。
だから、出来事を消した時は、その出来事を除いて最初から学習し直せば、消した出来事の影響は重みに残らない。
(共通基盤の重みは、その個体の経験を使っていないので、作り直す必要がない。)
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .cell import Cell

LOW_RANK = ("encoder", "encoder_v", "decoder")                           # 大きい行列は、低ランクの差分だけを学習する
FULL = ("mem_rate", "state_rate", "state_in", "direct")                  # 小さいものは、そのまま差分を学習する


class Personal(nn.Module):
    def __init__(self, base: Cell, rank=8):
        super().__init__()
        self.rank, self.history = rank, None; self.__dict__["base"] = base                       # base は登録しない (保存も学習もしない)
        self.a, self.b, self.full = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        self.reset(0)

    def reset(self, seed):
        """差分を0に戻す (= 共通基盤そのまま)。乱数の種が同じなら、いつも同じ初期値"""
        g = torch.Generator().manual_seed(seed); dev = next(self.base.parameters()).device
        for k in LOW_RANK:
            w = getattr(self.base, k); self.a[k] = nn.Parameter(torch.zeros(w.shape[0], self.rank, device=dev)); self.b[k] = nn.Parameter((torch.randn(self.rank, w.shape[1], generator=g) * .02).to(dev))
        for k in FULL: self.full[k] = nn.Parameter(torch.zeros_like(getattr(self.base, k)))

    def weights(self):
        """共通基盤 + 差分"""
        w = {k: v.detach() for k, v in self.base.named_parameters()}
        for k in LOW_RANK: w[k] = w[k] + self.a[k] @ self.b[k]
        for k in FULL: w[k] = w[k] + self.full[k]
        return w

    def forward(self, e, dt):
        return torch.func.functional_call(self.base, self.weights(), (e, dt))

    def cell(self) -> Cell:
        """この個体の重みを持つ Cell を作る (会話や評価に使う)"""
        c = copy.deepcopy(self.base)
        with torch.no_grad(): c.load_state_dict({k: v.detach().clone() for k, v in self.weights().items()})
        return c.eval()

    def learn(self, e, dt, ids, pool, steps=30, lr=3e-3, seed=0):
        """その個体の経験 (出来事の列 e, dt。ids は出来事の番号) で、差分を最初から学習する。pool は「言わなかったこと」の例 (ほかの人の発言)。
        毎回最初から学習するので、同じ経験からは同じ重みができ、経験を除けばその影響も除かれる"""
        self.reset(seed); self.history = dict(ids=list(ids), steps=steps, lr=lr, seed=seed, rank=self.rank); n = e.shape[0]
        if n < 2: return self
        opt = torch.optim.Adam(self.parameters(), lr=lr); was = self.base.training; self.base.eval()          # 少ない経験で学習するので、dropout は使わない
        late = torch.arange(n - 1, device=e.device)[None, :] < torch.arange(n - 1, device=e.device)[:, None]
        for _ in range(steps):
            pred, _ = self(e[None], dt[None]); logits = pred[0, :-1] @ torch.cat([e[1:], pool]).T / .05
            logits[:, :n - 1] = logits[:, :n - 1].masked_fill(late, float("-inf"))                             # 既に言ったことは候補にしない
            loss = F.cross_entropy(logits, torch.arange(n - 1, device=e.device)); opt.zero_grad(); loss.backward(); opt.step()
        self.base.train(was); return self

    def size(self):
        return sum(p.numel() for p in self.parameters())
