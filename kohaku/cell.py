"""経験から学習する個体の核 (PyTorch)。v0.2.1 の「手で決めた数値」を、学習される重みに置き換える試み。

出来事 (発言の埋め込みと、前の出来事からの経過時間) を1つずつ受け取り、次に相手が言うことを予測するように学習する。
3つの仕組みを組み合わせている。

1. 結びつきの記憶 (BDH の線形注意 = シナプスの状態)
   入力を N 次元に広げて ReLU で疎な正の活動 k にする。出来事ごとに、k と発言の埋め込み e の結びつき (外積) を行列 σ に足し込み、
   今の活動で読み出す: y = k·σ。読み出したもの (過去の発言の、重みつきの和) は、内部の表現に混ぜるほか、予測にも直接足す。softmax を使わない足し算なので、ある出来事の分を引けば、その記憶だけを正確に消せる。
   BDH は位置を回転で表すが、ここでは実際の経過時間で減衰させる。減衰の速さは単位ごとに学習する。
2. 遅い状態 (Recurloop の Injection = 漏れのある積分)
   s ← s·exp(−経過時間·速さ) + B·入力。速さと B を学習する。v0.2.1 の感情 (半減期で減り、特徴で動く) と同じ形。
   既定は有界型 (leak を参照)。加算型は、入力が続くと状態が数百の大きさまで膨らむことを実測したため、既定から外した。
3. ゲート (Recurloop の feedback)
   今の入力から計算したゲートで、遅い状態をどれだけ効かせるかを決める。

状態 (σ と s) は保存しない。出来事の記録を最初からたどって毎回計算し直す。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Cell(nn.Module):
    def __init__(self, d_in=1024, d=256, n=2048, d_state=64, memory=True, state=True, bounded=True, dropout=.1):
        super().__init__()
        self.d_in, self.d, self.n, self.d_state, self.use_memory, self.use_state, self.bounded = d_in, d, n, d_state, memory, state, bounded
        w = lambda *shape: nn.Parameter(torch.randn(*shape) * .02)
        self.proj = nn.Linear(d_in, d, bias=False)                       # 埋め込み → 内部の表現 x
        self.encoder, self.encoder_v, self.decoder = w(d, n), w(d, n), w(n, d)         # BDH: x → 疎な活動、思い出したもの → 疎な活動、活動 → x
        # 記憶の減衰の速さ (1/時間)。単位ごとに違う時間の幅を持たせる: 半減期が約1時間〜約40日
        self.mem_rate = nn.Parameter(torch.log(math.log(2) / torch.logspace(0, 3, n)))
        self.state_rate = nn.Parameter(torch.log(math.log(2) / torch.logspace(0, 3, d_state)))   # Recurloop の A_log
        self.state_in = w(d, d_state)                                    # Recurloop の B
        self.state_out, self.gate = nn.Linear(d_state, d, bias=False), nn.Linear(d, d)           # Recurloop の U と G
        self.out = nn.Linear(d, d_in, bias=False)                        # 次の出来事の埋め込みの予測
        self.direct = nn.Parameter(torch.ones(()))                       # 思い出した発言そのものを、予測にどれだけ直接足すか
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def ln(x):
        return F.layer_norm(x, x.shape[-1:])

    def leak(self, s, x, dt):
        """遅い状態の更新。加算型: s·減衰 + u (大きさは入力の頻度しだいで、上限は 1/(1−減衰))。
        有界型 (bounded): s·減衰 + u·(1 − |s·減衰|)。v0.2.1 の感情の「引き上げる」と同じ形で、常に −1〜1 に収まる"""
        s = s * torch.exp(-dt[:, None] * self.state_rate.exp()); u = torch.tanh(x @ self.state_in)
        return s + u * (1 - s.abs()) if self.bounded else s + u

    # ── 1つの出来事 ──
    def encode(self, e):
        """埋め込み → (内部の表現 x, 疎な活動 k)"""
        x = self.ln(self.proj(e)); return x, F.relu(x @ self.encoder)

    def step(self, e, dt, sigma, s):
        """出来事を1つ進める。e: (B, d_in)、dt: (B,) 前の出来事からの時間。sigma: (B, n, d_in)、s: (B, d_state) → (次の予測, sigma, s)"""
        x, k = self.encode(e); h = x; recalled = 0.
        if self.use_memory:
            sigma = sigma * torch.exp(-dt[:, None] * self.mem_rate.exp())[:, :, None]            # 時間がたった分だけ薄れる
            y_e = torch.einsum("bn,bnd->bd", k, sigma)                                            # 今の活動で読み出す (自分自身はまだ入っていない)。発言の埋め込みの重みつきの和
            h, recalled = self.recall(h, k, y_e)
            sigma = sigma + k[:, :, None] * e[:, None, :]                                         # 活動と、発言の埋め込みの結びつきを足し込む
        if self.use_state:
            s = self.leak(s, x, dt)
            h = h + .3 * self.ln(self.state_out(s) * torch.sigmoid(self.gate(x)))
        return F.normalize(self.out(self.ln(h)) + recalled, dim=-1), sigma, s

    def recall(self, h, k, y_e):
        """思い出したもの y_e を、内部の表現に混ぜる (BDH: 今の入力と思い出したものの両方で活動した単位だけが効く)。予測に直接足す分も返す"""
        y = self.ln(self.proj(y_e))
        return h + self.ln(self.drop(k * F.relu(y @ self.encoder_v)) @ self.decoder), self.direct * F.normalize(y_e, dim=-1, eps=1e-6)

    def init(self, batch, device=None):
        device = device or self.proj.weight.device
        return torch.zeros(batch, self.n, self.d_in, device=device), torch.zeros(batch, self.d_state, device=device)

    # ── 出来事の列 ──
    def forward(self, e, dt):
        """e: (B, T, d_in)、dt: (B, T)。各時点での「次の出来事の予測」(B, T, d_in) を返す。
        step を順に呼ぶのと同じ結果を、記憶の行列を作らずに計算する (BDH の実装と同じ、注意の形)。学習にはこちらを使う"""
        B, T, _ = e.shape; x, k = self.encode(e); h = x; recalled = 0.
        if self.use_memory:
            tau = dt.cumsum(1); age = (tau[:, :, None] - tau[:, None, :]).clamp(min=0)                      # (B, T, T) 出来事 s から t までの時間
            fade = torch.exp(-age[..., None] * self.mem_rate.exp())                                        # (B, T, T, n)
            score = torch.einsum("btn,bsn,btsn->bts", k, k, fade).tril(-1)                                 # 自分より前の出来事だけ
            h, recalled = self.recall(h, k, score @ e)
        if self.use_state:
            s, ss = torch.zeros(B, self.d_state, device=e.device), []
            for t in range(T):
                s = self.leak(s, x[:, t], dt[:, t]); ss.append(s)
            h = h + .3 * self.ln(self.state_out(torch.stack(ss, 1)) * torch.sigmoid(self.gate(x)))
        return F.normalize(self.out(self.ln(h)) + recalled, dim=-1), None

    def replay(self, e, dt):
        """出来事を1つずつ進める (step の繰り返し)。予測と、最後の状態 (記憶の行列 σ、遅い状態 s) を返す"""
        sigma, s = self.init(e.shape[0], e.device); out = []
        for t in range(e.shape[1]):
            p, sigma, s = self.step(e[:, t], dt[:, t], sigma, s); out.append(p)
        return torch.stack(out, 1), (sigma, s)

    # ── 記憶を、出来事ごとの寄与の足し算として見る ──
    def contribution(self, e, age):
        """1つの出来事が、今の記憶の行列に占める分。e: (d_in,)、age: その出来事からの経過時間"""
        _, k = self.encode(e[None]); return (k[0] * torch.exp(-age * self.mem_rate.exp()))[:, None] * e[None, :]


def info_nce(pred, target, temp=.05, mask=None):
    """pred: (M, d)、target: (M, d)。M個の予測それぞれについて、M個の候補の中から正しい次の出来事を当てる"""
    logits = pred @ F.normalize(target, dim=-1).T / temp
    if mask is not None: logits = logits.masked_fill(mask, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


class GRUBaseline(nn.Module):
    """比べる相手: ふつうの再帰型ネットワーク。経過時間は入力に足す"""
    def __init__(self, d_in=1024, d=256, dropout=.1):
        super().__init__(); self.proj = nn.Linear(d_in, d, bias=False); self.rnn = nn.GRU(d + 1, d, batch_first=True); self.out = nn.Linear(d, d_in, bias=False); self.drop = nn.Dropout(dropout)

    def forward(self, e, dt):
        x = F.layer_norm(self.proj(e), (self.proj.out_features,)); h, _ = self.rnn(torch.cat([x, torch.log1p(dt)[..., None]], -1))
        return F.normalize(self.out(self.drop(h)), dim=-1), None
