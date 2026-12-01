"""Arquitecturas neuronales con exógenas (familia C). Todas comparten la firma:

    forward(y, mask, hist, futr, stat) -> (B, h)
      y     (B, L)        historia escalada de la serie
      mask  (B, L)        1 = dato observado, 0 = relleno (series cortas)
      hist  (B, L, nh)    exógenas históricas (solo pasado)
      futr  (B, L+h, nf)  exógenas futuras (pasado + horizonte)
      stat  (B, ns)       estáticas (one-hot)

Implementaciones propias, inspiradas en los papers (no en código de terceros):
MLP · NBEATSx (Olivares et al. 2022) · NHITS (Challu et al. 2023) · TiDE (Das et al. 2023)
· LSTM / GRU con decodificador MLP (estilo MQ-RNN, Wen et al. 2017) · TSMixerx (Chen et al. 2023).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _mlp(i, hidden, o, layers=2, dropout=0.0):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
        d = hidden
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def _flat_inputs(y, mask, hist, futr, stat):
    B = y.shape[0]
    return torch.cat([y, mask, hist.reshape(B, -1), futr.reshape(B, -1), stat], dim=1)


class _Base(nn.Module):
    def __init__(self, L, h, nh, nf, ns):
        super().__init__()
        self.L, self.h, self.nh, self.nf, self.ns = L, h, nh, nf, ns
        self.n_flat = 2 * L + L * nh + (L + h) * nf + ns


class MLP(_Base):
    def __init__(self, L, h, nh, nf, ns, hidden=256, layers=2, dropout=0.1):
        super().__init__(L, h, nh, nf, ns)
        self.net = _mlp(self.n_flat, hidden, h, layers, dropout)

    def forward(self, y, mask, hist, futr, stat):
        return self.net(_flat_inputs(y, mask, hist, futr, stat))


class _NBlock(nn.Module):
    def __init__(self, n_in, L, n_fc, hidden, layers, pool=1):
        super().__init__()
        self.pool = pool
        self.net = _mlp(n_in, hidden, L + n_fc, layers)
        self.L = L

    def forward(self, x):
        th = self.net(x)
        return th[:, : self.L], th[:, self.L :]


class NBEATSx(_Base):
    """Bloques MLP con backcast/forecast residuales; las exógenas entran en cada bloque."""

    def __init__(self, L, h, nh, nf, ns, hidden=256, layers=2, n_blocks=3):
        super().__init__(L, h, nh, nf, ns)
        n_ex = self.n_flat - L
        self.blocks = nn.ModuleList(
            [_NBlock(L + n_ex, L, h, hidden, layers) for _ in range(n_blocks)]
        )

    def forward(self, y, mask, hist, futr, stat):
        B = y.shape[0]
        ex = torch.cat([mask, hist.reshape(B, -1), futr.reshape(B, -1), stat], 1)
        res, fc = y, 0.0
        for blk in self.blocks:
            back, f = blk(torch.cat([res, ex], 1))
            res = res - back
            fc = fc + f
        return fc


class NHITS(_Base):
    """N-BEATS jerárquico: cada bloque ve la entrada sub-muestreada (pooling) y produce pocos
    puntos que se interpolan al horizonte -> especializa bloques en baja/alta frecuencia."""

    def __init__(
        self, L, h, nh, nf, ns, hidden=256, layers=2, pools=(4, 2, 1), downsample=(4, 2, 1)
    ):
        super().__init__(L, h, nh, nf, ns)
        n_ex = self.n_flat - L
        self.pools = pools
        self.n_out = [max(1, h // d) for d in downsample]
        self.blocks = nn.ModuleList()
        for p, n_out in zip(pools, self.n_out, strict=True):
            L_p = -(-L // p)
            self.blocks.append(_NBlock(L_p + n_ex, L, n_out, hidden, layers))

    def forward(self, y, mask, hist, futr, stat):
        B = y.shape[0]
        ex = torch.cat([mask, hist.reshape(B, -1), futr.reshape(B, -1), stat], 1)
        res, fc = y, 0.0
        for p, blk in zip(self.pools, self.blocks, strict=True):
            x = F.max_pool1d(res.unsqueeze(1), p, p, ceil_mode=True).squeeze(1) if p > 1 else res
            back, f = blk(torch.cat([x, ex], 1))
            if f.shape[1] != self.h:
                f = F.interpolate(
                    f.unsqueeze(1), size=self.h, mode="linear", align_corners=True
                ).squeeze(1)
            res = res - back
            fc = fc + f
        return fc


class _ResBlock(nn.Module):
    def __init__(self, i, hidden, o, dropout=0.1):
        super().__init__()
        self.dense = nn.Sequential(
            nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, o), nn.Dropout(dropout)
        )
        self.skip = nn.Linear(i, o)
        self.norm = nn.LayerNorm(o)

    def forward(self, x):
        return self.norm(self.dense(x) + self.skip(x))


class TiDE(_Base):
    """Codificador-decodificador denso: proyecta exógenas futuras por paso, codifica todo,
    decodifica h vectores y un decodificador temporal combina cada uno con su exógena."""

    def __init__(self, L, h, nh, nf, ns, hidden=256, dec_dim=16, proj_dim=4, n_enc=2, dropout=0.1):
        super().__init__(L, h, nh, nf, ns)
        self.proj = _ResBlock(nf, hidden // 4, proj_dim, dropout) if nf else None
        pf = proj_dim if nf else 0
        n_in = 2 * L + L * nh + (L + h) * pf + ns
        enc = [_ResBlock(n_in, hidden, hidden, dropout)]
        enc += [_ResBlock(hidden, hidden, hidden, dropout) for _ in range(n_enc - 1)]
        self.encoder = nn.Sequential(*enc)
        self.decoder = _ResBlock(hidden, hidden, h * dec_dim, dropout)
        self.temporal = _ResBlock(dec_dim + pf, hidden // 4, 1, dropout)
        self.lookback = nn.Linear(L, h)
        self.dec_dim, self.pf = dec_dim, pf

    def forward(self, y, mask, hist, futr, stat):
        B = y.shape[0]
        pfut = self.proj(futr) if self.proj is not None else futr[..., :0]
        x = torch.cat([y, mask, hist.reshape(B, -1), pfut.reshape(B, -1), stat], 1)
        dec = self.decoder(self.encoder(x)).reshape(B, self.h, self.dec_dim)
        tin = torch.cat([dec, pfut[:, -self.h :, :]], 2)
        return self.temporal(tin).squeeze(-1) + self.lookback(y)


class _RNN(_Base):
    cell = nn.LSTM

    def __init__(self, L, h, nh, nf, ns, hidden=128, layers=2, dropout=0.1, dec_hidden=64):
        super().__init__(L, h, nh, nf, ns)
        self.rnn = self.cell(
            2 + nh + nf + ns,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dec = _mlp(hidden + nf + ns + h, dec_hidden, 1, 2)

    def forward(self, y, mask, hist, futr, stat):
        B, L = y.shape
        s_rep = stat.unsqueeze(1).expand(B, L, self.ns)
        x = torch.cat([y.unsqueeze(-1), mask.unsqueeze(-1), hist, futr[:, :L, :], s_rep], 2)
        out, _ = self.rnn(x)
        ctx = out[:, -1, :]
        # decodificador por paso: contexto + exógena futura del paso + estáticas + one-hot paso
        steps = torch.eye(self.h, device=y.device).unsqueeze(0).expand(B, self.h, self.h)
        din = torch.cat(
            [
                ctx.unsqueeze(1).expand(B, self.h, ctx.shape[1]),
                futr[:, L:, :],
                stat.unsqueeze(1).expand(B, self.h, self.ns),
                steps,
            ],
            2,
        )
        return self.dec(din).squeeze(-1)


class LSTM(_RNN):
    cell = nn.LSTM


class GRU(_RNN):
    cell = nn.GRU


class _MixBlock(nn.Module):
    def __init__(self, T, C, hidden, dropout):
        super().__init__()
        self.tnorm, self.fnorm = nn.LayerNorm(C), nn.LayerNorm(C)
        self.time = nn.Sequential(nn.Linear(T, T), nn.ReLU(), nn.Dropout(dropout))
        self.feat = nn.Sequential(
            nn.Linear(C, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, C),
            nn.Dropout(dropout),
        )

    def forward(self, x):  # x (B, T, C)
        x = x + self.time(self.tnorm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.feat(self.fnorm(x))


class TSMixerx(_Base):
    """Mezcla MLP alternando eje temporal y eje de variables; las exógenas futuras se mezclan
    tras proyectar el pasado al horizonte."""

    def __init__(self, L, h, nh, nf, ns, hidden=64, n_blocks=2, dropout=0.1):
        super().__init__(L, h, nh, nf, ns)
        C = 2 + nh + nf + ns
        self.past = nn.Sequential(*[_MixBlock(L, C, hidden, dropout) for _ in range(n_blocks)])
        self.to_h = nn.Linear(L, h)
        C2 = C + nf + ns
        self.fut = nn.Sequential(*[_MixBlock(h, C2, hidden, dropout) for _ in range(n_blocks)])
        self.out = nn.Linear(C2, 1)

    def forward(self, y, mask, hist, futr, stat):
        B, L = y.shape
        s = stat.unsqueeze(1)
        x = torch.cat(
            [y.unsqueeze(-1), mask.unsqueeze(-1), hist, futr[:, :L, :], s.expand(B, L, self.ns)], 2
        )
        z = self.to_h(self.past(x).transpose(1, 2)).transpose(1, 2)  # (B, h, C)
        z = torch.cat([z, futr[:, L:, :], s.expand(B, self.h, self.ns)], 2)
        return self.out(self.fut(z)).squeeze(-1)


ARCHITECTURES = {
    "MLP": MLP,
    "NBEATSx": NBEATSx,
    "NHITS": NHITS,
    "TiDE": TiDE,
    "LSTM": LSTM,
    "GRU": GRU,
    "TSMixerx": TSMixerx,
}
