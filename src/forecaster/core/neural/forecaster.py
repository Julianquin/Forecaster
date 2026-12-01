"""Entrenador global para las arquitecturas neuronales (API compatible con GlobalMLForecaster).

    nf = NeuralForecaster("NHITS", h=28, input_size=56, exog=["price_index", "promo"],
                          hist_exog=["oil"], static=["store"], device="auto")
    nf.fit(df); fc = nf.predict(28, X_df=futuro)
    fc = nf.forecast(df, 28, X_df=futuro, level=[80, 95])   # intervalos conformales

- Exógenas: `exog` (conocidas a futuro), `hist_exog` (solo pasado), `static` (one-hot).
  El calendario (día de la semana, mes) se agrega como exógena futura cíclica (sin/cos).
- Escalado por ventana (media/desv. de la entrada) con piso por serie para intermitentes.
- Muestreo aleatorio de ventanas de todas las series; parada temprana con los últimos h
  puntos de cada serie como validación.
- `device`: "auto" | "cpu" | "cuda" | "mps"; `precision="bf16"` usa autocast en GPU.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from forecaster.core.device import resolve_device
from forecaster.core.ml import GlobalMLForecaster
from forecaster.core.utils import future_dates

CYCLIC = {
    "dayofweek": (lambda d: d.dayofweek, 7),
    "month": (lambda d: d.month - 1, 12),
    "hour": (lambda d: d.hour, 24),
    "dayofmonth": (lambda d: d.day - 1, 31),
}


class NeuralForecaster(GlobalMLForecaster):
    def __init__(
        self,
        model: str = "NHITS",
        h: int = 28,
        input_size: int | None = None,
        freq="D",
        exog=None,
        hist_exog=None,
        static=None,
        date_features=("dayofweek", "month"),
        loss: str = "mae",
        max_steps: int = 1000,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        val_check_steps: int = 100,
        early_stop_patience: int = 5,
        device: str = "auto",
        precision: str = "32",
        seed: int = 0,
        nonnegative: bool = True,
        alias: str | None = None,
        verbose: bool = False,
        **model_kwargs,
    ):
        self.arch = model
        self.h = h
        self.L = input_size or 2 * h
        self.freq = freq
        self.exog = list(exog or [])
        self.hist_exog = list(hist_exog or [])
        self.static = list(static or [])
        self.date_features = [] if isinstance(freq, int) else list(date_features)
        self.loss, self.max_steps, self.batch_size = loss, max_steps, batch_size
        self.lr, self.val_check_steps = learning_rate, val_check_steps
        self.patience = early_stop_patience
        self.device_req, self.precision, self.seed = device, precision, seed
        self.nonnegative, self.verbose = nonnegative, verbose
        self.alias = alias or model
        self.model_kwargs = model_kwargs
        self.pred_features_ = None

    # ------------------------------------------------------------------ datos
    def _cyc(self, ds) -> np.ndarray:
        d = pd.DatetimeIndex(ds)
        cols = []
        for f in self.date_features:
            fn, period = CYCLIC[f]
            v = np.asarray(fn(d), dtype=float)
            cols += [np.sin(2 * np.pi * v / period), np.cos(2 * np.pi * v / period)]
        return np.column_stack(cols) if cols else np.zeros((len(d), 0))

    def _futr_matrix(self, g: pd.DataFrame) -> np.ndarray:
        parts = [self._cyc(g["ds"])]
        if self.exog:
            parts.append((g[self.exog].to_numpy(float) - self._fmu) / self._fsd)
        return np.column_stack(parts) if parts else np.zeros((len(g), 0))

    def _prepare(self, df: pd.DataFrame):
        L = self.L
        Ys, Ms, Fs, Hs, sid, offsets, lengths = [], [], [], [], [], [], []
        off = 0
        for i, (_uid, g) in enumerate(df.groupby("unique_id", sort=True)):
            n = len(g)
            y = g["y"].to_numpy(float)
            f = self._futr_matrix(g)
            hx = (
                (g[self.hist_exog].to_numpy(float) - self._hmu) / self._hsd
                if self.hist_exog
                else np.zeros((n, 0))
            )
            Ys.append(np.r_[np.zeros(L), y])
            Ms.append(np.r_[np.zeros(L), np.ones(n)])
            Fs.append(np.vstack([np.zeros((L, f.shape[1])), f]))
            Hs.append(np.vstack([np.zeros((L, hx.shape[1])), np.nan_to_num(hx)]))
            sid.append(np.full(n + L, i))
            offsets.append(off)
            lengths.append(n + L)
            off += n + L
        return (
            np.concatenate(Ys),
            np.concatenate(Ms),
            np.vstack(Fs),
            np.vstack(Hs),
            np.array(offsets),
            np.array(lengths),
        )

    def _static_onehot(self, df: pd.DataFrame) -> np.ndarray:
        first = df.groupby("unique_id", sort=True)[self.static].first() if self.static else None
        cols = []
        for c in self.static:
            cats = self.static_categories_[c]
            v = first[c].astype(str).map({k: j for j, k in enumerate(cats)}).fillna(-1).to_numpy()
            oh = np.zeros((len(first), len(cats)))
            ok = v >= 0
            oh[np.where(ok)[0], v[ok].astype(int)] = 1
            cols.append(oh)
        n_ids = df["unique_id"].nunique()
        return np.column_stack(cols) if cols else np.zeros((n_ids, 0))

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> NeuralForecaster:
        import torch

        from forecaster.core.neural.models import ARCHITECTURES

        missing = [c for c in self.exog + self.hist_exog + self.static if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas: {missing}")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.device = resolve_device(self.device_req)
        df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
        self.static_categories_ = {c: sorted(df[c].astype(str).unique()) for c in self.static}
        self._fmu = df[self.exog].mean().to_numpy(float) if self.exog else None
        self._fsd = df[self.exog].std().replace(0, 1).to_numpy(float) if self.exog else None
        self._hmu = df[self.hist_exog].mean().to_numpy(float) if self.hist_exog else None
        self._hsd = (
            df[self.hist_exog].std().replace(0, 1).to_numpy(float) if self.hist_exog else None
        )
        self.ids_ = np.sort(df["unique_id"].unique())
        self.scales_ = (
            df.groupby("unique_id")["y"]
            .apply(lambda s: s.abs().mean())
            .reindex(self.ids_)
            .replace(0, 1.0)
            .rename("scale")
        )
        Y, M, Fm, H, offsets, lengths = self._prepare(df)
        S = self._static_onehot(df)
        L, h = self.L, self.h
        # orígenes válidos: ventana completa dentro de la serie y >= min(L, 7) datos reales
        min_real = min(L, 7)
        starts, val_starts, s_of = [], [], []
        for i, (o, n) in enumerate(zip(offsets, lengths, strict=True)):
            first = o + min_real  # entrada [start, start+L) con >= min_real reales
            last = o + n - (L + h)
            if last < first:
                continue
            val_starts.append(last)
            tr_last = last - h if self.patience else last
            if tr_last >= first:
                rng_ = np.arange(first, tr_last + 1)
                starts.append(rng_)
                s_of.append(np.full(len(rng_), i))
        if not starts:
            raise ValueError("Series demasiado cortas para input_size + h")
        starts = np.concatenate(starts)
        val_starts = np.array(val_starts)
        sid = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
        dev = self.device
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        self._t = {
            "Y": T(Y),
            "M": T(M),
            "F": T(Fm),
            "H": T(H),
            "S": T(S),
            "sid": torch.as_tensor(sid, device=dev),
            "scale": T(self.scales_.to_numpy()),
        }
        nh, nf, ns = H.shape[1], Fm.shape[1], S.shape[1]
        self.net_ = ARCHITECTURES[self.arch](L, h, nh, nf, ns, **self.model_kwargs).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, [int(self.max_steps * 0.5), int(self.max_steps * 0.75)], 0.5
        )
        lossf = {
            "mae": torch.nn.functional.l1_loss,
            "mse": torch.nn.functional.mse_loss,
            "huber": torch.nn.functional.huber_loss,
        }[self.loss]
        amp = dev == "cuda" and self.precision == "bf16"
        best, best_state, bad = np.inf, None, 0
        for step in range(1, self.max_steps + 1):
            self.net_.train()
            b = torch.as_tensor(rng.choice(starts, self.batch_size), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                pred, target = self._forward_batch(b)
                loss = lossf(pred.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
            opt.step()
            sched.step()
            if self.patience and (step % self.val_check_steps == 0 or step == self.max_steps):
                vl = self._val_loss(torch.as_tensor(val_starts, device=dev), lossf)
                if self.verbose:
                    print(f"step {step} train {loss.item():.4f} val {vl:.4f}")
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = copy.deepcopy(self.net_.state_dict())
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.steps_trained_ = step
        self._last = df.groupby("unique_id").tail(L)
        self._fitted = df[["unique_id", "ds", "y"]].iloc[:0].assign(**{self.alias: []})
        self._static_mat = S
        return self

    def _window(self, b):
        import torch

        L, h, t = self.L, self.h, self._t
        idx = b[:, None] + torch.arange(L + h, device=b.device)[None, :]
        y_all, m_all = t["Y"][idx], t["M"][idx]
        y_in, m_in = y_all[:, :L], m_all[:, :L]
        cnt = m_in.sum(1, keepdim=True).clamp(min=1)
        mu = (y_in * m_in).sum(1, keepdim=True) / cnt
        sd = torch.sqrt(((y_in - mu) ** 2 * m_in).sum(1, keepdim=True) / cnt)
        floor = 0.1 * t["scale"][t["sid"][b]].unsqueeze(1)
        sd = torch.maximum(sd, floor)
        y_in = (y_in - mu) / sd * m_in
        return idx, y_all, y_in, m_in, mu, sd

    def _forward_batch(self, b):
        idx, y_all, y_in, m_in, mu, sd = self._window(b)
        L, t = self.L, self._t
        stat = t["S"][t["sid"][b]]
        pred = self.net_(y_in, m_in, t["H"][idx[:, :L]], t["F"][idx], stat)
        target = (y_all[:, L:] - mu) / sd
        return pred, target

    def _val_loss(self, vb, lossf) -> float:
        import torch

        self.net_.eval()
        with torch.no_grad():
            pred, target = self._forward_batch(vb)
            return float(lossf(pred.float(), target))

    # ------------------------------------------------------------------ predict
    def predict(self, h: int | None = None, X_df: pd.DataFrame | None = None) -> pd.DataFrame:
        import torch

        h = h or self.h
        if h > self.h:
            raise ValueError(f"Entrenado para h={self.h}; se pidió {h}")
        if self.exog and X_df is None:
            raise ValueError(f"Se requiere X_df con columnas futuras {self.exog}")
        L, H = self.L, self.h
        Xi = X_df.set_index(["unique_id", "ds"]) if X_df is not None else None
        ys, ms, fs, hs, futs = [], [], [], [], {}
        for uid, g in self._last.groupby("unique_id", sort=True):
            n = len(g)
            fut = future_dates(g["ds"].iloc[-1], H, self.freq)
            futs[uid] = fut
            fg = pd.DataFrame({"ds": fut})
            if self.exog:
                rows = Xi.reindex(pd.MultiIndex.from_product([[uid], fut]))
                vals = rows[self.exog].to_numpy(float)
                if np.isnan(vals[:h]).any():
                    raise ValueError(f"X_df incompleto para {uid}")
                # si h < H se repite el último valor conocido para completar la red
                vals = pd.DataFrame(vals).ffill().to_numpy()
                for j, c in enumerate(self.exog):
                    fg[c] = vals[:, j]
            pad = L - n
            ys.append(np.r_[np.zeros(pad), g["y"].to_numpy(float)])
            ms.append(np.r_[np.zeros(pad), np.ones(n)])
            f = np.vstack([self._futr_matrix(g), self._futr_matrix(fg)])
            fs.append(np.vstack([np.zeros((pad, f.shape[1])), f]))
            hx = (
                (g[self.hist_exog].to_numpy(float) - self._hmu) / self._hsd
                if self.hist_exog
                else np.zeros((n, 0))
            )
            hs.append(np.vstack([np.zeros((pad, hx.shape[1])), np.nan_to_num(hx)]))
        dev = self.device
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa
        y, m = T(ys), T(ms)
        cnt = m.sum(1, keepdim=True).clamp(min=1)
        mu = (y * m).sum(1, keepdim=True) / cnt
        sd = torch.sqrt(((y - mu) ** 2 * m).sum(1, keepdim=True) / cnt)
        sd = torch.maximum(sd, 0.1 * self._t["scale"].unsqueeze(1))
        self.net_.eval()
        with torch.no_grad():
            out = self.net_((y - mu) / sd * m, m, T(hs), T(fs), T(self._static_mat))
            pred = (out * sd + mu).float().cpu().numpy()[:, :h]
        if self.nonnegative:
            pred = np.maximum(pred, 0)
        return pd.DataFrame(
            {
                "unique_id": np.repeat(self.ids_, h),
                "ds": np.concatenate([np.asarray(futs[u])[:h] for u in self.ids_]),
                self.alias: pred.ravel(),
            }
        )
