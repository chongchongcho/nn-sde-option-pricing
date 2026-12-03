# -*- coding: utf-8 -*-
"""构建 option_pricing_project.ipynb（直接写 JSON, 不依赖 nbformat）"""
import json

CELLS = []
def md(src): CELLS.append(("markdown", src))
def code(src): CELLS.append(("code", src))

# ============================================================
md("""# Option Pricing with SDE-Embedded Neural Networks — Real-Data Experiments
**CSI 300 ETF (510300) options, walk-forward train/test protocol**

This notebook is self-contained: all data are in `data/`, all outputs are written to `outputs/`.

**Design rules (per revision requirements):**
1. NN input = **time τ + the raw daily log-return sequence** over a 63-trading-day window. **Inside the Monte-Carlo simulation the window rolls**: after each Euler step the newly simulated return enters the window (rescaled by 1/sqrt(dt) so simulated weekly entries share the annualized scale of historical daily entries), so the network sees the current simulated price level through the simulated part of the window — per the paper's Eq. (4) and Assumption 2 (sigma_t measurable w.r.t. the price filtration). Volatility at step j is computed *before* absorbing step j's return (adaptedness).
2. **Time-point split**: everything before `SPLIT_DATE` is training (calibration); everything after is testing. Calibration uses **no information after the split** (option prices strictly before split; at test time only contemporaneous market observables — spot, trailing return window — enter as inputs).
3. Risk-free rate = **10-year Chinese government bond yield** (per pricing date, from ChinaBond via akshare, pre-fetched into `data/cgb10y.csv`).
4. BS volatility: **two explicit choices** — trailing realized vol (BS-RV) and train-period-calibrated σ (BS-Cal); no same-day self-calibration.
5. No-arbitrage checks on **dense strike grids** for model prices + traded-grid checks for raw market quotes.
6. Architecture comparison: **FC / CNN / LSTM / Transformer** with identical inputs, identical training protocol; plus two ablations (frozen-window FC, contract-conditional Surf).
7. Discretization: **log-Euler-Maruyama** (exponential Euler) with weekly steps — positivity preserved and the Ito correction enters exactly; antithetic variates for variance reduction.""")

# ============================================================
md("""## 1. Setup & configuration""")
code("""import os, math, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq, minimize_scalar, least_squares
from numpy.polynomial.legendre import leggauss

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(max(1, (os.cpu_count() or 8) - 2))

DATA_DIR = "data"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- global configuration ----
WINDOW       = 63            # trading days of daily log-returns as NN input
SPLIT_DATE   = "2025-11-01"  # before: training/calibration; after: testing
EPOCHS       = 1200          # training epochs per NN architecture (rolling-window models)
EPOCHS_CNN   = 1200          # CNN encoder is re-evaluated every MC step; adjust if compute-bound
EPOCHS_TFM   = 1200          # causal transformer with KV cache
PATHS_TRAIN  = 4096          # MC paths per training step (antithetic: 2048 pairs)
PATHS_EVAL   = 32768         # MC paths for evaluation pricing (antithetic: 16384 pairs)
LR           = 3e-3
SEED_EVAL    = 12345

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 140, "savefig.bbox": "tight"})
print("torch", torch.__version__, "| threads", torch.get_num_threads())""")

# ============================================================
md("""## 2. Load data
- `underlying_510300.csv`: daily closes of the CSI 300 ETF (2019-01 -> 2026-08)
- `option_panel.csv`: 2,537 cleaned option quotes on 37 biweekly pricing dates (standard contracts only, near-the-money filter, per-date 10Y CGB yield as `r`)
- `cgb10y.csv`: 10-year Chinese government bond yield""")
code("""und = pd.read_csv(os.path.join(DATA_DIR, "underlying_510300.csv"), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
und["ret"] = np.log(und["close"] / und["close"].shift(1))
panel = pd.read_csv(os.path.join(DATA_DIR, "option_panel.csv"), parse_dates=["date", "expiry_date"])
cgb = pd.read_csv(os.path.join(DATA_DIR, "cgb10y.csv"), parse_dates=["date"])

dates_all = sorted(panel["date"].unique())
SPLIT = pd.Timestamp(SPLIT_DATE)
train_dates = [d for d in dates_all if d < SPLIT]
test_dates  = [d for d in dates_all if d >= SPLIT]
print(f"pricing dates: {len(dates_all)} | train: {len(train_dates)} ({pd.Timestamp(train_dates[0]).date()} -> {pd.Timestamp(train_dates[-1]).date()})"
      f" | test: {len(test_dates)} ({pd.Timestamp(test_dates[0]).date()} -> {pd.Timestamp(test_dates[-1]).date()})")
print(f"option quotes: train {int((panel['date'] < SPLIT).sum())}, test {int((panel['date'] >= SPLIT).sum())}")
print(f"10Y CGB yield range on pricing dates: {panel['r'].min()*100:.2f}% - {panel['r'].max()*100:.2f}%")

ret_by_date = und.set_index("date")["ret"]
close_by_date = und.set_index("date")["close"]

def price_window(t):
    # raw daily log-returns of the WINDOW trading days ending at t (<= t only)
    r = ret_by_date.loc[:t].dropna().values[-WINDOW:]
    if len(r) < WINDOW:
        r = np.concatenate([np.full(WINDOW - len(r), r.mean() if len(r) else 0.0), r])
    return r.astype(np.float32) * math.sqrt(252.0)   # annualized scale ~ O(0.2)

def spot(t):
    return float(close_by_date.loc[:t].iloc[-1])

def realized_vol(t, n=21):
    r = ret_by_date.loc[:t].dropna().values[-n:]
    return float(np.std(r) * math.sqrt(252.0))

groups = {d: panel[panel["date"] == d].sort_values("T", kind="stable").reset_index(drop=True) for d in dates_all}""")

# ============================================================
md("""## 3. Data overview""")
code("""fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.5), sharex=False)
u = und[und["date"] >= "2024-06-01"]
axes[0].plot(u["date"], u["close"], lw=1.0, color="black")
axes[0].set_title("CSI 300 ETF (510300) close")
rv = und.set_index("date")["ret"].rolling(21).std() * math.sqrt(252) * 100
rv = rv[rv.index >= pd.Timestamp("2024-06-01")]
axes[1].plot(rv.index, rv.values, lw=1.0, color="#9467bd")
axes[1].set_title("21-day realized volatility (%)")
axes[2].plot(cgb["date"], cgb["cgb10y"] * 100, lw=1.0, color="#2ca02c")
axes[2].set_title("10-year CGB yield (%)")
for ax in axes:
    ax.axvline(SPLIT, color="red", ls="--", lw=1.2, alpha=0.7)
axes[0].text(SPLIT, axes[0].get_ylim()[1], " train | test ", color="red", fontsize=9, va="top")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig0_data_overview.png"))
plt.close(fig)
print("saved fig0_data_overview.png")""")

# ============================================================
md("""## 4. Black-Scholes module (two explicit volatility choices)
- **BS-RV**: sigma = trailing 21-day realized volatility at the pricing date (price-history only).
- **BS-Cal**: a single sigma calibrated by MSE on the **training-period** option cross-sections only, then frozen for the test period.
Neither choice uses same-day option prices to price same-day options.""")
code("""def bs_price(S, K, T, r, sig, cp):
    if T <= 0:
        return max(S - K, 0.0) if cp == "C" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if cp == "C":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def bs_iv(price, S, K, T, r, cp):
    try:
        return brentq(lambda s: bs_price(S, K, T, r, s, cp) - price, 1e-4, 3.0, xtol=1e-8, maxiter=200)
    except Exception:
        return np.nan

train_panel = panel[panel["date"] < SPLIT]
def _bs_cal_obj(sig):
    err = [bs_price(r0.spot, r0.strike, r0.T, r0.r, sig, r0.cp) - r0.opt_close
           for r0 in train_panel.itertuples()]
    return float(np.mean(np.square(err)))
res_bs = minimize_scalar(_bs_cal_obj, bounds=(1e-3, 2.0), method="bounded")
BS_CAL_SIGMA = float(res_bs.x)
print(f"BS-Cal sigma (train period only): {BS_CAL_SIGMA:.4f}")

def bs_prices_for_date(t, mode="cal"):
    g = groups[t]
    sig = realized_vol(t, 21) if mode == "rv" else BS_CAL_SIGMA
    return np.array([bs_price(spot(t), K, T, r, sig, c)
                     for K, T, r, c in zip(g["strike"], g["T"], g["r"], g["cp"])])""")

# ============================================================
md("""## 5. Heston module (semi-analytic, train-period calibration)

**Model (risk-neutral):** dS = rS dt + sqrt(v) S dW1,  dv = kappa(theta - v) dt + xi sqrt(v) dW2, corr rho.

**Why semi-analytic is possible:** Heston is an *affine* model, so the conditional characteristic function of log S_T is exponential-affine in v0 with closed-form coefficients C(u,T), D(u,T) (explicit solutions of Riccati ODEs). Option prices follow by Fourier inversion:
C = S P1 - K e^{-rT} P2, with P1, P2 written as integrals of the characteristic function. We use the Albrecher et al. "little trap" rotation to keep the integrand continuous, and 96-point Gauss-Legendre quadrature on [0, 150].

**Calibration:** one global parameter set fitted by least squares on **training-period quotes only**, multi-start (3 starts), then frozen.""")
code("""_X, _W = leggauss(96)
_U = 0.5 * (_X + 1) * 150.0
_WU = 0.5 * 150.0 * _W

def heston_prices(S0, Ks, Ts, r, v0, theta, kappa, xi, rho, cps):
    Ks = np.atleast_1d(Ks).astype(float); Ts = np.atleast_1d(Ts).astype(float)
    cps = np.asarray(cps)
    u = _U[:, None]
    lnK = np.log(Ks)[None, :]; Tv = Ts[None, :]
    def charfun(uu):
        iu = 1j * uu
        d = np.sqrt((kappa - rho * xi * iu) ** 2 + xi ** 2 * (iu + uu ** 2))
        g = (kappa - rho * xi * iu - d) / (kappa - rho * xi * iu + d)
        edT = np.exp(-d * Tv)
        C = kappa * theta / xi ** 2 * ((kappa - rho * xi * iu - d) * Tv - 2 * np.log((1 - g * edT) / (1 - g)))
        D = (kappa - rho * xi * iu - d) / xi ** 2 * (1 - edT) / (1 - g * edT)
        return np.exp(iu * (math.log(S0) + r * Tv) + C + D * v0)
    phi = charfun(u); phi1 = charfun(u - 1j)
    iu = 1j * u
    int1 = np.real(np.exp(-iu * lnK) * phi1 / (iu * S0 * np.exp(r * Tv)))
    int2 = np.real(np.exp(-iu * lnK) * phi / iu)
    P1 = 0.5 + (_WU[:, None] * int1).sum(axis=0) / math.pi
    P2 = 0.5 + (_WU[:, None] * int2).sum(axis=0) / math.pi
    call = S0 * P1 - Ks * np.exp(-r * Ts) * P2
    return np.where(cps == "P", call - S0 + Ks * np.exp(-r * Ts), call)

def calibrate_heston_train():
    by_date = [(d, groups[d]) for d in train_dates]
    def resid(x):
        v0, theta, kappa, xi, rho = x
        errs = []
        for d, g in by_date:
            S0 = spot(d)
            pred = heston_prices(S0, g["strike"].values, g["T"].values, float(g["r"].iloc[0]),
                                 v0, theta, kappa, xi, rho, g["cp"].values)
            errs.append((pred - g["opt_close"].values) / S0)
        return np.concatenate(errs)
    lb = [1e-4, 1e-4, 0.05, 1e-3, -0.999]; ub = [1.0, 1.0, 8.0, 2.0, 0.999]
    best = None
    for x0 in [np.array([0.04, 0.04, 1.5, 0.3, -0.6]),
               np.array([0.02, 0.03, 3.0, 0.5, -0.4]),
               np.array([0.06, 0.05, 1.0, 0.2, -0.8])]:
        rr = least_squares(resid, np.clip(x0, lb, ub), bounds=(lb, ub), max_nfev=80)
        if best is None or rr.cost < best.cost:
            best = rr
    return best.x

t0 = time.time()
HESTON_PARAMS = calibrate_heston_train()
print(f"Heston train-period calibration ({time.time()-t0:.1f}s): "
      f"v0={HESTON_PARAMS[0]:.4f} theta={HESTON_PARAMS[1]:.4f} kappa={HESTON_PARAMS[2]:.3f} "
      f"xi={HESTON_PARAMS[3]:.3f} rho={HESTON_PARAMS[4]:.3f}")

def heston_prices_for_date(t):
    g = groups[t]
    return heston_prices(spot(t), g["strike"].values, g["T"].values, float(g["r"].iloc[0]),
                         *HESTON_PARAMS, g["cp"].values)""")
print("part1 cells:", len(CELLS))

# save partial
import pathlib
pathlib.Path("_cells_part1.json").write_text(json.dumps(CELLS, ensure_ascii=False), encoding="utf-8")
