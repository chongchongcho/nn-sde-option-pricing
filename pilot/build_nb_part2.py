# -*- coding: utf-8 -*-
"""notebook cells part 2 (v3): rolling-window FC / CNN / LSTM / Transformer + ablations FC-Fix / Surf
   + Heston/BS eval, arbitrage tests, IV surfaces"""
import json, pathlib

CELLS = []
def md(src): CELLS.append(("markdown", src))
def code(src): CELLS.append(("code", src))

# ============================================================
md("""## 6. Neural-network volatility models (rolling-window, paper-faithful)

**Input (per the paper's Eq. 4 / Algorithm 1):** time `tau` + the **raw window of the last 63 daily log-returns**. All window entries are stored on a common annualized scale (a log-return over an interval Delta is divided by sqrt(Delta)), so historical daily entries and simulated weekly entries are commensurable. **Inside the Monte-Carlo simulation the window rolls**: after each Euler step the newly simulated return enters the window, hence the network sees where the simulated path currently stands (the cumulative sum of simulated log-returns equals log(S_tau/S_t)) — no separate moneyness feature is required. Volatility at step j is computed **before** absorbing step j's return, so the vol process is adapted to the price filtration (Assumption 2). All contracts of a pricing date are priced from **one** set of paths under **one** measure, which preserves structural no-arbitrage by construction.

| name | encoder over the return stream | update inside the simulation |
|---|---|---|
| NN-FC | fully-connected encoder on the 63-window | shift buffer, append new return |
| NN-CNN | 1-D conv encoder on the 63-window | shift buffer, append new return |
| NN-LSTM | LSTM cell; hidden state = rolling summary (deep analogue of the GARCH recursion) | one LSTMCell step per new return |
| NN-TFM | causal transformer over the return stream, KV-cached | one new token per new return |
| NN-FC-Fix | **ablation**: window frozen at the pricing date + m = log(S_tau/S_t) (local-vol form) | none |
| NN-Surf | **ablation**: vol conditioned on the contract (log K/S, T) directly | per-contract paths; breaks the single-measure structure |

Discretization: log-Euler-Maruyama with weekly steps; antithetic variates. Training: random-date SGD over **training-period cross-sections only**; loss = MSE between Monte-Carlo prices and market quotes, normalized by S_t^2 (i.e. the pooled MSE over all training-period pricings); gradients flow through the simulation; parameters are frozen for the test period. Weights, training curves and timing metadata are checkpointed to `outputs/models/` (set env `OPP_RETRAIN=1` to force retraining, `OPP_ONLY=NN-FC,NN-CNN` to restrict to a subset).""")

code("""EMB = 32
MODELS_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def softplus_head(in_dim):
    return nn.Sequential(nn.Linear(in_dim, 32), nn.Tanh(), nn.Linear(32, 1))

def _sp(x):
    return torch.nn.functional.softplus(x).squeeze(-1) + 1e-4

# ---------- rolling-window architectures ----------
# common interface:
#   init_state(w_hist, n)      -> state      (w_hist: (WINDOW,) annualized daily log-returns)
#   sigma(state, tau)          -> (n,) vol   (evaluated BEFORE the step's return is absorbed)
#   update_state(state, r_in)  -> new state  (r_in: simulated step log-return / sqrt(dt))

class VolFC(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(WINDOW, EMB), nn.Tanh(), nn.Linear(EMB, EMB), nn.Tanh())
        self.head = softplus_head(EMB + 1)
    def init_state(self, w_hist, n):
        return w_hist.unsqueeze(0).expand(n, -1).contiguous()
    def sigma(self, state, tau):
        return _sp(self.head(torch.cat([self.body(state), tau], 1)))
    def update_state(self, state, r_entry):
        return torch.cat([state[:, 1:], r_entry.unsqueeze(1)], 1)

class VolCNN(nn.Module):
    def __init__(self, ch=12):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.Tanh(),
                                  nn.Conv1d(ch, ch, 5, padding=2), nn.Tanh())
        self.proj = nn.Linear(ch * WINDOW, EMB)
        self.head = softplus_head(EMB + 1)
    def init_state(self, w_hist, n):
        return w_hist.unsqueeze(0).expand(n, -1).contiguous()
    def sigma(self, state, tau):
        emb = torch.tanh(self.proj(self.conv(state.unsqueeze(1)).flatten(1)))
        return _sp(self.head(torch.cat([emb, tau], 1)))
    def update_state(self, state, r_entry):
        return torch.cat([state[:, 1:], r_entry.unsqueeze(1)], 1)

class VolLSTM(nn.Module):
    # the hidden state IS the rolling summary of the return stream
    def __init__(self):
        super().__init__()
        self.cell = nn.LSTMCell(1, EMB)
        self.head = softplus_head(EMB + 1)
    def init_state(self, w_hist, n):
        h = torch.zeros(1, EMB); c = torch.zeros(1, EMB)
        for t in range(WINDOW):
            h, c = self.cell(w_hist[t].view(1, 1), (h, c))
        return (h.expand(n, -1).contiguous(), c.expand(n, -1).contiguous())
    def sigma(self, state, tau):
        return _sp(self.head(torch.cat([state[0], tau], 1)))
    def update_state(self, state, r_entry):
        return self.cell(r_entry.unsqueeze(1), state)

class _CausalLayer(nn.Module):
    def __init__(self, d, heads, dff):
        super().__init__()
        self.h = heads; self.dk = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.ReLU(), nn.Linear(dff, d))
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
    def forward_full(self, x):                     # x: (B, T, d)
        B, T, d = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        y = self.out((att @ v).transpose(1, 2).reshape(B, T, -1))
        x = self.n1(x + y); x = self.n2(x + self.ff(x))
        return x, (k, v)
    def forward_step(self, x1, cache):             # x1: (B, 1, d)
        B = x1.shape[0]
        qkv = self.qkv(x1).view(B, 1, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k_new, v_new = qkv[0], qkv[1], qkv[2]
        k = torch.cat([cache[0], k_new], 2); v = torch.cat([cache[1], v_new], 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        y = self.out((att.softmax(-1) @ v).transpose(1, 2).reshape(B, 1, -1))
        x = self.n1(x1 + y); x = self.n2(x + self.ff(x))
        return x, (k, v)

class VolTFM(nn.Module):
    def __init__(self, d=32, heads=2, layers=2, dff=64):
        super().__init__()
        self.inp = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.randn(1, WINDOW + 512, d) * 0.02)
        self.layers_ = nn.ModuleList([_CausalLayer(d, heads, dff) for _ in range(layers)])
        self.head = softplus_head(d + 1)
    def _embed(self, r, pos0):                     # r: (B, T)
        T = r.shape[1]
        return self.inp(r.unsqueeze(-1)) + self.pos[:, pos0:pos0 + T]
    def init_state(self, w_hist, n):
        x = self._embed(w_hist.unsqueeze(0), 0)
        caches = []
        for lyr in self.layers_:
            x, c = lyr.forward_full(x); caches.append(c)
        caches = [(k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous())
                  for k, v in caches]
        return {"last": x[:, -1, :].expand(n, -1).contiguous(), "cache": caches, "t": WINDOW}
    def sigma(self, state, tau):
        return _sp(self.head(torch.cat([state["last"], tau], 1)))
    def update_state(self, state, r_entry):
        x = self._embed(r_entry.unsqueeze(1), state["t"])
        caches = []
        for lyr, c in zip(self.layers_, state["cache"]):
            x, c = lyr.forward_step(x, c); caches.append(c)
        return {"last": x[:, -1, :], "cache": caches, "t": state["t"] + 1}

# ---------- ablations ----------
class VolFCFix(nn.Module):   # window frozen at the pricing date + running log-moneyness m
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(WINDOW, EMB), nn.Tanh(), nn.Linear(EMB, EMB), nn.Tanh())
        self.head = softplus_head(EMB + 2)
    def encode(self, w):
        return self.body(w)
    def vol(self, emb, tau, m):
        return _sp(self.head(torch.cat([emb, tau, m], 1)))

class VolSurf(nn.Module):    # contract-conditional vol (breaks the single-measure structure)
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(WINDOW, EMB), nn.Tanh(), nn.Linear(EMB, EMB), nn.Tanh())
        self.head = softplus_head(EMB + 3)
    def encode(self, w):
        return self.body(w)
    def volc(self, emb, tau, logK, Tn):
        x = torch.cat([emb, tau.unsqueeze(-1), logK.unsqueeze(-1), Tn.unsqueeze(-1)], 1)
        return _sp(self.head(x))

# ---------- Monte-Carlo pricers ----------
def spec_for_group(g):
    Ts = sorted(g["T"].unique())
    return [(T, g.loc[g["T"] == T, "strike"].values.astype(np.float64),
             g.loc[g["T"] == T, "cp"].values) for T in Ts]

def y_for_group(g):
    Ts = sorted(g["T"].unique())
    return np.concatenate([g.loc[g["T"] == T, "opt_close"].values for T in Ts]).astype(np.float32)

def mc_prices_roll(model, w_np, S0, r, spec, n_paths, seed, chunk=None):
    # rolling-window kernel: one set of paths prices the whole (T, K) spec
    def run(n_sub, seed_sub):
        g = torch.Generator().manual_seed(seed_sub)
        T_max = max(T for T, _, _ in spec)
        nsteps = max(int(math.ceil(T_max * 52)), 2)
        dt = T_max / nsteps
        half = n_sub // 2
        z = torch.randn(half, nsteps, generator=g)
        z = torch.cat([z, -z], 0)
        n = z.shape[0]
        state = model.init_state(torch.tensor(w_np, dtype=torch.float32), n)
        inv_sqrt_dt = 1.0 / math.sqrt(dt)
        logS = torch.full((n,), math.log(S0), dtype=torch.float32)
        step_of_T = {T: min(int(round(T / dt)), nsteps) for T, _, _ in spec}
        save = {}
        for j in range(1, nsteps + 1):
            tau = torch.full((n, 1), j * dt)
            sig = torch.clamp(model.sigma(state, tau), 1e-4, 1.5)
            step_ret = (r - 0.5 * sig ** 2) * dt + sig * math.sqrt(dt) * z[:, j - 1]
            logS = logS + step_ret
            state = model.update_state(state, step_ret * inv_sqrt_dt)
            for T, sj in step_of_T.items():
                if sj == j:
                    save[T] = logS.exp()
        out = []
        for T, Ks, cps in spec:
            ST = save[T]
            K = torch.tensor(Ks, dtype=torch.float32)
            isc = torch.tensor(np.asarray(cps) == "C")
            pay = torch.where(isc[None, :], torch.clamp(ST[:, None] - K[None, :], min=0),
                              torch.clamp(K[None, :] - ST[:, None], min=0))
            out.append(pay.mean(0) * math.exp(-r * T))
        return torch.cat(out)
    if chunk and n_paths > chunk:
        parts, done, k = [], 0, 0
        while done < n_paths:
            ns = min(chunk, n_paths - done); ns -= ns % 2
            parts.append(run(ns, seed + 1000 * k)); done += ns; k += 1
        return torch.stack(parts).mean(0)
    n_paths -= n_paths % 2
    return run(n_paths, seed)

def mc_prices_fix(model, w_np, S0, r, spec, n_paths, seed):
    # frozen-window kernel (ablation NN-FC-Fix): encode once; vol depends on (tau, m)
    g = torch.Generator().manual_seed(seed)
    T_max = max(T for T, _, _ in spec)
    nsteps = max(int(math.ceil(T_max * 52)), 2)
    dt = T_max / nsteps
    half = n_paths // 2
    z = torch.randn(half, nsteps, generator=g)
    z = torch.cat([z, -z], 0)
    n = z.shape[0]
    emb = model.encode(torch.tensor(w_np[None, :], dtype=torch.float32)).expand(n, -1)
    logS0 = math.log(S0)
    logS = torch.full((n,), logS0, dtype=torch.float32)
    step_of_T = {T: min(int(round(T / dt)), nsteps) for T, _, _ in spec}
    save = {}
    for j in range(1, nsteps + 1):
        tau = torch.full((n, 1), j * dt)
        m = (logS - logS0).unsqueeze(1)
        sig = torch.clamp(model.vol(emb, tau, m), 1e-4, 1.5)
        logS = logS + (r - 0.5 * sig ** 2) * dt + sig * math.sqrt(dt) * z[:, j - 1]
        for T, sj in step_of_T.items():
            if sj == j:
                save[T] = logS.exp()
    out = []
    for T, Ks, cps in spec:
        ST = save[T]
        K = torch.tensor(Ks, dtype=torch.float32)
        isc = torch.tensor(np.asarray(cps) == "C")
        pay = torch.where(isc[None, :], torch.clamp(ST[:, None] - K[None, :], min=0),
                          torch.clamp(K[None, :] - ST[:, None], min=0))
        out.append(pay.mean(0) * math.exp(-r * T))
    return torch.cat(out)

def mc_prices_surf(model, w_np, S0, r, Ks, Ts_arr, cps, n_paths, seed):
    nc = len(Ks)
    g = torch.Generator().manual_seed(seed)
    T_max = float(max(Ts_arr))
    nsteps = max(int(math.ceil(T_max * 52)), 2)
    dt = T_max / nsteps
    half = n_paths // 2
    z = torch.randn(half, nsteps, generator=g)
    z = torch.cat([z, -z], 0)
    n = z.shape[0]
    emb = model.encode(torch.tensor(w_np[None, :], dtype=torch.float32)).expand(nc, -1)
    logKc = torch.tensor(np.log(np.asarray(Ks) / S0), dtype=torch.float32)
    Tn = torch.tensor(np.asarray(Ts_arr), dtype=torch.float32)
    logS = torch.full((n, nc), math.log(S0), dtype=torch.float32)
    for j in range(1, nsteps + 1):
        tau = torch.full((nc,), j * dt)
        sig = torch.clamp(model.volc(emb, tau, logKc, Tn), 1e-4, 1.5)
        logS = logS + (r - 0.5 * sig ** 2) * dt + sig * math.sqrt(dt) * z[:, j - 1: j]
    ST = logS.exp()
    K = torch.tensor(np.asarray(Ks), dtype=torch.float32)
    isc = torch.tensor(np.asarray(cps) == "C")
    pay = torch.where(isc[None, :], torch.clamp(ST - K[None, :], min=0),
                      torch.clamp(K[None, :] - ST, min=0))
    disc = torch.tensor(np.exp(-r * np.asarray(Ts_arr)), dtype=torch.float32)
    return pay.mean(0) * disc

# ---------- training ----------
def train_nn(model, kernel, epochs, n_paths, lr, seed0=0):
    torch.manual_seed(seed0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.997)
    order = np.random.permutation(len(train_dates))
    losses = []
    for ep in range(epochs):
        d = train_dates[order[ep % len(train_dates)]]
        g = groups[d]
        S0, r = spot(d), float(g["r"].iloc[0])
        y = torch.tensor(y_for_group(g))
        opt.zero_grad()
        px = kernel(model, price_window(d), S0, r, spec_for_group(g), n_paths, ep)
        loss = torch.mean(((px - y) / S0) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        losses.append(float(loss.detach()))
    return losses

def train_nn_surf(model, epochs, n_paths, lr, seed0=0):
    torch.manual_seed(seed0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.997)
    order = np.random.permutation(len(train_dates))
    losses = []
    for ep in range(epochs):
        d = train_dates[order[ep % len(train_dates)]]
        g = groups[d]
        S0, r = spot(d), float(g["r"].iloc[0])
        y = torch.tensor(g["opt_close"].values.astype(np.float32))
        opt.zero_grad()
        px = mc_prices_surf(model, price_window(d), S0, r,
                            g["strike"].values, g["T"].values, g["cp"].values, n_paths, ep)
        loss = torch.mean(((px - y) / S0) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        losses.append(float(loss.detach()))
    return losses

NN_BUILDERS = {"NN-FC": VolFC, "NN-CNN": VolCNN, "NN-LSTM": VolLSTM,
               "NN-TFM": VolTFM, "NN-FC-Fix": VolFCFix, "NN-Surf": VolSurf}
NN_KERNEL = {"NN-FC": "roll", "NN-CNN": "roll", "NN-LSTM": "roll",
             "NN-TFM": "roll", "NN-FC-Fix": "fix", "NN-Surf": "surf"}

def nn_prices_for_date(model, name, t, spec=None):
    g = groups[t]
    S0, r = spot(t), float(g["r"].iloc[0])
    w_np = price_window(t)
    with torch.no_grad():
        if NN_KERNEL[name] == "surf":
            return mc_prices_surf(model, w_np, S0, r, g["strike"].values,
                                  g["T"].values, g["cp"].values, PATHS_EVAL, SEED_EVAL).numpy()
        if NN_KERNEL[name] == "fix":
            return mc_prices_fix(model, w_np, S0, r,
                                 spec if spec is not None else spec_for_group(g),
                                 PATHS_EVAL, SEED_EVAL).numpy()
        return mc_prices_roll(model, w_np, S0, r,
                              spec if spec is not None else spec_for_group(g),
                              PATHS_EVAL, SEED_EVAL, chunk=8192).numpy()""")

# ============================================================
md("""## 7. Train all NN architectures (training period only, with checkpointing)""")
code("""RETRAIN = os.environ.get("OPP_RETRAIN", "0") == "1"
ONLY = [s for s in os.environ.get("OPP_ONLY", "").split(",") if s]
EPOCHS_MAP = {"NN-FC": EPOCHS, "NN-CNN": EPOCHS_CNN, "NN-LSTM": EPOCHS,
              "NN-TFM": EPOCHS_TFM, "NN-FC-Fix": EPOCHS, "NN-Surf": EPOCHS}
META_FP = os.path.join(MODELS_DIR, "meta.json")
CURVES_FP = os.path.join(MODELS_DIR, "curves.json")
meta = json.load(open(META_FP)) if os.path.exists(META_FP) else {}
curves = json.load(open(CURVES_FP)) if os.path.exists(CURVES_FP) else {}
KERNELS = {"roll": mc_prices_roll, "fix": mc_prices_fix}

for name, cls in NN_BUILDERS.items():
    if ONLY and name not in ONLY:
        continue
    fp = os.path.join(MODELS_DIR, name + ".pt")
    m = cls()
    np_ = sum(p.numel() for p in m.parameters())
    if os.path.exists(fp) and not RETRAIN:
        m.load_state_dict(torch.load(fp, weights_only=True))
        print(f"{name}: loaded checkpoint ({np_:,d} params)")
        del m
        continue
    t0 = time.time()
    if NN_KERNEL[name] == "surf":
        losses = train_nn_surf(m, EPOCHS_MAP[name], PATHS_TRAIN, LR)
    else:
        losses = train_nn(m, KERNELS[NN_KERNEL[name]], EPOCHS_MAP[name], PATHS_TRAIN, LR)
    dt_ = time.time() - t0
    torch.save(m.state_dict(), fp)
    curves[name] = [float(x) for x in losses]
    meta[name] = {"time": dt_, "params": int(np_), "epochs": int(EPOCHS_MAP[name])}
    json.dump(meta, open(META_FP, "w")); json.dump(curves, open(CURVES_FP, "w"))
    print(f"{name}: params={np_:,d}  epochs={EPOCHS_MAP[name]}  train={dt_:.0f}s  "
          f"loss {losses[0]:.2e} -> {losses[-1]:.2e}")
    del m

trained = {}
for name, cls in NN_BUILDERS.items():
    fp = os.path.join(MODELS_DIR, name + ".pt")
    if not os.path.exists(fp):
        print(f"WARNING: no checkpoint for {name} yet")
        continue
    m = cls()
    try:
        m.load_state_dict(torch.load(fp, weights_only=True))
        trained[name] = m
    except RuntimeError as e:
        print(f"WARNING: stale checkpoint for {name}, skipped ({e})")

fig, ax = plt.subplots(figsize=(8, 3.8))
for name, ls in curves.items():
    ax.plot(pd.Series(ls).rolling(20).mean(), label=name, lw=1.2)
if curves:
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (log, 20-ep rolling)")
    ax.set_title("Training curves (random-date SGD over training-period cross-sections)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT_DIR, "fig1_training_curves.png"))
plt.close(fig)
print("training done | models loaded:", sorted(trained.keys()))""")

# ============================================================
md("""## 8. Evaluate all models on all 37 dates
NN models (frozen after training) · **BS-RV** (trailing 21-day realized vol) · **BS-Cal** (train-period calibrated sigma, frozen) · **Heston** (train-period calibrated, frozen). Dates before the split = in-sample, after = out-of-sample.""")
code("""MODELS_ALL = list(NN_BUILDERS.keys()) + ["BS-RV", "BS-Cal", "Heston"]
detail_rows, day_rows = [], []
for t in dates_all:
    g = groups[t]
    preds = {name: nn_prices_for_date(trained[name], name, t) for name in NN_BUILDERS}
    preds["BS-RV"] = bs_prices_for_date(t, "rv")
    preds["BS-Cal"] = bs_prices_for_date(t, "cal")
    preds["Heston"] = heston_prices_for_date(t)
    row = {"date": t, "period": "train" if t < SPLIT else "test", "n": len(g), "S0": spot(t)}
    for name, px in preds.items():
        row[name + "_rmse"] = float(np.sqrt(np.mean((px - g["opt_close"].values) ** 2)))
        gg = g.copy(); gg["px"] = px; gg["model"] = name
        detail_rows.append(gg)
    day_rows.append(row)
perday = pd.DataFrame(day_rows).set_index("date")
detail = pd.concat(detail_rows, ignore_index=True)
detail.to_csv(os.path.join(OUT_DIR, "eval_detail.csv"), index=False)
perday.to_csv(os.path.join(OUT_DIR, "per_date_metrics.csv"))
print(perday.filter(like="_rmse").round(4).describe().loc[["mean"]].to_string())""")

# ============================================================
md("""## 9. Main results + Wilcoxon signed-rank tests (test period)""")
code("""from scipy.stats import wilcoxon

def summarize(sub):
    rows = []
    for m in MODELS_ALL:
        v = sub[m + "_rmse"].values
        others = [o for o in MODELS_ALL if o != m]
        win_rate = float(np.mean(np.mean([v < sub[o + "_rmse"].values for o in others], axis=0)))
        rows.append({"Model": m, "RMSE_mean": v.mean(), "RMSE_median": float(np.median(v)),
                     "RMSE_std": v.std(), "win_rate_vs_others": win_rate})
    return pd.DataFrame(rows).sort_values("RMSE_mean")

tab_train = summarize(perday[perday["period"] == "train"])
tab_test = summarize(perday[perday["period"] == "test"])
tab_train.to_csv(os.path.join(OUT_DIR, "table_train.csv"), index=False, float_format="%.5f")
tab_test.to_csv(os.path.join(OUT_DIR, "table_test.csv"), index=False, float_format="%.5f")

test_pd = perday[perday["period"] == "test"]
wx = []
for a in ["NN-FC", "NN-CNN", "NN-LSTM", "NN-TFM", "NN-FC-Fix", "NN-Surf"]:
    for b in ["BS-Cal", "Heston"]:
        stat, p = wilcoxon(test_pd[a + "_rmse"], test_pd[b + "_rmse"])
        wx.append({"pair": f"{a} vs {b}", "sample": "test",
                   "median_diff": float((test_pd[a + "_rmse"] - test_pd[b + "_rmse"]).median()),
                   "p_value": float(p)})
pd.DataFrame(wx).to_csv(os.path.join(OUT_DIR, "table_wilcoxon.csv"), index=False, float_format="%.5f")
print("== TRAIN =="); print(tab_train.round(5).to_string(index=False))
print("== TEST ==");  print(tab_test.round(5).to_string(index=False))
print(pd.DataFrame(wx).round(6).to_string(index=False))""")

# ============================================================
md("""## 10. Dense-grid price surfaces (cached; reused by figures and arbitrage tests)""")
code("""K_GRID = np.round(np.linspace(0.85, 1.15, 31), 4)
check_dates = test_dates + train_dates[-4:]
GRID = {}
for t in check_dates:
    g0 = groups[t]; S0 = spot(t); r0 = float(g0["r"].iloc[0])
    Ts = sorted(g0["T"].unique())
    Ks = np.round(S0 * K_GRID, 3)
    spec = [(T, np.tile(Ks, 2), np.array(["C"] * len(Ks) + ["P"] * len(Ks))) for T in Ts]
    flat_K = np.concatenate([np.tile(Ks, 2) for T in Ts])
    flat_T = np.concatenate([np.full(2 * len(Ks), T) for T in Ts])
    flat_C = np.concatenate([np.array(["C"] * len(Ks) + ["P"] * len(Ks)) for T in Ts])
    px = {}
    with torch.no_grad():
        for name in NN_BUILDERS:
            if NN_KERNEL[name] == "surf":
                px[name] = mc_prices_surf(trained[name], price_window(t), S0, r0,
                                          flat_K, flat_T, flat_C, PATHS_EVAL, SEED_EVAL).numpy()
            elif NN_KERNEL[name] == "fix":
                px[name] = mc_prices_fix(trained[name], price_window(t), S0, r0, spec,
                                         PATHS_EVAL, SEED_EVAL).numpy()
            else:
                px[name] = mc_prices_roll(trained[name], price_window(t), S0, r0, spec,
                                          PATHS_EVAL, SEED_EVAL, chunk=8192).numpy()
    px["BS-RV"] = np.array([bs_price(S0, K, T, r0, realized_vol(t, 21), c)
                            for K, T, c in zip(flat_K, flat_T, flat_C)])
    px["BS-Cal"] = np.array([bs_price(S0, K, T, r0, BS_CAL_SIGMA, c)
                             for K, T, c in zip(flat_K, flat_T, flat_C)])
    px["Heston"] = heston_prices(S0, flat_K, flat_T, r0, *HESTON_PARAMS, flat_C)
    GRID[t] = {"Ts": Ts, "Ks": Ks, "S0": S0, "r": r0, "px": px}
print("grid cached for", len(GRID), "dates")""")

# ============================================================
md("""## 11. Figures""")
code("""colors = {"NN-FC": "#1f77b4", "NN-CNN": "#ff7f0e", "NN-LSTM": "#9467bd",
          "NN-TFM": "#17becf", "NN-FC-Fix": "#7fb3d5", "NN-Surf": "#8c564b",
          "BS-RV": "#7f7f7f", "BS-Cal": "#2ca02c", "Heston": "#d62728"}

# fig2: per-date RMSE
fig, ax = plt.subplots(figsize=(9.5, 4.2))
for m in MODELS_ALL:
    ax.plot(perday.index, perday[m + "_rmse"], marker="o", ms=2.2, lw=1.0, label=m, color=colors[m])
ax.axvline(SPLIT, color="k", ls="--", lw=1.2)
ax.text(SPLIT, ax.get_ylim()[1], " train | test ", fontsize=9, va="top")
ax.set_ylabel("RMSE (CNY per unit)")
ax.set_title("Per-date pricing RMSE (models calibrated on the training period only)")
ax.legend(frameon=False, fontsize=7.5, ncol=3)
fig.savefig(os.path.join(OUT_DIR, "fig2_rmse_timeseries.png")); plt.close(fig)

# fig4: moneyness buckets, TEST period
dd = detail.merge(perday[["period"]], left_on="date", right_index=True)
tt = dd[dd["period"] == "test"].copy()
def bucket(row):
    m0, cp0 = row["moneyness"], row["cp"]
    otm = (cp0 == "C" and m0 > 1.03) or (cp0 == "P" and m0 < 0.97)
    itm = (cp0 == "C" and m0 < 0.97) or (cp0 == "P" and m0 > 1.03)
    return "OTM" if otm else ("ITM" if itm else "ATM")
tt["bucket"] = tt.apply(bucket, axis=1)
mtab = []
for b in ["OTM", "ATM", "ITM"]:
    row = {"bucket": b}
    gb = tt[tt["bucket"] == b]
    for m in MODELS_ALL:
        sel = gb[gb["model"] == m]
        row[m] = float(np.sqrt(np.mean((sel["px"] - sel["opt_close"]) ** 2)))
    mtab.append(row)
mtab = pd.DataFrame(mtab)
mtab.to_csv(os.path.join(OUT_DIR, "table_moneyness_test.csv"), index=False, float_format="%.5f")
fig, ax = plt.subplots(figsize=(8.5, 3.9))
x = np.arange(3); wdt = 0.09
for i, m in enumerate(MODELS_ALL):
    ax.bar(x + (i - 4) * wdt, mtab[m], wdt, label=m, color=colors[m])
ax.set_xticks(x); ax.set_xticklabels(mtab["bucket"])
ax.set_ylabel("RMSE (CNY per unit)"); ax.set_title("Test-period RMSE by moneyness")
ax.legend(frameon=False, fontsize=7.5, ncol=3)
fig.savefig(os.path.join(OUT_DIR, "fig4_moneyness_test.png")); plt.close(fig)
print("saved fig2, fig4")""")

# ============================================================
md("""## 12. Implied-volatility surfaces & skew explainability
Question: can the new models reproduce the **skew** that BS cannot? For each model we map dense-grid prices back to implied vols, build the IV surface, and measure the **skew slope** (OLS slope of IV vs log-moneyness, nearest expiry) against the market's.""")
code("""def safe_iv(p, S0, K, T, r0):
    floor = max(S0 - K * math.exp(-r0 * T), 0.0) + 1e-5   # calls on the dense grid
    return bs_iv(max(float(p), floor * 1.0001), S0, K, T, r0, "C")

def grid_iv_surface(entry, model_name):
    Ts, Ks, S0, r0 = entry["Ts"], entry["Ks"], entry["S0"], entry["r"]
    nK = len(Ks)
    ivC = np.full((len(Ts), nK), np.nan)
    px = entry["px"][model_name]
    off = 0
    for i, T in enumerate(Ts):
        for j in range(nK):
            ivC[i, j] = safe_iv(px[off + j], S0, Ks[j], T, r0)
        off += 2 * nK
    return ivC

def market_iv_points(t):
    g = groups[t]
    S0, r0 = spot(t), float(g["r"].iloc[0])
    iv = [bs_iv(p, S0, K, T, r0, c) for p, K, T, c in zip(g["opt_close"], g["strike"], g["T"], g["cp"])]
    return g.assign(iv_mkt=iv)

# --- skew slope table (nearest expiry, test dates) ---
skew_rows = []
for t in test_dates:
    mk = market_iv_points(t)
    T0 = mk["T"].min()
    sub = mk[(mk["T"] == T0) & (mk["cp"] == "C")].dropna(subset=["iv_mkt"])
    lm = np.log(sub["strike"] / sub["spot"])
    if len(sub) < 6:
        continue
    slope_mkt = float(np.polyfit(lm, sub["iv_mkt"], 1)[0])
    row = {"date": t, "T_days": int(round(T0 * 365)), "market_slope": slope_mkt}
    ent = GRID[t]
    i0 = 0  # nearest expiry row
    lm_grid = np.log(ent["Ks"] / ent["S0"])
    for m in MODELS_ALL:
        ivS = grid_iv_surface(ent, m)[0]
        mask = ~np.isnan(ivS)
        row[m + "_slope"] = float(np.polyfit(lm_grid[mask], ivS[mask], 1)[0])
    skew_rows.append(row)
skew = pd.DataFrame(skew_rows).set_index("date")
skew.to_csv(os.path.join(OUT_DIR, "table_skew_slopes.csv"), float_format="%.4f")
summ = {"market mean slope (per unit log-moneyness)": float(skew["market_slope"].mean())}
for m in MODELS_ALL:
    summ[m] = {"mean_slope": float(skew[m + "_slope"].mean()),
               "slope_corr_with_market": float(skew["market_slope"].corr(skew[m + "_slope"])),
               "mean_|slope_gap|": float((skew[m + "_slope"] - skew["market_slope"]).abs().mean())}
print(f"market mean skew slope: {skew['market_slope'].mean():.3f}")
for m in MODELS_ALL:
    print(f"{m:9s} mean slope {summ[m]['mean_slope']:+.3f} | corr {summ[m]['slope_corr_with_market']:+.2f} | mean|gap| {summ[m]['mean_|slope_gap|']:.3f}")

# --- IV surface heatmaps on one test date ---
t_show = test_dates[len(test_dates) // 2]
ent = GRID[t_show]
mk = market_iv_points(t_show)
show_models = ["NN-FC", "NN-TFM", "Heston"]
model_surfs = {m: grid_iv_surface(ent, m) * 100 for m in show_models}
all_vals = np.concatenate([mk["iv_mkt"].dropna().values * 100] +
                          [s[~np.isnan(s)] for s in model_surfs.values()])
vmin, vmax = float(np.percentile(all_vals, 2)), float(np.percentile(all_vals, 98))
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
lm_g = np.log(ent["Ks"] / ent["S0"])
Tm = np.array(ent["Ts"]) * 365
ax = axes[0]
sc = ax.scatter(np.log(mk["strike"] / mk["spot"]), mk["T"] * 365, c=mk["iv_mkt"] * 100,
                cmap="viridis", s=45, vmin=vmin, vmax=vmax)
ax.set_title("Market IV (traded quotes)"); ax.set_ylabel("days to expiry")
for ax, m in zip(axes[1:], show_models):
    pc = ax.pcolormesh(lm_g, Tm, model_surfs[m], cmap="viridis", shading="auto",
                       vmin=vmin, vmax=vmax)
    ax.set_title(m)
for ax in axes:
    ax.set_xlabel("log-moneyness")
fig.colorbar(pc, ax=axes, shrink=0.85, label="IV (%)")
fig.suptitle(f"Implied-volatility surface, {pd.Timestamp(t_show).date()} (%)", y=1.04)
fig.savefig(os.path.join(OUT_DIR, "fig3_iv_surfaces.png")); plt.close(fig)
print("saved fig3_iv_surfaces.png")""")

# ============================================================
md("""## 13. No-arbitrage tests
Dense-grid model prices (31 strikes x 4 expiries per date) vs raw market quotes on the traded grid: strike monotonicity, butterfly convexity, calendar monotonicity.

**Important subtlety:** calendar monotonicity is a no-arbitrage requirement for **calls** (and American options), but NOT for European puts when r > 0 — a deep-ITM European put can legitimately become cheaper at longer maturity because the strike is received later. We therefore run the calendar check on calls only. Two tolerances are reported: 1e-6 (pure numerical) and 5e-5 (half tick size). Heston prices for this check use 256-point quadrature to remove wing truncation noise.""")
code("""_X2, _W2 = leggauss(256)
_U2 = 0.5 * (_X2 + 1) * 200.0
_WU2 = 0.5 * 200.0 * _W2

def heston_prices_hq(S0, Ks, Ts, r, v0, theta, kappa, xi, rho, cps):
    Ks = np.atleast_1d(Ks).astype(float); Ts = np.atleast_1d(Ts).astype(float)
    cps = np.asarray(cps)
    u = _U2[:, None]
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
    P1 = 0.5 + (_WU2[:, None] * int1).sum(axis=0) / math.pi
    P2 = 0.5 + (_WU2[:, None] * int2).sum(axis=0) / math.pi
    call = S0 * P1 - Ks * np.exp(-r * Ts) * P2
    return np.where(cps == "P", call - S0 + Ks * np.exp(-r * Ts), call)

def arb_check_frame(df, col, tol=1e-6):
    v = {"call_monotone": 0, "put_monotone": 0, "butterfly": 0, "calendar_call": 0}
    for T, g in df.groupby("T"):
        for cp0 in ["C", "P"]:
            gg = g[g["cp"] == cp0].dropna(subset=[col]).sort_values("strike").drop_duplicates("strike")
            p, k = gg[col].values, gg["strike"].values
            if len(p) > 1:
                dpc = np.diff(p)
                if cp0 == "C":
                    v["call_monotone"] += int(np.sum(dpc > tol))
                else:
                    v["put_monotone"] += int(np.sum(dpc < -tol))
            if len(p) > 2:
                for i in range(1, len(p) - 1):
                    h1, h2 = k[i] - k[i-1], k[i+1] - k[i]
                    if h1 > 0 and h2 > 0 and ((p[i+1]-p[i])/h2 - (p[i]-p[i-1])/h1) < -tol:
                        v["butterfly"] += 1
    gc = df[df["cp"] == "C"].dropna(subset=[col])
    for K, g in gc.groupby("strike"):
        p = g.sort_values("T")[col].values
        if len(p) > 1:
            v["calendar_call"] += int(np.sum(np.diff(p) < -tol))
    return v

arb = {m: {"call_monotone": 0, "put_monotone": 0, "butterfly": 0, "calendar_call": 0}
       for m in MODELS_ALL + ["Market"]}
arb5 = {m: {"call_monotone": 0, "put_monotone": 0, "butterfly": 0, "calendar_call": 0}
        for m in MODELS_ALL + ["Market"]}
for t in check_dates:
    ent = GRID[t]
    nK = len(ent["Ks"])
    px_hq = {}
    for m in MODELS_ALL:
        px_hq[m] = ent["px"][m]
    flat_K = np.concatenate([np.tile(ent["Ks"], 2) for T in ent["Ts"]])
    flat_T = np.concatenate([np.full(2 * nK, T) for T in ent["Ts"]])
    flat_C = np.concatenate([np.array(["C"] * nK + ["P"] * nK) for T in ent["Ts"]])
    px_hq["Heston"] = heston_prices_hq(ent["S0"], flat_K, flat_T, ent["r"], *HESTON_PARAMS, flat_C)
    for m in MODELS_ALL:
        rec = []
        off = 0
        for i, T in enumerate(ent["Ts"]):
            for j in range(2 * nK):
                rec.append({"T": T, "strike": float(np.tile(ent["Ks"], 2)[j]),
                            "cp": "C" if j < nK else "P", "px": float(px_hq[m][off + j])})
            off += 2 * nK
        dfm = pd.DataFrame(rec)
        vm = arb_check_frame(dfm, "px", tol=1e-6)
        vm5 = arb_check_frame(dfm, "px", tol=5e-5)
        for k2 in vm:
            arb[m][k2] += vm[k2]
            arb5[m][k2] += vm5[k2]
    vm = arb_check_frame(groups[t], "opt_close", tol=1e-6)
    vm5 = arb_check_frame(groups[t], "opt_close", tol=5e-5)
    for k2 in vm:
        arb["Market"][k2] += vm[k2]
        arb5["Market"][k2] += vm5[k2]

arb_tab = pd.DataFrame(arb).T; arb_tab["total"] = arb_tab.sum(axis=1)
arb_tab5 = pd.DataFrame(arb5).T; arb_tab5["total"] = arb_tab5.sum(axis=1)
arb_out = arb_tab.add_suffix("_tol1e-6").join(arb_tab5.add_suffix("_tol5e-5"))
arb_out = arb_out.sort_values("total_tol5e-5")
arb_out.to_csv(os.path.join(OUT_DIR, "table_arbitrage.csv"))
print(arb_out.to_string())

fig, ax = plt.subplots(figsize=(8, 3.6))
orderx = arb_out.index.tolist()
ax.bar(range(len(orderx)), arb_out.loc[orderx, "total_tol5e-5"],
       color=[colors.get(m, "black") for m in orderx])
ax.set_xticks(range(len(orderx))); ax.set_xticklabels(orderx, rotation=25, fontsize=8)
ax.set_ylabel("violations (tol = half tick)")
ax.set_title(f"No-arbitrage violations across {len(check_dates)} dates (dense model grid / traded market grid)")
fig.savefig(os.path.join(OUT_DIR, "fig5_arbitrage.png")); plt.close(fig)
print("saved fig5_arbitrage.png")""")

# ============================================================
md("""## 14. Architecture comparison & export""")
code("""meta = json.load(open(os.path.join(MODELS_DIR, "meta.json")))
arch_rows = []
for name in NN_BUILDERS:
    arch_rows.append({
        "Model": name,
        "params": meta[name]["params"],
        "epochs": meta[name]["epochs"],
        "train_time_s": round(meta[name]["time"], 1),
        "train_RMSE_mean": float(perday[perday["period"] == "train"][name + "_rmse"].mean()),
        "test_RMSE_mean": float(perday[perday["period"] == "test"][name + "_rmse"].mean()),
        "test_RMSE_std": float(perday[perday["period"] == "test"][name + "_rmse"].std()),
        "test_skew_slope_mean": float(skew[name + "_slope"].mean()),
        "test_arb_violations": int(arb_out.loc[name, "total_tol5e-5"]),
    })
arch = pd.DataFrame(arch_rows)
arch.to_csv(os.path.join(OUT_DIR, "table_architecture.csv"), index=False, float_format="%.5f")
print(arch.to_string(index=False))
print()
print("All outputs:")
for f in sorted(os.listdir(OUT_DIR)):
    print("  outputs/" + f)""")

pathlib.Path("_cells_part2.json").write_text(json.dumps(CELLS, ensure_ascii=False), encoding="utf-8")
print("part2 cells:", len(CELLS))
