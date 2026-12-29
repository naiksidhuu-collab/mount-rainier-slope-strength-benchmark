"""Volcanic slope instability study on Mount Rainier (Copernicus GLO-30 DEM).

Infinite-slope factor of safety (FS) as the physics; synthetic hidden strength field
(scenario, not measured); compare random forest, plain MLP and a physics-informed NN
on sparse labels under spatial and wetness (pore-pressure) extrapolation tests.
"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
RES = _os.path.join(ROOT, "results"); FIG = _os.path.join(ROOT, "figures")
import json, sys
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
import torch, torch.nn as nn

OUT = RES
DEM_PATH = sys.argv[1]
SUMMIT = (46.8529, -121.7604)  # lat, lon (Columbia Crest, approx.)
GAMMA, GAMMA_W, Z = 20.0, 9.81, 15.0  # kN/m3, kN/m3, failure depth m (assumed)
FRESH_C, FRESH_PHI = 150.0, 35.0      # kPa, deg (assumed)
ALT_C, ALT_PHI = 30.0, 25.0           # kPa, deg (assumed)

# ---------- terrain ----------
with rasterio.open(DEM_PATH) as d:
    win = from_bounds(SUMMIT[1] - 0.14, SUMMIT[0] - 0.10, SUMMIT[1] + 0.14, SUMMIT[0] + 0.10, d.transform)
    dem = d.read(1, window=win).astype(np.float64)
    tr = d.window_transform(win)
ny, nx = dem.shape
lat = tr.f + (np.arange(ny) + 0.5) * tr.e
lon = tr.c + (np.arange(nx) + 0.5) * tr.a
dy = abs(tr.e) * 111320.0
dx = tr.a * 111320.0 * np.cos(np.radians(SUMMIT[0]))
gy, gx = np.gradient(dem, dy, dx)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
aspect = np.arctan2(-gx, gy)  # radians, direction of steepest descent
curv = ndimage.laplace(ndimage.gaussian_filter(dem, 2)) / (dx * dy)
LAT, LON = np.meshgrid(lat, lon, indexing="ij")
north = (LAT - SUMMIT[0]) * 111320.0
east = (LON - SUMMIT[1]) * 111320.0 * np.cos(np.radians(SUMMIT[0]))
dist = np.hypot(north, east)
azim = (np.degrees(np.arctan2(east, north)) + 360) % 360  # 0 = N, 90 = E

# ---------- hidden strength scenario ----------
rng0 = np.random.default_rng(0)
# hypothetical altered zone: upper west flank (Reid et al. 2001 report alteration there), plus smooth noise
altered = (dem > 2700) & (azim > 200) & (azim < 320)
altered = ndimage.gaussian_filter(altered.astype(float), 8) > 0.5
noise = ndimage.gaussian_filter(rng0.standard_normal(dem.shape), 15)
noise /= noise.std()
c_true = np.where(altered, ALT_C, FRESH_C) * np.exp(0.25 * noise)
phi_true = np.where(altered, ALT_PHI, FRESH_PHI) + 2.0 * noise


def fs_inf(c, phi_deg, beta_deg, m):
    b = np.radians(np.clip(beta_deg, 0.5, 89.0))
    return c / (GAMMA * Z * np.cos(b) * np.sin(b)) + (1 - m * GAMMA_W / GAMMA) * np.tan(np.radians(phi_deg)) / np.tan(b)

valid = (slope > 5) & np.isfinite(dem)
flat_idx = np.flatnonzero(valid.ravel())
feat_maps = [slope, dem / 1000.0, np.sin(aspect), np.cos(aspect), curv * 1e3, dist / 1000.0]
FEAT_NAMES = ["slope", "elev_km", "sin_aspect", "cos_aspect", "curvature", "dist_km"]
F_all = np.stack([f.ravel() for f in feat_maps], 1)

# spatial blocks 4 km checkerboard
block = ((north // 4000).astype(int) + (east // 4000).astype(int)) % 2
block = block.ravel()


def make_set(rng, idx, n, m_lo, m_hi, label_noise=0.02):
    pick = rng.choice(idx, n, replace=False)
    m = rng.uniform(m_lo, m_hi, n)
    fs = fs_inf(c_true.ravel()[pick], phi_true.ravel()[pick], slope.ravel()[pick], m)
    y = (fs < 1.0).astype(int)
    flip = rng.random(n) < label_noise
    y[flip] = 1 - y[flip]
    return pick, m, fs, y


# ---------- models ----------
class MLP(nn.Module):
    def __init__(self, nin, nout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nin, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, nout))

    def forward(self, x):
        return self.net(x)


def standardise(train_X, *others):
    mu, sd = train_X.mean(0), train_X.std(0) + 1e-9
    return [(train_X - mu) / sd] + [(o - mu) / sd for o in others]


def train_torch(model, loss_fn, epochs=400, lr=3e-3, seed=0):
    # seeding now happens before each network is created (see run_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
    return model


class PINN(nn.Module):
    """Predicts c (kPa) and phi (deg) from six terrain features (slope included); FS from the infinite-slope
    equation, where slope enters a second time and wetness m enters only through the equation."""

    def __init__(self, nin):
        super().__init__()
        self.body = MLP(nin, 2)

    def params(self, x):
        o = self.body(x)
        c = 300.0 * torch.sigmoid(o[:, 0])
        phi = 15.0 + 30.0 * torch.sigmoid(o[:, 1])
        return c, phi

    def fs(self, x, beta_deg, m):
        c, phi = self.params(x)
        b = torch.deg2rad(beta_deg.clamp(0.5, 89.0))
        return c / (GAMMA * Z * torch.cos(b) * torch.sin(b)) + (1 - m * GAMMA_W / GAMMA) * torch.tan(torch.deg2rad(phi)) / torch.tan(b)


TAU = 0.05


def run_seed(seed, n_train=3000, keep=None, label_noise=0.02):
    rng = np.random.default_rng(seed)
    tr_idx = flat_idx[block[flat_idx] == 0]
    te_idx = flat_idx[block[flat_idx] == 1]
    p_tr, m_tr, fs_tr, y_tr = make_set(rng, tr_idx, n_train, 0.0, 0.5, label_noise)
    p_in, m_in, fs_in, y_in = make_set(rng, te_idx, 20000, 0.0, 0.5, 0.0)   # spatial holdout, same wetness
    p_ex, m_ex, fs_ex, y_ex = make_set(rng, te_idx, 20000, 0.8, 1.0, 0.0)   # spatial + wetter extrapolation

    def X(p, m):
        return np.column_stack([F_all[p], m])
    Xtr, Xin, Xex = X(p_tr, m_tr), X(p_in, m_in), X(p_ex, m_ex)
    res = {}

    # Random forest
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(Xtr, y_tr)
    pr = {"in": rf.predict_proba(Xin)[:, 1], "ex": rf.predict_proba(Xex)[:, 1]}
    Xin_w = Xin.copy(); Xin_w[:, -1] += 0.3
    res["RF"] = dict(pred=pr, wetter=rf.predict_proba(Xin_w)[:, 1])

    # plain MLP
    Ztr, Zin, Zex, Zin_w = standardise(Xtr, Xin, Xex, Xin_w)
    tt = lambda a: torch.tensor(a, dtype=torch.float32)
    torch.manual_seed(seed)
    mlp = MLP(Xtr.shape[1], 1)
    ytt = tt(y_tr)
    bce = nn.BCEWithLogitsLoss()
    train_torch(mlp, lambda: bce(mlp(tt(Ztr))[:, 0], ytt), seed=seed)
    with torch.no_grad():
        f = lambda z: torch.sigmoid(mlp(tt(z))[:, 0]).numpy()
        res["MLP"] = dict(pred={"in": f(Zin), "ex": f(Zex)}, wetter=f(Zin_w))

    # physics-informed NN: six terrain features (slope included) -> c, phi; slope and m then enter the FS equation
    Str, Sin, Sex = standardise(F_all[p_tr], F_all[p_in], F_all[p_ex])
    torch.manual_seed(seed)
    pinn = PINN(Str.shape[1])
    btr, mtr = tt(slope.ravel()[p_tr]), tt(m_tr)

    def loss():
        fs = pinn.fs(tt(Str), btr, mtr)
        return bce((1 - fs) / TAU, ytt)
    train_torch(pinn, loss, seed=seed)
    with torch.no_grad():
        def g(S, p, m):
            fs = pinn.fs(tt(S), tt(slope.ravel()[p]), tt(m))
            return torch.sigmoid((1 - fs) / TAU).numpy(), fs.numpy()
        pi, fsi = g(Sin, p_in, m_in)
        pe, fse = g(Sex, p_ex, m_ex)
        pw, _ = g(Sin, p_in, m_in + 0.3)
        c_hat, phi_hat = pinn.params(tt(Sin))
    res["PINN"] = dict(pred={"in": pi, "ex": pe}, wetter=pw,
                       fs_rmse_in=float(np.sqrt(np.mean((np.clip(fsi, 0, 5) - np.clip(fs_in, 0, 5)) ** 2))),
                       fs_rmse_ex=float(np.sqrt(np.mean((np.clip(fse, 0, 5) - np.clip(fs_ex, 0, 5)) ** 2))),
                       c_mae=float(np.mean(np.abs(c_hat.numpy() - c_true.ravel()[p_in]))),
                       phi_mae=float(np.mean(np.abs(phi_hat.numpy() - phi_true.ravel()[p_in]))))

    # physics-only baseline: uniform fresh-rock parameters everywhere (no data)
    phys = {sp: -fs_inf(FRESH_C, FRESH_PHI, slope.ravel()[p], m) for sp, p, m in (("in", p_in, m_in), ("ex", p_ex, m_ex))}
    phys_w = -fs_inf(FRESH_C, FRESH_PHI, slope.ravel()[p_in], m_in + 0.3)
    sig = lambda v: 1 / (1 + np.exp(-(1 + v) / TAU))
    res["PHYS"] = dict(pred={k: sig(v) for k, v in phys.items()}, wetter=sig(phys_w))
    if keep is not None:
        keep.update(seed=seed, y_in=y_in, y_ex=y_ex, p_in=p_in, alt_in=altered.ravel()[p_in],
                    c_true=c_true.ravel()[p_in], phi_true=phi_true.ravel()[p_in],
                    c_hat=c_hat.numpy(), phi_hat=phi_hat.numpy(),
                    preds={k: r["pred"] for k, r in res.items()}, wetter={k: r["wetter"] for k, r in res.items()}, y_tr=y_tr, fs_tr=fs_tr)
    out = {"n_pos_train": int(y_tr.sum()), "pos_rate_in": float(y_in.mean()), "pos_rate_ex": float(y_ex.mean())}
    for k, r in res.items():
        d = {}
        for split, y in (("in", y_in), ("ex", y_ex)):
            d[f"auc_{split}"] = float(roc_auc_score(y, r["pred"][split]))
            d[f"brier_{split}"] = float(brier_score_loss(y, r["pred"][split]))
            d[f"recall_{split}"] = float(((r["pred"][split] > 0.5) & (y == 1)).sum() / max(y.sum(), 1))
        # physical consistency: raising pore pressure must not lower failure probability
        d["violation_rate"] = float(np.mean(r["wetter"] < r["pred"]["in"] - 1e-3))
        for kk in ("fs_rmse_in", "fs_rmse_ex", "c_mae", "phi_mae"):
            if kk in r:
                d[kk] = r[kk]
        out[k] = d
    return out


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    summary = {"grid": [ny, nx], "dx_m": dx, "dy_m": dy, "elev_min": float(dem.min()), "elev_max": float(dem.max()),
               "altered_frac": float(altered[valid].mean()), "n_valid": int(valid.sum())}
    seeds = [1, 2, 3, 4, 5]
    runs = [run_seed(s) for s in seeds]
    summary["runs"] = runs
    # sensitivity of true unstable area to altered cohesion and pore pressure
    sens = []
    flank = valid & (slope > 20)
    for ca in (10, 20, 30, 50, 80):
        for m in (0.0, 0.5, 1.0):
            c_s = np.where(altered, ca, FRESH_C) * np.exp(0.25 * noise)
            fs = fs_inf(c_s, phi_true, slope, m)
            sens.append(dict(c_alt=ca, m=m, unstable_pct_flank=float(100 * np.mean(fs[flank] < 1)),
                             unstable_pct_altered=float(100 * np.mean(fs[flank & altered] < 1))))
    summary["sensitivity"] = sens
    # cascade: largest connected unstable patch at m = 0.5 in truth
    fs_true = fs_inf(c_true, phi_true, slope, 0.5)
    lab, n = ndimage.label((fs_true < 1) & valid)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    area = float(sizes[k - 1] * dx * dy)
    V = area * Z
    cy, cx = ndimage.center_of_mass(lab == k)
    summary["cascade"] = dict(n_patches=int(n), largest_area_km2=area / 1e6, volume_m3=V, volume_km3=V / 1e9,
                              laharz_A_m2=0.05 * V ** (2 / 3), laharz_B_km2=200 * V ** (2 / 3) / 1e6,
                              centroid_elev=float(dem[int(cy), int(cx)]), centroid_azim=float(azim[int(cy), int(cx)]))
    np.savez_compressed(f"{OUT}/maps.npz", dem=dem, slope=slope, altered=altered, fs_true=fs_true, lab=(lab == k),
                        extent=np.array([lon[0], lon[-1], lat[-1], lat[0]]))
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    # aggregate
    agg = {}
    for model in ("PHYS", "RF", "MLP", "PINN"):
        agg[model] = {k: (float(np.mean([r[model][k] for r in runs])), float(np.std([r[model][k] for r in runs])))
                      for k in runs[0][model]}
    json.dump(agg, open(f"{OUT}/agg.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1))
    print(json.dumps(agg, indent=1))
    print("pos rates", [(r["n_pos_train"], round(r["pos_rate_in"], 3), round(r["pos_rate_ex"], 3)) for r in runs])
