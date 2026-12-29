class PINNb(nn.Module):
    def __init__(self, nin, phi_lo, phi_hi, const=False):
        super().__init__(); self.const = const; self.lo, self.hi = phi_lo, phi_hi
        self.body = MLP(nin, 2) if not const else None
        if const: self.w = nn.Parameter(torch.zeros(2))
    def params(self, x):
        o = self.w.expand(x.shape[0], 2) if self.const else self.body(x)
        return 300.0 * torch.sigmoid(o[:, 0]), self.lo + (self.hi - self.lo) * torch.sigmoid(o[:, 1])
    def fs(self, x, beta, m):
        c, phi = self.params(x); b = torch.deg2rad(beta.clamp(0.5, 89.0))
        return c / (GAMMA * Z * torch.cos(b) * torch.sin(b)) + (1 - m * GAMMA_W / GAMMA) * torch.tan(torch.deg2rad(phi)) / torch.tan(b)

def pinn_variant(seed, noise=0.02, tau=0.05, phi=(15.0, 45.0), n_train=3000, const=False):
    rng = np.random.default_rng(seed)
    tr_idx = flat_idx[block[flat_idx] == 0]; te_idx = flat_idx[block[flat_idx] == 1]
    p_tr, m_tr, fs_tr, y_tr = make_set(rng, tr_idx, n_train, 0.0, 0.5, noise)
    p_in, m_in, fs_in, y_in = make_set(rng, te_idx, 20000, 0.0, 0.5, 0.0)
    p_ex, m_ex, fs_ex, y_ex = make_set(rng, te_idx, 20000, 0.8, 1.0, 0.0)
    Str, Sin, Sex = standardise(F_all[p_tr], F_all[p_in], F_all[p_ex])
    torch.manual_seed(seed)
    net = PINNb(Str.shape[1], *phi, const=const)
    bce = nn.BCEWithLogitsLoss(); ytt = tt(y_tr); btr, mtr = tt(slope.ravel()[p_tr]), tt(m_tr)
    train_torch(net, lambda: bce((1 - net.fs(tt(Str), btr, mtr)) / tau, ytt), seed=seed)
    with torch.no_grad():
        def g(S, p, m):
            f = net.fs(tt(S), tt(slope.ravel()[p]), tt(m)); return torch.sigmoid((1 - f) / tau).numpy(), f.numpy()
        pi, fsi = g(Sin, p_in, m_in); pe, fse = g(Sex, p_ex, m_ex)
        c_hat, phi_hat = [a.numpy() for a in net.params(tt(Sin))]
    ct, pt, alt = c_true.ravel()[p_in], phi_true.ravel()[p_in], altered.ravel()[p_in]
    fl_e = pe > 0.5
    return dict(auc_in=roc_auc_score(y_in, pi), auc_ex=roc_auc_score(y_ex, pe),
                brier_in=brier_score_loss(y_in, pi), brier_ex=brier_score_loss(y_ex, pe),
                recall_ex=float((fl_e & (y_ex == 1)).sum() / y_ex.sum()), flagged_ex=float(fl_e.mean()),
                precision_ex=float((fl_e & (y_ex == 1)).sum() / max(fl_e.sum(), 1)),
                c_mae=float(np.abs(c_hat - ct).mean()), phi_mae=float(np.abs(phi_hat - pt).mean()),
                c_mae_alt=float(np.abs(c_hat - ct)[alt].mean()), phi_mae_alt=float(np.abs(phi_hat - pt)[alt].mean()),
                c_mae_fresh=float(np.abs(c_hat - ct)[~alt].mean()), phi_mae_fresh=float(np.abs(phi_hat - pt)[~alt].mean()),
                fs_rmse_in=float(np.sqrt(np.mean((np.clip(fsi, 0, 5) - np.clip(fs_in, 0, 5)) ** 2))),
                phi_at_lo=float(np.mean(phi_hat < phi[0] + 0.5)), c_mean=float(c_hat.mean()), phi_mean=float(phi_hat.mean()),
                n_pos=int(y_tr.sum()))

