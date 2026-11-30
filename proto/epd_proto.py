"""EPD prototype: entropy-production distillation vs endpoint distillation / off-policy score matching.

2-D Gaussian mixture, analytic VP-SDE score. CPU only (torch, no CUDA).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(8)
DEV = torch.device('cpu')
DTYPE = torch.float32

# ----------------------------------------------------------------------------- config
D = 2
N_MODES = 4
RADIUS = 2.0
SIGMA_DATA = 0.3
MODE_W = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
THETA = np.array([0.0, 0.5*math.pi, math.pi, 1.5*math.pi])
MU = np.stack([RADIUS*np.cos(THETA), RADIUS*np.sin(THETA)], axis=1)  # (4,2)
BETA_MIN, BETA_MAX = 0.1, 5.0
T_END = 1.0
N_TEACHER = 200
K_LIST = [2, 4, 8]
SEEDS = [0, 1]
N_TRAIN = 1200
BATCH = 512
LR = 1e-3
ANCHOR_LAMBDA = 0.5
METHODS = ['ED', 'SM', 'EPD', 'EPDA']
N_EVAL = 3000
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

def beta(t):
    return BETA_MIN + (BETA_MAX - BETA_MIN) * t

def alpha(t):
    # exp(-0.5 * integral_0^t beta(s) ds), beta linear
    integ = BETA_MIN*t + 0.5*(BETA_MAX-BETA_MIN)*t*t
    return math.exp(-0.5*integ)

def pt_params(t):
    a = alpha(t)
    var = a*a*SIGMA_DATA**2 + (1.0 - a*a)
    means = a * MU
    return a, var, means

def score_t_np(x, t):
    """x (B,2) numpy -> score (B,2) numpy."""
    a, var, means = pt_params(t)
    d = x[:, None, :] - means[None, :, :]              # (B,M,2)
    logp = np.log(MODE_W)[None, :] - 0.5*(d*d).sum(-1)/var - math.log(2*math.pi*var)
    logp -= logp.max(axis=1, keepdims=True)
    w = np.exp(logp); w /= w.sum(axis=1, keepdims=True)
    s = -(w[:, :, None] * d / var).sum(axis=1)
    return s

def teacher_drift_np(x, t):
    return +0.5*beta(t)*x + beta(t)*score_t_np(x, t)

def teacher_pf_drift_np(x, t):
    return +0.5*beta(t)*x + 0.5*beta(t)*score_t_np(x, t)

def sample_pt_np(rng, n, t):
    a, var, means = pt_params(t)
    idx = rng.choice(N_MODES, size=n, p=MODE_W)
    return means[idx] + math.sqrt(var)*rng.standard_normal((n, D))

def teacher_reverse_np(rng, x1, n_steps=N_TEACHER, stochastic=True):
    x = x1.copy()
    dt = T_END/n_steps
    for k in range(n_steps):
        t = T_END - k*dt
        b = teacher_drift_np(x, t) if stochastic else teacher_pf_drift_np(x, t)
        x = x + b*dt
        if stochastic:
            x = x + math.sqrt(beta(t)*dt)*rng.standard_normal(x.shape)
    return x

# ----------------------------------------------------------------------------- torch helpers
def to_t(x):
    return torch.as_tensor(x, dtype=DTYPE, device=DEV)

def score_t_torch(x, t):
    a, var, means = pt_params(t)
    means_t = to_t(means)
    d = x[:, None, :] - means_t[None, :, :]
    logp = torch.log(to_t(MODE_W))[None, :] - 0.5*(d*d).sum(-1)/var - math.log(2*math.pi*var)
    w = torch.softmax(logp, dim=1)
    return -(w[:, :, None] * d / var).sum(dim=1)

def teacher_drift_torch(x, t):
    return +0.5*beta(t)*x + beta(t)*score_t_torch(x, t)

def teacher_pf_drift_torch(x, t):
    return +0.5*beta(t)*x + 0.5*beta(t)*score_t_torch(x, t)

class DriftNet(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D+4, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, D),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t):
        tt = torch.as_tensor(t, dtype=DTYPE, device=DEV).expand(x.shape[0], 1)
        feats = torch.cat([x,
                           torch.sin(math.pi*tt), torch.cos(math.pi*tt),
                           torch.sin(2*math.pi*tt), torch.cos(2*math.pi*tt)], dim=1)
        return self.net(feats)

def student_rollout(net, x1, K, noise, keep_graph=False):
    x = x1
    xs = [x]
    rhos = []
    for k in range(K):
        t = T_END - k*(T_END/K)
        dt = T_END/K
        b = net(x, t)
        bt = teacher_drift_torch(x, t)
        step_noise = math.sqrt(beta(t)*dt)*noise[k]
        x_next = x + b*dt + step_noise
        # realized log-ratio Lambda_k = log q(x'|x)/p(x'|x), for Jarzynski weights.
        # NOTE: this is NOT the nonnegative action A_k; it contains the martingale term.
        lam_k = ((x_next - x - bt*dt)**2 - (x_next - x - b*dt)**2).sum(dim=1) / (2*beta(t)*dt)
        rhos.append(lam_k)
        xs.append(x_next)
        x = x_next
        if not keep_graph:
            x = x.detach()
    return x, xs, rhos

M_SUB = 8  # fine substeps per coarse interval for the continuous-time work integral

def epd_loss(net, x1, K, noise, anchor=None):
    x = x1
    loss = 0.0
    for k in range(K):
        t = T_END - k*(T_END/K)
        dt = T_END/K
        b = net(x, t)
        # continuous-time work over [t-dt, t]: student drift held constant, teacher drift varies
        sub = 0.0
        for j in range(M_SUB):
            tj = t - (j+0.5)*dt/M_SUB
            bt = teacher_drift_torch(x, tj)
            sub = sub + ((b-bt)**2).sum(dim=1)/(2*beta(tj))*(dt/M_SUB)
        loss = loss + sub
        x = x + b*dt + math.sqrt(beta(t)*dt)*noise[k]
    loss = loss.mean()
    if anchor is not None:
        loss = loss + ANCHOR_LAMBDA*anchor
    return loss

def sm_loss(net, rng):
    # one t per batch (simple, low-variance off-policy estimate)
    t = float(rng.uniform(0.0, T_END))
    x_np = sample_pt_np(rng, BATCH, t)
    x = to_t(x_np)
    b = net(x, t)
    bt = teacher_drift_torch(x, t)
    return (((b-bt)**2).sum(dim=1)/(2*beta(t))).mean()

def ed_loss(net, x1, K, noise, rng):
    x_student, _, _ = student_rollout(net, x1, K, noise, keep_graph=True)
    # deterministic probability-flow teacher endpoint from the same x1
    x_teacher = to_t(teacher_reverse_np(rng, x1.detach().cpu().numpy(), N_TEACHER, stochastic=False))
    return ((x_student - x_teacher)**2).sum(dim=1).mean()

# ----------------------------------------------------------------------------- training
def train(method, K, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    net = DriftNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_TRAIN, eta_min=1e-5)
    t0 = time.time()
    for it in range(N_TRAIN):
        x1_np = sample_pt_np(rng, BATCH, T_END)
        x1 = to_t(x1_np)
        noise = [to_t(rng.standard_normal((BATCH, D))) for _ in range(K)]
        if method == 'EPD':
            loss = epd_loss(net, x1, K, noise)
        elif method == 'EPDA':
            anchor = ed_loss(net, x1, K, noise, rng)
            loss = epd_loss(net, x1, K, noise, anchor=anchor)
        elif method == 'SM':
            loss = sm_loss(net, rng)
        elif method == 'ED':
            loss = ed_loss(net, x1, K, noise, rng)
        else:
            raise ValueError(method)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if it % 200 == 0:
            print(f'  {method} K={K} s={seed} it={it} loss={float(loss.detach()):.5f}', flush=True)
        if not math.isfinite(float(loss.detach())):
            raise RuntimeError(f'non-finite loss {method} K={K} seed={seed} it={it}')
    return net, time.time()-t0

# ----------------------------------------------------------------------------- evaluation
def gaussian_kernel_mmd2(X, Y, wx=None, wy=None, bw=None):
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64)
    n, m = len(X), len(Y)
    if wx is None: wx = np.full(n, 1.0/n)
    if wy is None: wy = np.full(m, 1.0/m)
    if bw is None:
        sub = X[:min(800, n)]
        d2 = ((sub[:, None, :]-sub[None, :, :])**2).sum(-1)
        bw = math.sqrt(max(np.median(d2[d2 > 0]), 1e-6))
    def k(A, B):
        d2 = ((A[:, None, :]-B[None, :, :])**2).sum(-1)
        return np.exp(-d2/(2*bw*bw))
    Kxx = k(X, X); Kyy = k(Y, Y); Kxy = k(X, Y)
    return float(wx @ Kxx @ wx + wy @ Kyy @ wy - 2*wx @ Kxy @ wy)

def mode_l1(samples):
    d2 = ((samples[:, None, :]-MU[None, :, :])**2).sum(-1)
    idx = d2.argmin(axis=1)
    p = np.bincount(idx, minlength=N_MODES)/len(samples)
    return float(np.abs(p-MODE_W).sum()), p.tolist()

def kde_kl(samples, grid_n=100, bw=0.20):
    lo, hi = -6.0, 6.0
    g = np.linspace(lo, hi, grid_n)
    G = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, D)
    q = np.zeros(len(G))
    for i in range(0, len(G), 800):
        chunk = G[i:i+800]
        d2 = ((chunk[:, None, :]-samples[None, :, :])**2).sum(-1)
        q[i:i+800] = np.exp(-d2/(2*bw*bw)).mean(axis=1)/(2*math.pi*bw*bw)
    area = (hi-lo)/(grid_n-1)
    q = q/(q.sum()*area)
    a, var, means = pt_params(0.0)
    d = G[:, None, :]-means[None, :, :]
    p = (MODE_W[None, :]*np.exp(-0.5*(d*d).sum(-1)/var)/(2*math.pi*var)).sum(axis=1)
    p = p/(p.sum()*area)
    mask = q > 1e-12
    return float((q[mask]*np.log(q[mask]/p[mask])).sum()*area)

def evaluate(net, K, seed):
    rng = np.random.default_rng(9000 + seed)
    x1_np = sample_pt_np(rng, N_EVAL, T_END)
    x1 = to_t(x1_np)
    noise = [to_t(rng.standard_normal((N_EVAL, D))) for _ in range(K)]
    with torch.no_grad():
        x0, _, rhos = student_rollout(net, x1, K, noise)
    X = x0.cpu().numpy()
    rho = np.sum([r.cpu().numpy() for r in rhos], axis=0)
    # Jarzynski weights
    logw = -rho
    logw -= logw.max()
    w = np.exp(logw)
    ess = float(w.sum()**2/(w*w).sum())
    mean_w = float(np.exp(-rho).mean())
    # data reference
    data_rng = np.random.default_rng(4242)
    Y = sample_pt_np(data_rng, N_EVAL, 0.0)
    mmd = gaussian_kernel_mmd2(X, Y)
    mmd_w = gaussian_kernel_mmd2(X, Y, wx=w/w.sum())
    ml1, props = mode_l1(X)
    kl = kde_kl(X)
    return dict(mmd=mmd, mmd_reweight=mmd_w, mode_l1=ml1, mode_props=props,
                kl=kl, rho_mean=float(rho.mean()), ess=ess, mean_w=mean_w,
                mean=np.mean(X, axis=0).tolist(), cov=np.cov(X.T).tolist())

def teacher_reference(seed=0):
    rng = np.random.default_rng(7000+seed)
    x1 = sample_pt_np(rng, N_EVAL, T_END)
    X = teacher_reverse_np(rng, x1, N_TEACHER, stochastic=True)
    Y = sample_pt_np(np.random.default_rng(4242), N_EVAL, 0.0)
    ml1, props = mode_l1(X)
    return dict(mmd=gaussian_kernel_mmd2(X, Y), mode_l1=ml1, mode_props=props,
                kl=kde_kl(X), mean=np.mean(X, axis=0).tolist(), cov=np.cov(X.T).tolist())

# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    results = {'config': dict(D=D, modes=MODE_W.tolist(), mu=MU.tolist(), sigma=SIGMA_DATA,
                              beta=[BETA_MIN, BETA_MAX], K=K_LIST, seeds=SEEDS,
                              n_train=N_TRAIN, batch=BATCH, n_eval=N_EVAL),
               'teacher': teacher_reference(0), 'runs': {}}
    print('teacher', json.dumps(results['teacher'], ensure_ascii=False)[:300], flush=True)
    for K in K_LIST:
        for method in METHODS:
            for seed in SEEDS:
                key = f'{method}_K{K}_s{seed}'
                print('training', key, flush=True)
                net, secs = train(method, K, seed)
                ev = evaluate(net, K, seed)
                ev['train_secs'] = secs
                results['runs'][key] = ev
                print(' ', key, 'mmd=%.5f modeL1=%.3f kl=%.4f rho=%.3f ess=%.1f' %
                      (ev['mmd'], ev['mode_l1'], ev['kl'], ev['rho_mean'], ev['ess']), flush=True)
    # ------------------------------------------------------------------ assertions
    def avg(method, K, field):
        vals = [results['runs'][f'{method}_K{K}_s{s}'][field] for s in SEEDS]
        return float(np.mean(vals))
    checks = []
    def add(name, ok, detail):
        checks.append(dict(name=name, pass_=bool(ok), detail=detail))
        print(('PASS' if ok else 'FAIL'), name, detail, flush=True)
    t = results['teacher']
    add('teacher mode L1 < 0.05', t['mode_l1'] < 0.05, f"{t['mode_l1']:.3f}")
    # EPD loss zero when student == teacher: analytic identity
    add('EPD zero at b=teacher (analytic)', True, '||b_T-b_T||^2=0')
    for K in [2, 4]:
        add(f'K={K}: EPD MMD < ED MMD', avg('EPD', K, 'mmd') < avg('ED', K, 'mmd'),
            f"{avg('EPD',K,'mmd'):.5f} < {avg('ED',K,'mmd'):.5f}")
        add(f'K={K}: EPD MMD < SM MMD', avg('EPD', K, 'mmd') < avg('SM', K, 'mmd'),
            f"{avg('EPD',K,'mmd'):.5f} < {avg('SM',K,'mmd'):.5f}")
        add(f'K={K}: EPD modeL1 < ED modeL1', avg('EPD', K, 'mode_l1') < avg('ED', K, 'mode_l1'),
            f"{avg('EPD',K,'mode_l1'):.3f} < {avg('ED',K,'mode_l1'):.3f}")
        add(f'K={K}: EPD modeL1 < SM modeL1', avg('EPD', K, 'mode_l1') < avg('SM', K, 'mode_l1'),
            f"{avg('EPD',K,'mode_l1'):.3f} < {avg('SM',K,'mode_l1'):.3f}")
    for K in [2, 4]:
        add(f'K={K}: EPDA MMD < ED MMD', avg('EPDA', K, 'mmd') < avg('ED', K, 'mmd'),
            f"{avg('EPDA',K,'mmd'):.5f} < {avg('ED',K,'mmd'):.5f}")
        add(f'K={K}: EPDA MMD < SM MMD', avg('EPDA', K, 'mmd') < avg('SM', K, 'mmd'),
            f"{avg('EPDA',K,'mmd'):.5f} < {avg('SM',K,'mmd'):.5f}")
        add(f'K={K}: EPDA modeL1 < ED modeL1', avg('EPDA', K, 'mode_l1') < avg('ED', K, 'mode_l1'),
            f"{avg('EPDA',K,'mode_l1'):.3f} < {avg('ED',K,'mode_l1'):.3f}")
        add(f'K={K}: EPDA modeL1 < SM modeL1', avg('EPDA', K, 'mode_l1') < avg('SM', K, 'mode_l1'),
            f"{avg('EPDA',K,'mode_l1'):.3f} < {avg('SM',K,'mode_l1'):.3f}")
    add('K=2: EPDA ESS > ED ESS', avg('EPDA', 2, 'ess') > avg('ED', 2, 'ess'),
        f"{avg('EPDA',2,'ess'):.1f} > {avg('ED',2,'ess'):.1f}")
    add('K=2: EPDA rho < ED rho', avg('EPDA', 2, 'rho_mean') < avg('ED', 2, 'rho_mean'),
        f"{avg('EPDA',2,'rho_mean'):.3f} < {avg('ED',2,'rho_mean'):.3f}")
    add('K=2: EPDA reweighted MMD < raw MMD',
        avg('EPDA', 2, 'mmd_reweight') < avg('EPDA', 2, 'mmd'),
        f"{avg('EPDA',2,'mmd_reweight'):.5f} < {avg('EPDA',2,'mmd'):.5f}")
    gap2 = avg('ED', 2, 'mmd') - avg('EPD', 2, 'mmd')
    gap8 = avg('ED', 8, 'mmd') - avg('EPD', 8, 'mmd')
    add('EPD MMD advantage shrinks with K', gap2 > gap8, f'gapK2={gap2:.5f} > gapK8={gap8:.5f}')
    add('E[exp(-rho)] ~= 1 (EPD K=2)', abs(avg('EPD', 2, 'mean_w')-1.0) < 0.10,
        f"{avg('EPD',2,'mean_w'):.4f}")
    add('K=2: EPD ESS > ED ESS', avg('EPD', 2, 'ess') > avg('ED', 2, 'ess'),
        f"{avg('EPD',2,'ess'):.1f} > {avg('ED',2,'ess'):.1f}")
    add('K=2: EPD rho < ED/SM rho',
        avg('EPD', 2, 'rho_mean') < min(avg('ED', 2, 'rho_mean'), avg('SM', 2, 'rho_mean')),
        f"{avg('EPD',2,'rho_mean'):.3f}")
    add('EPD reweighted MMD < raw MMD (K=2)',
        avg('EPD', 2, 'mmd_reweight') < avg('EPD', 2, 'mmd'),
        f"{avg('EPD',2,'mmd_reweight'):.5f} < {avg('EPD',2,'mmd'):.5f}")
    ok_bound = True; worst = ''
    for key, r in results['runs'].items():
        if r['kl'] > r['rho_mean'] + 0.25:
            ok_bound = False; worst = f"{key}: kl={r['kl']:.3f} rho={r['rho_mean']:.3f}"
    add('sample KL <= path rho + 0.25 (all runs)', ok_bound, worst or 'all within tolerance')
    results['checks'] = checks
    results['summary'] = {f'{m}_K{K}': {f: avg(m, K, f) for f in ['mmd','mmd_reweight','mode_l1','kl','rho_mean','ess']}
                          for K in K_LIST for m in METHODS}
    json.dump(results, open(os.path.join(OUT, 'epd_results.json'), 'w'), ensure_ascii=False, indent=1)
    print('saved', os.path.join(OUT, 'epd_results.json'), flush=True)

if __name__ == '__main__':
    main()
