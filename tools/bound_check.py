"""Verify the corrected bound: KL(q0 || p0^K) <= E[action], while KL(q0 || p0) is NOT bounded.
Also check that the realized log-ratio Lambda is negative on some trajectories (so E[e^-Lambda] can exceed 1).
"""
import sys, os, json, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import proto.epd_proto as P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'bound_check.json')
N = 4000
GRID = 90
BW = 0.20
LO, HI = -6.0, 6.0

def kde_grid(samples):
    g = np.linspace(LO, HI, GRID)
    G = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    q = np.zeros(len(G))
    for i in range(0, len(G), 800):
        chunk = G[i:i+800]
        d2 = ((chunk[:, None, :] - samples[None, :, :])**2).sum(-1)
        q[i:i+800] = np.exp(-d2/(2*BW*BW)).mean(axis=1)
    area = (HI-LO)/(GRID-1)
    return G, q/(q.sum()*area), area

def kl_grid(qs, ps):
    _, q, area = kde_grid(qs)
    _, p, _ = kde_grid(ps)
    m = (q > 1e-14) & (p > 1e-14)
    return float((q[m]*np.log(q[m]/p[m])).sum()*area)

def student_stats(net, K, seed):
    rng = np.random.default_rng(1234+seed)
    x1 = P.to_t(P.sample_pt_np(rng, N, P.T_END))
    noise = [P.to_t(rng.standard_normal((N, P.D))) for _ in range(K)]
    with P.torch.no_grad():
        x0, _, rhos = P.student_rollout(net, x1, K, noise)
    lam = np.sum([r.cpu().numpy() for r in rhos], axis=0)
    return x0.cpu().numpy(), lam

def teacher_samples(n_steps, seed):
    rng = np.random.default_rng(777+seed)
    x1 = P.sample_pt_np(rng, N, P.T_END)
    return P.teacher_reverse_np(rng, x1, n_steps, stochastic=True)

res = {'runs': {}}
for method in ['EPD', 'EPDA']:
    net, _ = P.train(method, 2, 0)
    xs, lam = student_stats(net, 2, 0)
    y2 = teacher_samples(2, 0)
    y200 = teacher_samples(200, 1)
    ydata = P.sample_pt_np(np.random.default_rng(4242), N, 0.0)
    # action A = E[Lambda] because martingale term has zero mean; use Lambda mean as estimator
    res['runs'][method] = dict(
        lam_mean=float(lam.mean()), lam_sd=float(lam.std()),
        lam_min=float(lam.min()), lam_q05=float(np.quantile(lam, 0.05)),
        lam_q95=float(np.quantile(lam, 0.95)),
        frac_negative=float((lam < 0).mean()),
        kl_q_pK=kl_grid(xs, y2),
        kl_q_p200=kl_grid(xs, y200),
        kl_pK_p200=kl_grid(y2, y200),
        kl_pK_data=kl_grid(y2, ydata),
        kl_q_data=kl_grid(xs, ydata),
    )
    print(method, json.dumps(res['runs'][method], indent=1), flush=True)

json.dump(res, open(OUT, 'w'), indent=1)
print('saved', OUT)
