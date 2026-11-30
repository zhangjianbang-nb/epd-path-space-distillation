"""Sweep ANCHOR_LAMBDA for EPDA at K=2 and K=4 (2 seeds)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import proto.epd_proto as P

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'anchor_sweep.json')
LAMS = [1.0, 2.0]
KS = [2, 4]
SEEDS = [0, 1]

res = {'lams': LAMS, 'runs': {}}
for lam in LAMS:
    P.ANCHOR_LAMBDA = lam
    for K in KS:
        for s in SEEDS:
            t0 = time.time()
            net, _ = P.train('EPDA', K, s)
            ev = P.evaluate(net, K, s)
            key = f'EPDA_l{lam}_K{K}_s{s}'
            res['runs'][key] = dict(lam=lam, K=K, seed=s, **ev)
            print(key, f"mmd={ev['mmd']:.5f} rew={ev['mmd_reweight']:.5f} "
                  f"modeL1={ev['mode_l1']:.4f} rho={ev['rho_mean']:.3f} ess={ev['ess']:.1f} "
                  f"t={time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(OUT, 'w'), indent=1)
print('DONE')
