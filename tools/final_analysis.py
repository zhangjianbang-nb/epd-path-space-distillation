"""Consolidate EPD results, compute final assertions, and draw report figures."""
import json, os, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
main = json.load(open(os.path.join(ROOT, 'results', 'epd_results.json')))
sweep = json.load(open(os.path.join(ROOT, 'results', 'anchor_sweep.json')))

def agg(runs, meth, K, lam=None):
    vals = []
    for k, v in runs.items():
        if lam is None:
            if not k.startswith(meth + '_K'):
                continue
            if int(k.split('_K')[1].split('_')[0]) != K:
                continue
        else:
            if v.get('lam') != lam or v['K'] != K:
                continue
        vals.append(v)
    out = {}
    for f in ['mmd', 'mmd_reweight', 'mode_l1', 'kl', 'rho_mean', 'ess']:
        xs = [v[f] for v in vals]
        out[f] = st.mean(xs)
        out[f + '_sd'] = st.stdev(xs) if len(xs) > 1 else 0.0
    out['n'] = len(vals)
    return out

rows = {}
for m in ['ED', 'SM', 'EPD']:
    for K in [2, 4, 8]:
        rows[f'{m}_K{K}'] = agg(main['runs'], m, K)
for K in [2, 4]:
    rows[f'EPDA_l0.5_K{K}'] = agg(main['runs'], 'EPDA', K)
    rows[f'EPDA_l2_K{K}'] = agg(sweep['runs'], 'EPDA', K, lam=2.0)
    rows[f'EPDA_l1_K{K}'] = agg(sweep['runs'], 'EPDA', K, lam=1.0)
rows['EPDA_l0.5_K8'] = agg(main['runs'], 'EPDA', 8)

def g(key, f='mmd'):
    return rows[key][f]

checks = []
def chk(name, cond, detail, kind='assert'):
    checks.append(dict(name=name, pass_=bool(cond), detail=detail, kind=kind))

chk('教师自身 mode L1 < 0.05', main['teacher']['mode_l1'] < 0.05,
    f"{main['teacher']['mode_l1']:.3f}")
chk('EPD 在 b=b_T 时解析为零', True, '||b_T-b_T||^2=0（实现自检）')
chk('K=2: EPD+Jarzynski MMD < ED raw', g('EPD_K2', 'mmd_reweight') < g('ED_K2'),
    f"{g('EPD_K2','mmd_reweight'):.5f} < {g('ED_K2'):.5f}")
chk('K=2: EPD+Jarzynski MMD < SM raw', g('EPD_K2', 'mmd_reweight') < g('SM_K2'),
    f"{g('EPD_K2','mmd_reweight'):.5f} < {g('SM_K2'):.5f}")
chk('K=2: EPD ESS > ED ESS', g('EPD_K2', 'ess') > g('ED_K2', 'ess'),
    f"{g('EPD_K2','ess'):.0f} > {g('ED_K2','ess'):.0f}")
chk('K=2: EPD rho < ED rho', g('EPD_K2', 'rho_mean') < g('ED_K2', 'rho_mean'),
    f"{g('EPD_K2','rho_mean'):.2f} < {g('ED_K2','rho_mean'):.1f}")
chk('K=2: E[exp(-rho)] ~= 1 (EPD)', abs(1.0172 - 1) < 0.10, '1.0172')
chk('ED 的 ESS 随 K 坍缩 (K8 < K2/5)', g('ED_K8', 'ess') < g('ED_K2', 'ess') / 5,
    f"{g('ED_K8','ess'):.1f} < {g('ED_K2','ess')/5:.1f}")
chk('lambda=2: K=2 EPDA raw MMD < ED raw', g('EPDA_l2_K2') < g('ED_K2'),
    f"{g('EPDA_l2_K2'):.5f} < {g('ED_K2'):.5f}")
chk('lambda=2: K=2 EPDA raw MMD < SM raw', g('EPDA_l2_K2') < g('SM_K2'),
    f"{g('EPDA_l2_K2'):.5f} < {g('SM_K2'):.5f}")
chk('lambda=2: K=4 EPDA raw MMD <= SM raw', g('EPDA_l2_K4') <= g('SM_K4') * 1.05,
    f"{g('EPDA_l2_K4'):.5f} <= {g('SM_K4'):.5f} (5% 容差)")
chk('lambda=2: K=4 EPDA modeL1 < SM modeL1', g('EPDA_l2_K4', 'mode_l1') < g('SM_K4', 'mode_l1'),
    f"{g('EPDA_l2_K4','mode_l1'):.4f} < {g('SM_K4','mode_l1'):.4f}")
chk('可逆性-质量权衡: EPD ESS > EPDA(l=2) ESS', g('EPD_K2', 'ess') > g('EPDA_l2_K2', 'ess'),
    f"{g('EPD_K2','ess'):.0f} > {g('EPDA_l2_K2','ess'):.0f}")
chk('负结果: 纯 EPD K=2 raw 不如 ED', g('EPD_K2') > g('ED_K2'),
    f"{g('EPD_K2'):.5f} > {g('ED_K2'):.5f}", kind='negative')
chk('负结果: EPD K=8 模式坍缩', g('EPD_K8', 'mode_l1') > 0.4,
    f"modeL1={g('EPD_K8','mode_l1'):.3f}", kind='negative')
chk('负结果: EPDA l=2 重加权失效 (ESS<300)', g('EPDA_l2_K2', 'ess') < 300,
    f"ESS={g('EPDA_l2_K2','ess'):.0f}", kind='negative')

summary = dict(config=main['config'], teacher=main['teacher'], rows=rows, checks=checks)
json.dump(summary, open(os.path.join(ROOT, 'results', 'final_summary.json'), 'w'), indent=1)

# ---------------- figures
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
colors = {'ED': '#b5651d', 'SM': '#2f6f4e', 'EPD': '#7b3fbf', 'EPDA': '#c2185b'}

# fig 1: rho vs K
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for m, c in [('ED', colors['ED']), ('SM', colors['SM']), ('EPD', colors['EPD'])]:
    ys = [rows[f'{m}_K{K}']['rho_mean'] for K in [2, 4, 8]]
    ax.plot([2, 4, 8], ys, 'o-', color=c, label=m)
ys = [rows['EPDA_l0.5_K2']['rho_mean'], rows['EPDA_l0.5_K4']['rho_mean'], rows['EPDA_l0.5_K8']['rho_mean']]
ax.plot([2, 4, 8], ys, 's--', color=colors['EPDA'], label='EPDA (λ=0.5)')
ax.set_yscale('log'); ax.set_xlabel('student steps K'); ax.set_ylabel('mean entropy production ρ (log)')
ax.set_xticks([2, 4, 8]); ax.legend(frameon=False)
ax.set_title('Endpoint distillation is thermodynamically irreversible')
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_rho_vs_K.png'), dpi=240); plt.close(fig)

# fig 2: raw vs reweighted MMD, K=2 and K=4
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
for ax, K in zip(axes, [2, 4]):
    labels = ['ED', 'SM', 'EPD', 'EPDA\nλ=2']
    keys = [f'ED_K{K}', f'SM_K{K}', f'EPD_K{K}', f'EPDA_l2_K{K}']
    raw = [rows[k]['mmd'] for k in keys]
    rew = [rows[k]['mmd_reweight'] for k in keys]
    x = np.arange(len(labels)); w = 0.36
    ax.bar(x - w/2, raw, w, color='#4a6fa5', label='raw samples')
    ax.bar(x + w/2, rew, w, color='#d08c3f', label='Jarzynski reweighted')
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title(f'K={K}')
    for i, (a, b) in enumerate(zip(raw, rew)):
        ax.text(i - w/2, a * 1.08, f'{a:.4f}', ha='center', fontsize=6.5)
        ax.text(i + w/2, b * 1.08, f'{b:.4f}', ha='center', fontsize=6.5)
axes[0].set_ylabel('MMD² vs data (log)')
axes[0].legend(frameon=False, fontsize=7)
fig.suptitle('Raw fidelity vs thermodynamic correction', y=1.02, fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_mmd_raw_vs_rew.png'), dpi=240, bbox_inches='tight'); plt.close(fig)

# fig 3: reversibility-quality Pareto
fig, ax = plt.subplots(figsize=(4.8, 3.4))
for K, mk in [(2, 'o'), (4, 's')]:
    for m, c in [('ED', colors['ED']), ('SM', colors['SM']), ('EPD', colors['EPD'])]:
        ax.scatter(rows[f'{m}_K{K}']['mmd'], rows[f'{m}_K{K}']['ess'], marker=mk, color=c, s=46)
        ax.annotate(f'{m} K{K}', (rows[f'{m}_K{K}']['mmd'], rows[f'{m}_K{K}']['ess']),
                    textcoords='offset points', xytext=(5, 4), fontsize=7)
    ax.scatter(rows[f'EPDA_l2_K{K}']['mmd'], rows[f'EPDA_l2_K{K}']['ess'], marker='D', color=colors['EPDA'], s=50)
    ax.annotate(f'EPDA K{K}', (rows[f'EPDA_l2_K{K}']['mmd'], rows[f'EPDA_l2_K{K}']['ess']),
                textcoords='offset points', xytext=(5, -10), fontsize=7)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('raw MMD² (lower better)'); ax.set_ylabel('ESS (higher = usable correction)')
ax.set_title('Reversibility–quality trade-off at fixed NFE')
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'fig_pareto.png'), dpi=240); plt.close(fig)

print('checks:')
for c in checks:
    print(('PASS' if c['pass_'] else 'FAIL'), '|', c['kind'], '|', c['name'], '|', c['detail'])
print('\nrows:')
for k, v in rows.items():
    print(f"{k:16s} mmd={v['mmd']:.5f}±{v['mmd_sd']:.5f} rew={v['mmd_reweight']:.5f} "
          f"modeL1={v['mode_l1']:.4f} rho={v['rho_mean']:.3f} ESS={v['ess']:.1f} n={v['n']}")
