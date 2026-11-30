"""Draw the bound-check figure: E[Lambda] vs KL(q||p_K) vs KL(q||p_200)."""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
r = json.load(open(os.path.join(ROOT, 'results', 'bound_check.json')))['runs']
methods = list(r.keys())
labels = ['E[Λ] (path action)', 'KL(q‖p_K) (discrete teacher)', 'KL(q‖p_200) (data-side teacher)']
colors = ['#4a6fa5', '#2f6f4e', '#b5651d']
fig, ax = plt.subplots(figsize=(5.4, 3.2))
x = np.arange(len(methods)); w = 0.26
for i, (lab, c) in enumerate(zip(labels, colors)):
    vals = [r[m]['lam_mean'] if i == 0 else (r[m]['kl_q_pK'] if i == 1 else r[m]['kl_q_p200']) for m in methods]
    ax.bar(x + (i-1)*w, vals, w, color=c, label=lab)
    for j, v in enumerate(vals):
        ax.text(x[j] + (i-1)*w, v*1.06, f'{v:.2f}', ha='center', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(methods)
ax.set_ylabel('nats'); ax.set_title('The bound holds for p_K, not for p_0 (K=2)', pad=26)
ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.canvas.draw()
lb = ax.get_legend().get_window_extent(); tb = ax.title.get_window_extent()
assert not lb.overlaps(tb), 'legend overlaps title'
fb = fig.bbox
assert lb.x0 >= fb.x0 and lb.x1 <= fb.x1 and lb.y0 >= fb.y0 and lb.y1 <= fb.y1, 'legend outside figure'
print('legend/title bbox OK', [round(v) for v in lb.bounds], [round(v) for v in tb.bounds])
fig.savefig(os.path.join(ROOT, 'results', 'fig_bound.png'), dpi=240, bbox_inches='tight'); plt.close(fig)
print('saved fig_bound.png')
