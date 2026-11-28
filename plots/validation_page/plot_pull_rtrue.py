"""
Pull = (r - r_true) / sigma against the true r, profile scheme (left) and
Bayesian tree (right): detections filled blue circles, upper limits open
orange triangles (colours of plot_r_sets.py).

  python plots/validation_page/plot_pull_rtrue.py <root>/final_table.csv <out.png> [--kind rand]
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('table'); ap.add_argument('out'); ap.add_argument('--kind', default='rand')
a = ap.parse_args()
d = pd.read_csv(a.table)
d = d[d.kind == a.kind]
C_DET, C_UL, ink, soft = '#2a6fdb', '#d9822b', '#2f3640', '#8a919c'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': soft, 'xtick.color': soft, 'ytick.color': soft, 'axes.labelcolor': ink})
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
for ax, k, name in zip(axs, 'pt', ('Profile scheme', 'Bayesian tree')):
    ax.set_facecolor('#f7f7f5')
    rt = 1e3 * d.r_true
    pull = (d[f'{k}_r'] - d.r_true) / d[f'{k}_sig']
    ax.axhspan(-1, 1, color='white', zorder=0)
    ax.axhline(0, color=soft, lw=0.9, zorder=1)
    det = d[f'{k}_concl'] == 'r_detection'
    ax.scatter(rt[det], pull[det], s=40, marker='o', c=C_DET, edgecolors='none', zorder=3)
    ax.scatter(rt[~det], pull[~det], s=50, marker='v', facecolors='white', edgecolors=C_UL,
               linewidths=1.4, zorder=3)
    ax.set_xlabel('true r  [10$^{-3}$]', fontsize=11)
    ax.set_title(f'{name}: mean pull {pull.mean():+.2f} ± {pull.std(ddof=1) / len(pull) ** 0.5:.2f}',
                 loc='left', fontsize=12, color=ink, fontweight='bold')
axs[0].set_ylabel('pull = (r − r$_{true}$) / σ', fontsize=11)
h = [Line2D([], [], marker='o', ls='', mfc=C_DET, mec=C_DET, ms=7, label='r detection'),
     Line2D([], [], marker='v', ls='', mfc='white', mec=C_UL, mew=1.4, ms=8, label='upper limit')]
fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, fontsize=10.5, labelcolor=ink)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(a.out, dpi=140, facecolor='white')
print('written', a.out)
