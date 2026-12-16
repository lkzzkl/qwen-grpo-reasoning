"""Generate the report's static figures from the completed analysis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    analysis = json.loads((root / 'analysis.json').read_text())
    out = root / 'plots'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'savefig.bbox': 'tight'})
    colors = {'all_correct': '#2878a5', 'mixed': '#e49b31', 'all_wrong': '#aeb8c2'}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.3, 1]})
    keys = ['all_correct', 'mixed', 'all_wrong']
    steps = sorted(map(int, analysis['groups_by_step']))
    cumulative = np.array([[analysis['groups_by_step'][str(s)][k] for s in steps] for k in keys]).cumsum(axis=1)
    cumulative = cumulative / np.array(steps)[None, :] * 100
    axes[0].stackplot(steps, cumulative, labels=['All correct', 'Mixed', 'All wrong'],
                      colors=[colors[k] for k in keys], alpha=.95)
    axes[0].set(xlim=(1, 128), ylim=(0, 100), xlabel='Training step', ylabel='Cumulative group fraction (%)',
                title='Cumulative training group proportions')
    axes[0].legend(loc='lower left', ncol=3, fontsize=8.5, framealpha=.95)
    totals = [analysis['groups_total'][k] for k in keys]
    axes[1].barh(['All correct', 'Mixed', 'All wrong'], totals, color=[colors[k] for k in keys], height=.6)
    for i, n in enumerate(totals):
        axes[1].text(n + 1, i, f'{n} ({n/128:.1%})', va='center', fontsize=9)
    axes[1].set(xlim=(0, max(totals) * 1.45), xlabel='Groups (128 total)', title='One epoch; four rollouts per group')
    axes[1].invert_yaxis()
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(out / f'training_signal.{ext}', dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, (key, name) in zip(axes, [('math500', 'MATH-500 (500 questions)'), ('aime', 'AIME 2024–2026 (90 questions)')]):
        result = analysis['benchmarks'][key]
        for arm, label, color in [('original', 'Before GRPO (paired seed)', '#2878a5'), ('grpo', 'After GRPO (one run)', '#c37426')]:
            ax.plot([1, 4, 8], [100 * result[arm][f'pass@{k}'] for k in [1, 4, 8]],
                    marker='o', color=color, label=label)
        ax.set(xlabel='Sampling budget k', ylabel='Estimated pass@k (%)', xticks=[1, 4, 8], title=name)
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=8.5, loc='lower right')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(out / f'pass_at_k.{ext}', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
