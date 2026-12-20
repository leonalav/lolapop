"""Pareto plot, results table and gate summary from every finished evaluation.

    python -m jepa_interp.eval.report [--runs runs]

Writes pareto_D3.png and results_table.md, and refreshes the summary at the top of GATES.md. Thresholds are those of
docs/PRD.md section 9. The latent arm and K used for G4 and G5 are chosen on val_D3, never on a test split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

ARMS = {'a0_direct': 'A0 direct', 'a0p_direct_pm': 'A0+ param-matched', 'a1_cot': 'A1 chain of thought',
        'a2_latent': 'A2 latent', 'a3_latent_step': 'A3 latent, step targets'}
LATENT = ('a2_latent', 'a3_latent_step')
KS = (1, 2, 4, 8, 16)
NOISE = 1.5
BEGIN, END = '<!-- summary:begin -->', '<!-- summary:end -->'


def collect(runs: Path) -> dict:
    """{arm: {split or split_kK: {metric: [value per seed]}}}"""
    found = {}
    for path in sorted(runs.glob('*/seed*/summary_*.json')):
        arm, name = path.parts[-3], path.stem.removeprefix('summary_')
        if arm in ARMS and 'first' not in name:
            entry = found.setdefault(arm, {}).setdefault(name, {})
            for key, value in json.loads(path.read_text()).items():
                if isinstance(value, (int, float)):
                    entry.setdefault(key, []).append(value)
    return found


def mean(results, arm, name, key='em'):
    values = results.get(arm, {}).get(name, {}).get(key)
    return statistics.fmean(values) if values else None


def best_latent(results) -> tuple[str, int] | None:
    """(arm, K) with the highest val_D3 EM among evaluated ones; ties go to the smaller K."""
    options = [(mean(results, arm, f'val_D3_k{k}'), -k, arm) for arm in LATENT for k in KS
               if mean(results, arm, f'val_D3_k{k}') is not None and mean(results, arm, f'test_D3_k{k}') is not None]
    if not options:
        return None
    _, k, arm = max(options)
    return arm, -k


def gates(results: dict, g2: list[dict] = ()) -> dict:
    """{gate: {'pass': bool, numbers...}} for every gate whose inputs exist."""
    out = {}
    a0, a1 = mean(results, 'a0_direct', 'test_D3'), mean(results, 'a1_cot', 'test_D3')
    if a0 is not None and a1 is not None:
        out['G1 Headroom'] = {'pass': a1 - a0 >= 15 and a1 >= 70, 'A0': a0, 'A1': a1, 'gap': a1 - a0}
    if g2:
        best = max(g2, key=lambda s: s['em'])
        out['G2 Decodability'] = {'pass': best['em'] >= 98, 'best_mode': best['mode'], 'layer': best['layer'],
                                  'em': best['em']}
    d1, latent_d1 = mean(results, 'a0_direct', 'test_D1'), mean(results, 'a2_latent', 'test_D1_k1')
    if d1 is not None and latent_d1 is not None:
        out['G3 Sanity'] = {'pass': abs(latent_d1 - d1) <= 5, 'A0_D1': d1, 'A2_K1_D1': latent_d1}
    best = best_latent(results)
    if best and a0 is not None and a1 is not None:
        arm, k = best
        em = mean(results, arm, f'test_D3_k{k}')
        ratio = mean(results, arm, f'test_D3_k{k}', 'mean_gen_tokens') / mean(results, 'a0_direct', 'test_D3', 'mean_gen_tokens')
        curve = [mean(results, arm, f'test_D3_k{i}') for i in KS if i <= 8]
        steady = None not in curve and all(v >= max(curve[:i + 1]) - NOISE for i, v in enumerate(curve))
        closed = round((em - a0) / (a1 - a0), 3) if a1 > a0 else None
        out['G4 Thesis'] = {'pass': closed is not None and closed >= 0.5 and ratio <= 1.1 and steady, 'arm': arm, 'K': k,
                            'em': em, 'gap_closed': closed, 'token_ratio_to_A0': round(ratio, 3),
                            'em_by_K_1_2_4_8': curve, 'no_drop_from_K1_to_K8': steady}
        nearest = mean(results, arm, f'test_D3_k{k}', 'latent_nn_em')
        if nearest is not None:
            out['G5 Faithfulness (not a gate)'] = {'pass': nearest - em <= 3, 'latent_em': nearest, 'decoded_em': em,
                                                   'difference': nearest - em}
    return out


def gate_summary(found: dict) -> str:
    show = lambda v: f'{v:.2f}' if isinstance(v, float) else str([round(x, 2) if x is not None else None for x in v]) \
        if isinstance(v, list) else str(v)
    lines = [BEGIN, '## Summary', '', '| Gate | Result | Numbers |', '|---|---|---|']
    for name, gate in found.items():
        numbers = ', '.join(f'{k} {show(v)}' for k, v in gate.items() if k != 'pass')
        lines.append(f"| {name} | {'PASS' if gate['pass'] else 'FAIL'} | {numbers} |")
    thesis = found.get('G4 Thesis')
    verdict = 'not decided yet' if thesis is None else 'PASS' if thesis['pass'] else 'FAIL'
    return '\n'.join([*lines, '', f'**Thesis: {verdict}**', END])


def write_gates(path: Path, summary: str) -> None:
    text = path.read_text() if path.exists() else '# Gate results\n\nThresholds: docs/PRD.md section 9.\n'
    if BEGIN in text:
        text = re.sub(re.escape(BEGIN) + '.*?' + re.escape(END), lambda _: summary, text, flags=re.S)
    else:
        title, rest = text.split('\n', 1)
        text = f'{title}\n\n{summary}\n{rest}'
    path.write_text(text)


def spread(values, digits=1) -> str:
    text = f'{statistics.fmean(values):.{digits}f}'
    return text + (f' ± {statistics.stdev(values):.{digits}f}' if len(values) > 1 else '')


def table(results: dict) -> str:
    lines = ['# Results', '', 'EM in percent. Tokens are decode steps including end-of-text. ± is the standard deviation over '
             'seeds. Wall-clock time is for reference only.', '',
             '| Arm | Split | K | EM | Tokens | GFLOPs per example | Wall s | Latent EM | Seeds |', '|' + '---|' * 9]
    for arm, label in ARMS.items():
        order = lambda name: (name.split('_k')[0], int(name.split('_k')[1]) if '_k' in name else 0)
        for name in sorted(results.get(arm, {}), key=order):
            r, (split, _, k) = results[arm][name], name.partition('_k')
            nearest = spread(r['latent_nn_em']) if 'latent_nn_em' in r else ''
            lines.append(f"| {label} | {split} | {k} | {spread(r['em'])} | {spread(r['mean_gen_tokens'])} | "
                         f"{spread([v / 1e9 for v in r['mean_flops']])} | {spread(r['wall_s'], 0)} | {nearest} | {len(r['em'])} |")
    return '\n'.join(lines) + '\n'


def plot(results: dict, path: Path, note: str = '') -> None:
    """EM on test_D3 against tokens. Baselines are labelled points in ink; each latent arm is a line over K."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ink, muted, grid = '#191919', '#666666', '#e6e6e6'
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160, facecolor='#ffffff')
    markers, tokens = {'a0_direct': 'o', 'a0p_direct_pm': 's', 'a1_cot': 'D'}, []
    for arm, marker in markers.items():
        r = results.get(arm, {}).get('test_D3')
        if r:
            x, y = statistics.fmean(r['mean_gen_tokens']), statistics.fmean(r['em'])
            error = statistics.stdev(r['em']) if len(r['em']) > 1 else None
            ax.errorbar(x, y, yerr=error, fmt=marker, ms=9, color=muted, mec='#ffffff', mew=1.5, ecolor=muted, zorder=4)
            left = arm == 'a1_cot'
            ax.annotate(f'{ARMS[arm]}  {y:.1f}%', (x, y), xytext=(-10 if left else 10, 0), textcoords='offset points',
                        ha='right' if left else 'left', va='center', color=ink, fontsize=9.5)
            tokens.append(x)
    for arm, color in zip(LATENT, ('#257de0', '#f47230')):
        points = [(k, results[arm][f'test_D3_k{k}']) for k in KS if f'test_D3_k{k}' in results.get(arm, {})]
        if not points:
            continue
        x = [statistics.fmean(r['mean_gen_tokens']) for _, r in points]
        y = [statistics.fmean(r['em']) for _, r in points]
        ax.plot(x, y, color=color, lw=2, marker='o', ms=8, mec='#ffffff', mew=1.5, zorder=5, label=f'{ARMS[arm]}, K = 1 to 16')
        for i in {0, len(points) - 1}:
            ax.annotate(f'K={points[i][0]}  {y[i]:.1f}%', (x[i], y[i]), xytext=(-9, 0), textcoords='offset points',
                        ha='right', va='center', color=ink, fontsize=9)
        tokens += x
    ax.set_xscale('log')
    ax.set_xlim(min(tokens) / 2, max(tokens) * 1.6)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200, 500]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel('Mean generated tokens per answer (log scale)', color=muted)
    ax.set_ylabel('Exact match, %', color=muted)
    ax.set_title('Accuracy against tokens written, D3 test programs (17-32 steps)' + note, loc='left', color=ink, fontsize=11.5)
    ax.grid(color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, loc='lower right', labelcolor=ink, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    runs = parser.parse_args(argv).runs
    results = collect(runs)
    summary = gate_summary(gates(results, [json.loads(p.read_text()) for p in sorted(runs.glob('g2/*/summary_val.json'))]))
    write_gates(runs / 'GATES.md', summary)
    (runs / 'results_table.md').write_text(table(results))
    if any('test_D3' in name for arm in results.values() for name in arm):
        plot(results, runs / 'pareto_D3.png')
    print(summary)


if __name__ == '__main__':
    main()
