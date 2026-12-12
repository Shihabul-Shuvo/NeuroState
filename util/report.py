from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .utils import log, load_json
from .hypotheses import HYPS
from .evaluate import CATEGORIES, FORECASTERS, INTERVALS
from .rule import VARIANTS


INK = '#4a4a4a'
GRID = '#e7e7e7'
SHADE = '#efefef'
BLUE, ORANGE, AQUA, YELLOW, VIOLET = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2'
METHOD_STYLES = {'NeuroState': (BLUE, 'o', '-'), 'Integrated BMS': (ORANGE, 's', '--'), 'Nominal BMS': (AQUA, '^', ':')}
FORECAST_STYLES = {'C3': (BLUE, 'o', '-'), 'C1': (ORANGE, 's', '--'), 'C1n': (AQUA, '^', ':'), 'C2': (YELLOW, 'D', '-.')}
FORECAST_NAMES = {'C0': 'C0 No attribution', 'C1n': 'C1n Nominal BMA', 'C1': 'C1 Integrated Bayes', 'C2': 'C2 Stacking', 'C3': 'C3 NeuroState'}
CATEGORY_COLOURS = dict(zip(CATEGORIES, (BLUE, ORANGE, AQUA, YELLOW, VIOLET)))
INJECTION_NAMES = {'eeg_burst': 'EEG burst', 'bold_spike': 'BOLD motion spike', 'hrf_shift': 'HRF latency shift', 'clock_offset': 'Clock offset',
                   'latent_switch': 'Latent switch'}
U_DELTA = 1.0
STYLE = {
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 12, 'axes.labelsize': 12.5, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5, 'legend.fontsize': 11,
    'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.linewidth': 1.2, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2, 'xtick.major.size': 4, 'ytick.major.size': 4,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'legend.frameon': False, 'legend.handlelength': 1.8, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'pdf.fonttype': 42,
}


def num(x, digits):
    return 'n/a' if x is None or not np.isfinite(x) else f'{x:.{digits}f}'


def ci(s, digits=1, sign=True):
    if not s or s.get('point') is None:
        return 'n/a'
    f = f'+.{digits}f' if sign else f'.{digits}f'
    return f'{s["point"]:{f}} [{s["lo"]:.{digits}f}, {s["hi"]:.{digits}f}]'


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png', dpi=300)
    plt.close(fig)


def panel(ax, letter):
    ax.set_title(f'({letter})', loc='left', fontweight='bold')


def write_table(rows, columns, title, out, name, note=''):
    with open(out / f'{name}.md', 'w') as f:
        f.write(f'### {title}\n\n| ' + ' | '.join(columns) + ' |\n|' + '|'.join(['---'] * len(columns)) + '|\n')
        f.writelines('| ' + ' | '.join(str(v) for v in row) + ' |\n' for row in rows)
        f.write(f'\n{note}\n' if note else '')
    tex = lambda v: str(v).replace('%', '\\%').replace('_', '\\_').replace('{', '\\{').replace('}', '\\}')
    with open(out / f'{name}.tex', 'w') as f:
        f.write(f'\\begin{{table}}[t]\n\\centering\n\\caption{{{tex(title)}}}\n\\label{{{name}}}\n\\small\n')
        f.write('\\begin{tabular}{@{}l' + 'c' * (len(columns) - 1) + '@{}}\n\\toprule\n' + ' & '.join(tex(c) for c in columns) + ' \\\\\n\\midrule\n')
        f.writelines(' & '.join(tex(v) for v in row) + ' \\\\\n' for row in rows)
        f.write('\\bottomrule\n\\end{tabular}\n' + (f'\\par\\footnotesize {tex(note)}\n' if note else '') + '\\end{table}\n')
    pd.DataFrame(rows, columns=columns).to_csv(out / f'{name}.csv', index=False)


def fig_sim_results(sim, real, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), gridspec_kw={'width_ratios': [1, 1, 1.15], 'wspace': 0.32})
    ax = axes[0]
    sweep = pd.DataFrame(sim['sweep'])
    ax.axvspan(sweep['delta'].min(), U_DELTA, color=SHADE, zorder=0)
    ax.fill_between(sweep['delta'], sweep['lo'], sweep['hi'], color=BLUE, alpha=0.22, lw=0, zorder=1)
    ax.plot(sweep['delta'], sweep['point'], color=BLUE, marker='o', ms=6, lw=2, zorder=3)
    ax.axhline(0.0, color='#a0a0a0', lw=1.0, zorder=2)
    ax.axhline(-sim['noninferiority']['m0'], color=INK, ls=':', lw=1.4, zorder=2)
    ax.text(sweep['delta'].max(), -sim['noninferiority']['m0'], r'$-m_0$', ha='right', va='bottom')
    ax.set_xlabel(r'misspecification $\delta$')
    ax.set_ylabel('C3 $-$ max(C1, C2) (nats/event)')
    panel(ax, 'a')
    ax = axes[1]
    rc = sim['risk_coverage']
    cov = np.asarray(rc['coverage'])
    k = int(np.argmin(np.abs(cov - rc['operating_point'])))
    for name, (colour, marker, ls) in METHOD_STYLES.items():
        ax.plot(cov, rc[name], color=colour, ls=ls, lw=2, label=name)
        ax.plot(cov[k], rc[name][k], color=colour, marker=marker, ms=8, mec='white', mew=1.5, ls='none')
    ax.set_xlabel('coverage')
    ax.set_ylabel('selective risk')
    ax.legend(loc='best', fontsize=10)
    panel(ax, 'b')
    ax = axes[2]
    ident = sim.get('identifiability')
    if ident:
        sd, snr = np.asarray(ident['latency_sd']), np.asarray(ident['snr'])
        mesh = ax.pcolormesh(sd, snr, np.asarray(ident['estar']), shading='nearest', cmap='Blues', vmin=0.0, vmax=0.5)
        if np.ptp(np.asarray(ident['unresolved'])) > 0 and len(sd) > 1 and len(snr) > 1:
            ax.contour(sd, snr, np.asarray(ident['unresolved']), levels=[0.5], colors=INK, linestyles='--', linewidths=1.8)
        if real and real.get('operating_range'):
            (x0, x1), (y0, y1) = real['operating_range']['latency_sd'], real['operating_range']['snr']
            ax.add_patch(Rectangle((x0, y0), max(x1 - x0, 0.05), max(y1 - y0, 0.3), fill=False, ec=ORANGE, lw=2.2))
        fig.colorbar(mesh, ax=ax, label=r'$e^*(H_N, H_D)$')
        ax.set_xlabel('latency SD (s)')
        ax.set_ylabel('EEG SNR (dB)')
    panel(ax, 'c')
    save(fig, out, 'fig_sim_results')


def fig_sim_verdicts(sim, out):
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    left = np.zeros(len(HYPS))
    for cat in CATEGORIES:
        share = 100.0 * np.array([sim['verdicts'][h][cat] for h in HYPS])
        ax.barh(np.arange(len(HYPS)), share, left=left, color=CATEGORY_COLOURS[cat], edgecolor='white', lw=1.5, height=0.7, label=cat)
        left += share
    ax.set_yticks(np.arange(len(HYPS)))
    ax.set_yticklabels([f'${h[0]}_{{{h[1:]}}}$' for h in HYPS])
    ax.set_ylim(len(HYPS) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel('share of simulated test events (%)')
    ax.set_ylabel('generating cause')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2, handletextpad=0.4)
    save(fig, out, 'fig_sim_verdicts')


def fig_real_outputs(real, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), gridspec_kw={'width_ratios': [1.3, 1, 1], 'wspace': 0.3})
    ax = axes[0]
    ex = real['example']
    t0, t1 = ex['split']
    t, y = np.asarray(ex['trace_t']) - t0, np.asarray(ex['trace_y'])
    tv = t[t >= t1 - t0]
    shown = t >= -20.0
    for band, name in ((ex['band_C3'], 'C3'), (ex['band_C2'], 'C2')):
        band = np.asarray(band)
        if name == 'C3':
            ax.fill_between(tv, band[1], band[2], color=BLUE, alpha=0.25, lw=0, label='NeuroState 90%')
            ax.plot(tv, band[0], color=BLUE, lw=1.8)
        else:
            ax.plot(tv, band[1], color=YELLOW, ls='--', lw=1.8, label='stacking 90%')
            ax.plot(tv, band[2], color=YELLOW, ls='--', lw=1.8)
    past = shown & (t < t1 - t0)
    ax.plot(t[past], y[past], 'o', color=INK, ms=5, label='observed')
    ax.plot(t[t >= t1 - t0], y[t >= t1 - t0], 'o', mfc='white', mec=INK, ms=6, mew=1.4, label='held out')
    for x in (0.0, t1 - t0):
        ax.axvline(x, color='#a0a0a0', ls=':', lw=1.2)
    members = [f'{HYPS[h]} {w:.2f}' for h, (p, w) in enumerate(zip(ex['plaus'], ex['w_rule'])) if p]
    ax.text(1.0, 1.02, r'$\mathcal{P}$: ' + ', '.join(members), transform=ax.transAxes, ha='right', va='bottom', fontsize=10.5)
    ax.set_xlabel(r'time from $t_0$ (s)')
    ax.set_ylabel(f'BOLD parcel {ex["parcel"] + 1} (%)')
    ax.legend(loc='best', fontsize=9.5, ncol=2, columnspacing=1.0)
    panel(ax, 'a')
    ax = axes[1]
    s = real['per_participant']
    values = np.sort(np.asarray(s['values']))
    ax.axhspan(s['lo'], s['hi'], color=BLUE, alpha=0.15, lw=0)
    ax.axhline(s['point'], color=BLUE, lw=2)
    ax.axhline(0.0, color='#a0a0a0', lw=1.0)
    ax.plot(np.arange(1, len(values) + 1), values, 'o', color=BLUE, ms=7, mec='white', mew=1.2)
    ax.set_xlabel('participant (sorted)')
    ax.set_ylabel(r'C3 $-$ C2 BOLD NLL ($\times10^{-3}$)')
    panel(ax, 'b')
    ax = axes[2]
    levels = np.asarray(real['coverage']['levels'])
    ax.axhline(0.0, color='#a0a0a0', lw=1.0)
    for name in INTERVALS:
        colour, marker, ls = FORECAST_STYLES[name]
        ax.plot(levels, real['coverage'][name], color=colour, marker=marker, ls=ls, lw=2, ms=6, label=FORECAST_NAMES[name])
    ax.set_xlabel('nominal coverage')
    ax.set_ylabel('coverage error')
    ax.legend(loc='best', fontsize=9.5)
    panel(ax, 'c')
    save(fig, out, 'fig_real_outputs')


def tab_attribution(sim, out):
    rows = []
    for name, m in sim['table'].items():
        forced_only = name in ('SLDS posterior', 'System/observer')
        rows.append([name, '--' if forced_only else num(m['F1'], 3), num(m['FN'], 1), num(m['RecN'], 1), num(m['OC'], 1),
                     '--' if forced_only else num(m['SR'], 3), '--' if forced_only else num(m['ECE'], 3)])
    write_table(rows, ['Method', 'F1', 'FN', 'RecN', 'OC', 'SR', 'ECE'], 'Attribution on held-out simulation generators', out, 'tab_attribution',
                f'{sim["text"]["n_events"]} test events, {sim["text"]["n_near"]} near-equivalent; SR at the default coverage.')


def tab_forecast(real, out):
    rows = [[FORECAST_NAMES[n], num(real['ladder'][n]['bold'], 3), 'reference' if n == 'C2' else ci(real['ladder'][n]['delta']),
             num(real['ladder'][n]['eeg'], 3)] for n in FORECASTERS]
    p = real['primary']
    write_table(rows, ['Predictor', 'BOLD NLL', 'Delta vs C2 (x1e-3)', 'EEG NLL'], 'Held-out forecasting on window V', out, 'tab_forecast',
                f'{real["participants"]} participants, {real["events"]} scored events; Holm-adjusted p: C3 vs C1 {p["C3 vs C1"]["p_holm"]:.4f}, '
                f'C3 vs C2 {p["C3 vs C2"]["p_holm"]:.4f}.')


def tab_injection(real, out):
    inj = real['injections']
    rows = [[INJECTION_NAMES[k], num(v['SLDS'], 1), num(v['Int. BMS'], 1), num(v['NeuroState'], 1), f'{num(v["share"], 1)} ({v["class"]})']
            for k, v in inj.items() if k != 'latent_switch']
    v = inj['latent_switch']
    rows.append([INJECTION_NAMES['latent_switch'], num(v['SLDS'], 1), num(v['Int. BMS'], 1), num(v['NeuroState'], 1), '--'])
    write_table(rows, ['Injection', 'SLDS', 'Int. BMS', 'NeuroState', 'Class share'], 'Injections into held-out runs', out, 'tab_injection',
                'Rise in HN attributions (points) relative to the unmodified run; last row: HN sensitivity (%).')


def tab_ablation(sim, real, out):
    rows = []
    for name, _ in VARIANTS:
        m = sim['ablation'][name] if sim else {}
        rows.append([name, num(m.get('SR'), 3), num(m.get('OC'), 1), num(m.get('FN'), 1), ci(real['ablation'][name]) if real else 'n/a'])
    write_table(rows, ['Variant', 'SR', 'OC', 'FN', 'Real Delta (x1e-3)'], 'Ablations', out, 'tab_ablation')


def stage_report(args, ws):
    results = load_json(ws.metrics / 'results.json')
    other = Path(args.output_dir).parent / ('real' if args.experiment == 'sim' else 'sim') / 'metrics' / 'results.json'
    if other.exists():
        results = {**load_json(other), **results}
    sim, real, out = results.get('sim'), results.get('real'), ws.report
    with plt.rc_context(STYLE):
        if sim:
            fig_sim_results(sim, real, out)
            fig_sim_verdicts(sim, out)
        if real:
            fig_real_outputs(real, out)
    if sim:
        tab_attribution(sim, out)
    if real:
        tab_forecast(real, out)
        tab_injection(real, out)
    tab_ablation(sim, real, out)
    log(f'report: figures and tables written to {out}')
