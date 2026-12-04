#!/usr/bin/env python3
"""Plot the three-kernel example and its local transverse-minimum branch.

The profile is computed at high precision before conversion to plotting
coordinates. It is not a global minimization over the transverse coordinate.
Dependencies: mpmath, numpy, matplotlib.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import mpmath as mp
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def jet(x, y, centers, coefficients):
    z = mp.matrix([x, y])
    logits = [mp.log(ci) + mp.fdot(ai, z)
              for ai, ci in zip(centers, coefficients)]
    shift = max(logits)
    p = [mp.exp(logit - shift) for logit in logits]
    p = [pi / sum(p) for pi in p]
    E = [mp.fdot(z - ai, z - ai) / 2 for ai in centers]
    V = mp.fdot(p, E)
    m = sum((p[i] * centers[i] for i in range(3)), mp.matrix([0, 0]))
    g = z - m
    H = mp.eye(2)
    for i, ai in enumerate(centers):
        u = ai - m
        g += p[i] * (E[i] - V) * u
        H += p[i] * (E[i] - V - 2) * (u * u.T)
    return V, g, H


def compute_profile(evaluate, roots, points):
    reference = evaluate(*roots[1])[0]
    xs = [mp.mpf('-.50') + mp.mpf('1.02') * i / (points - 1)
          for i in range(points)]
    rows = []
    previous = mp.mpf('.0013')
    for x in xs:
        y = mp.findroot(
            lambda t: evaluate(x, t)[1][1], previous,
            df=lambda t: evaluate(x, t)[2][1, 1],
            tol=mp.mpf('1e-65'), maxsteps=30,
        )
        V, g, H = evaluate(x, y)
        if H[1, 1] <= 0 or abs(g[1]) >= mp.mpf('1e-55'):
            raise ArithmeticError(f'Transverse branch failed at x={x}')
        rows.append([x, y, V, V - reference, H[1, 1]])
        previous = y

    saddles = []
    for seed in [('-.2005', '.000375'), ('.1995', '-.000135')]:
        s = mp.findroot(
            lambda x, y: tuple(evaluate(x, y)[1]),
            tuple(map(mp.mpf, seed)), tol=mp.mpf('1e-65'), maxsteps=30,
        )
        ev = mp.eigsy(evaluate(*s)[2], eigvals_only=True)
        if not ev[0] < 0 < ev[1]:
            raise ArithmeticError('Expected an indefinite saddle Hessian')
        saddles.append(s)
    return reference, rows, saddles


def write_profile(outdir, witness, reference, rows, roots, saddles):
    with (outdir / 'central_profile.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'transverse_stationary_y', 'potential_V',
                         'V_minus_central_minimum', 'V_yy'])
        writer.writerows([mp.nstr(v, 65) for v in row] for row in rows)
    metadata = {
        'witness_file': witness.name,
        'precision_digits': mp.mp.dps,
        'branch': 'local transverse minimum near y=0; not global minimization over y',
        'central_reference_potential': mp.nstr(reference, 65),
        'central_minima': [[mp.nstr(v, 65) for v in r] for r in roots[:3]],
        'local_saddles': [[mp.nstr(v, 65) for v in r] for r in saddles],
        'x_range': ['-0.50', '0.52'],
        'potential_difference_multiplier': '1e8',
    }
    (outdir / 'figure_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n'
    )


def make_figure(outdir, centers, roots, saddles, rows, reference, evaluate):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 11,
        'mathtext.fontset': 'stix',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': .8,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(10.2, 4.65))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[.85, 1.35], left=.065, right=.985,
        bottom=.18, top=.84, wspace=.31,
    )
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])
    green, orange, ink, gray = '#147d64', '#be681a', '#26313e', '#777f89'
    cent = np.array([[float(v) for v in ai] for ai in centers])
    rr = np.array([[float(v) for v in r] for r in roots])
    triangle = cent[[0, 1, 2, 0]]
    ax.plot(triangle[:, 0], triangle[:, 1], color='#9aa2ab', lw=.9, zorder=1)
    ax.scatter(cent[:, 0], cent[:, 1], marker='x', s=62, color=gray,
               linewidths=1.6, zorder=5)
    ax.scatter(rr[:, 0], rr[:, 1], s=38, facecolor=green, edgecolor='white',
               linewidth=.65, zorder=4)
    ax.scatter(rr[3:, 0], rr[3:, 1], s=95, facecolor='none', edgecolor=green,
               linewidth=1, zorder=6)
    ax.add_patch(Rectangle((-.62, -.52), 1.25, 1.04, facecolor='none',
                           edgecolor=green, linewidth=.9, zorder=2))
    arrow = {'arrowstyle': '-', 'color': gray, 'lw': .8}
    ax.annotate(
        '3 central minima\nresolved in (b)', xy=(-.05, 0), xytext=(-6.4, 6.7),
        ha='left', va='center', fontsize=9, color=ink,
        arrowprops={**arrow, 'connectionstyle': 'angle,angleA=0,angleB=90,rad=0'},
    )
    ax.annotate('$a_1$', xy=cent[0], xytext=(5, -5.1), ha='left', va='center',
                fontsize=11, color=ink)
    ax.annotate('$a_2$; far minimum', xy=cent[1], xytext=(-6.4, -12.5),
                ha='left', va='center', fontsize=9, color=ink, arrowprops=arrow)
    ax.annotate('$a_3$; far minimum', xy=cent[2], xytext=(-6.4, 11.8),
                ha='left', va='center', fontsize=9, color=ink, arrowprops=arrow)
    ax.set_xlim(-7.3, 7.7)
    ax.set_ylim(-18.2, 17.1)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([-5, 0, 5])
    ax.set_yticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_xlabel('$x$')
    ax.set_ylabel('$y$')
    ax.set_title('(a) Full configuration', loc='left', pad=10)

    xx = np.array([float(r[0]) for r in rows])
    yy = np.array([float(r[3] * mp.mpf('1e8')) for r in rows])
    bx.axhline(0, color='#c2c6cb', lw=.7, zorder=0)
    bx.plot(xx, yy, color=ink, lw=1.65, zorder=2)
    for r in roots[:3]:
        value = float((evaluate(*r)[0] - reference) * mp.mpf('1e8'))
        bx.plot(float(r[0]), value, 'o', ms=6.2, mfc=green, mec='white',
                mew=.7, zorder=4)
    for r in saddles:
        value = float((evaluate(*r)[0] - reference) * mp.mpf('1e8'))
        bx.plot(float(r[0]), value, 'D', ms=5.5, mfc=orange, mec='white',
                mew=.7, zorder=4)
    bx.set_xlim(-.50, .52)
    bx.set_ylim(-4.6, 4.6)
    bx.set_xticks([-.4, -.2, 0, .2, .4])
    bx.set_yticks([-4, -2, 0, 2, 4])
    bx.set_xlabel('$x$')
    bx.set_ylabel(r'$10^8\,[\widetilde V(x)-\widetilde V(x_{\mathrm{mid}})]$')
    bx.set_title('(b) Central transverse-minimum branch', loc='left', pad=10)
    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=green,
               markeredgecolor='white', markersize=7, label='Strict minimum'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor=orange,
               markeredgecolor='white', markersize=6, label='Saddle'),
    ]
    bx.legend(handles=handles, loc='upper center', ncol=2, frameon=False,
              bbox_to_anchor=(.50, 1.00), fontsize=9, handletextpad=.4,
              columnspacing=1.2)
    fig.suptitle('Three Gaussian kernels, at least five strict quantum-potential minima',
                 x=.53, y=.965, fontsize=13, fontweight='medium')
    fig.text(.53, .055,
             'Unit bandwidth. Panel (a) preserves geometric aspect ratio; '
             'panel (b) resolves the shallow central structure.',
             ha='center', va='center', fontsize=8.5, color='#59616b')
    fig.savefig(outdir / 'five_minima_counterexample.png', dpi=340)
    fig.savefig(outdir / 'five_minima_counterexample.pdf')
    plt.close(fig)
    print('Profile plotted range:', float(yy.min()), float(yy.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('witness', type=Path, help='Exact example JSON.')
    parser.add_argument('--outdir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--points', type=int, default=601)
    args = parser.parse_args()
    if args.points < 2:
        parser.error('--points must be at least 2')
    args.outdir.mkdir(parents=True, exist_ok=True)
    mp.mp.dps = 80
    data = json.loads(args.witness.read_text())
    centers = [mp.matrix(list(map(mp.mpf, row))) for row in data['centers']]
    coefficients = list(map(mp.mpf, data['coefficients']))
    roots = [mp.matrix(list(map(mp.mpf, row))) for row in data['roots']]

    def evaluate(x, y):
        return jet(x, y, centers, coefficients)

    reference, rows, saddles = compute_profile(evaluate, roots, args.points)
    write_profile(args.outdir, args.witness, reference, rows, roots, saddles)
    make_figure(args.outdir, centers, roots, saddles, rows, reference, evaluate)
    print('Saved figure and profile data to', args.outdir)


if __name__ == '__main__':
    main()
