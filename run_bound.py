"""Region excluded by SN 1987A for dark matter that couples to neutrinos.

  python run_bound.py                                            heavy mediator and tau neutrinos (Fig. 7 of the paper)
  python run_bound.py --dm scalar --flavor tau --ratio 16        mediator 16 times heavier than the DM (Fig. 8)
  python run_bound.py --dm fermion --flavor tau --ratio 40       mediator 40 times heavier than the DM (Fig. 9)
  python run_bound.py --dm fermion --flavor mu --mediator 10000  mediator with a mass of 10 GeV
  python run_bound.py --dm fermion --ratio 40 --point 10 1e-3    one DM mass (10 MeV) and one coupling (|Y| = 1e-3)

The program writes three results into the folder results: a table with all luminosities, a table with the edges of
the excluded region, and a figure. The command  python run_bound.py --help  lists all options.
"""
import argparse
import csv
import logging
import os
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')    # the masses run in parallel, one thread each

import numpy as np

from supernova import HEAVY, Core, Model, scan

STYLES = ('--', ':', '-.', (0, (5, 1, 1, 1, 1, 1)))        # lines of the single cores
SYMBOL = {'scalar': ('S_1', 'F'), 'fermion': ('F', 'S_1')}


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dm', choices=('scalar', 'fermion', 'both'), default='both', help='DM particle, scalar for S1 and fermion for F (default both)')
    p.add_argument('--flavor', choices=('e', 'mu', 'tau'), default='tau', help='neutrino that couples to the DM (default tau)')
    p.add_argument('--mediator', type=float, metavar='M', help='mass of the mediator in MeV (default: very heavy, so that only |Y|^2/M^2 matters)')
    p.add_argument('--ratio', type=float, metavar='R', help='mediator mass in units of the DM mass, instead of --mediator')
    p.add_argument('--sin-theta', type=float, default=0.2, help='sine of the mixing angle of S1 with the doublet. The value 0 removes the exchange of the Z (default 0.2)')
    p.add_argument('--no-leptons', action='store_true', help='leave out the reactions of S1 with electrons and muons')
    p.add_argument('--heavy-nucleons', action='store_true',
                   help='treat the nucleons as particles at rest, without recoil and Pauli blocking, in their collisions with S1')
    p.add_argument('--masses', nargs=3, metavar=('MIN', 'MAX', 'NUMBER'), default=('1', '600', '34'), help='smallest and largest DM mass in MeV and the number of masses (default 1 600 34)')
    p.add_argument('--couplings', nargs=3, metavar=('MIN', 'MAX', 'NUMBER'),
                   help='smallest and largest coupling and the number of couplings. The coupling is |Y|^2/M^2 in GeV^-2 for a heavy '
                        'mediator (default 1.5e-8 0.3 34) and |Y| otherwise (default 1e-7 1 34)')
    p.add_argument('--core', nargs=2, action='append', metavar=('NAME', 'L_NU'),
                   help='use your own core from the file profiles/NAME.csv with the neutrino luminosity L_NU in erg/s, instead of hot and cold')
    p.add_argument('--point', nargs=2, type=float, metavar=('MASS', 'Y'), help='calculate only one DM mass in MeV and one coupling |Y|')
    p.add_argument('--workers', type=int, help='number of parallel processes (default: one for each processor)')
    p.add_argument('--name', help='name of the output files in the folder results. Files with the same name are replaced')
    p.add_argument('--redraw', action='store_true', help='only draw the figure again, from the table of an earlier run')
    args = p.parse_args()
    if args.mediator and args.ratio:
        p.error('choose --mediator or --ratio')
    args.heavy = not (args.mediator or args.ratio)
    args.cores = [Core(name, float(L)) for name, L in args.core] if args.core else [Core('hot'), Core('cold')]
    args.kinds = ('scalar', 'fermion') if args.dm == 'both' else (args.dm,)
    args.couplings = args.couplings or (('1.5e-8', '0.3', '34') if args.heavy else ('1e-7', '1', '34'))
    if not args.name:                   # the name contains everything that differs from the default, except for the grids
        parts = [args.dm, args.flavor, 'heavy' if args.heavy else 'M%g' % args.mediator if args.mediator else 'ratio%g' % args.ratio]
        parts += ['sin%g' % args.sin_theta]*(args.sin_theta != p.get_default('sin_theta')) + ['no-leptons']*args.no_leptons
        parts += ['heavy-nucleons']*args.heavy_nucleons + [name for name, _ in args.core or ()]
        args.name = '_'.join(parts)
    return args


def mediator_mass(args, m):
    return HEAVY if args.heavy else args.mediator if args.mediator else args.ratio*m


def grid(values):
    return np.geomspace(float(values[0]), float(values[1]), int(values[2]))


def one_point(args):
    m, Y = args.point
    for dm in args.kinds:
        M = mediator_mass(args, m)
        ratio = []
        for core in args.cores:
            L = Model(dm, m, M, args.flavor, core, args.sin_theta, not args.no_leptons, args.heavy_nucleons).luminosity(Y)
            ratio.append(L/core.L_nu)
            print(f'{dm} DM, m = {m:g} MeV, M = {M:g} MeV, |Y| = {Y:g}, {core.name} core: L = {L:.3g} erg/s = {ratio[-1]:.3g} L_nu')
        print('excluded' if min(ratio) > 1 else 'not excluded')


def run(args, folder):
    """Scan all masses and write the two tables."""
    table, edges = [], []
    unit = (lambda Y, M: Y**2/M**2*1e6) if args.heavy else (lambda Y, M: Y)          # what the axis of the figure shows
    couplings = np.sqrt(grid(args.couplings))*HEAVY/1e3 if args.heavy else grid(args.couplings)
    label = '|Y|^2/M^2 [GeV^-2]' if args.heavy else '|Y|'
    print(f"{args.masses[2]} DM masses and {len(couplings)} couplings for {' and '.join(args.kinds)} DM, "
          f"models of the core: {', '.join(core.name for core in args.cores)}", flush=True)
    for dm in args.kinds:
        masses = [m for m in grid(args.masses) if mediator_mass(args, m) > m]

        def report(m, M, rows, intervals):
            text = ' and '.join(f'{unit(a, M):.3g} to {unit(b, M):.3g}' for a, b in intervals)
            print(f'{dm} DM, m = {m:7.4g} MeV, M = {M:7.4g} MeV, excluded {label}: {text or "none"}', flush=True)

        results = scan(masses, [mediator_mass(args, m) for m in masses], couplings, args.workers, report,
                       dm=dm, flavor=args.flavor, sin_theta=args.sin_theta, leptons=not args.no_leptons,
                       heavy_nucleons=args.heavy_nucleons, cores=args.cores)
        for m, M, rows, intervals in results:
            table += [(dm, args.flavor, m, M, Y, unit(Y, M), *ratios) for Y, *ratios in rows]
            edges += [(dm, args.flavor, m, M, unit(a, M), unit(b, M)) for a, b in intervals]
    head = ['dm', 'flavor', 'm_MeV', 'M_MeV']
    column = 'Y2_over_M2_GeV-2' if args.heavy else 'Y'
    for name, header, rows in ((f'{args.name}.csv', [*head, 'abs_Y', column, *(f'L_over_Lnu_{core.name}' for core in args.cores)], table),
                               (f'{args.name}_edges.csv', [*head, f'{column}_min', f'{column}_max'], edges)):
        with open(folder/name, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows([x if isinstance(x, str) else f'{x:.6g}' for x in row] for row in rows)


def draw(args, folder):
    """Figure with the region where L > L_nu in both cores, from the table of the run."""
    import matplotlib
    matplotlib.use('Agg')
    logging.getLogger('fontTools').setLevel(logging.ERROR)
    import matplotlib.pyplot as plt
    from scipy.interpolate import PchipInterpolator as smooth

    with open(folder/f'{args.name}.csv', newline='') as file:
        header, *rows = csv.reader(file)
    cores = [name.replace('L_over_Lnu_', '') for name in header[6:]]
    kinds = [dm for dm in ('scalar', 'fermion') if any(r[0] == dm for r in rows)]
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9, 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, len(kinds), figsize=(0.7 + 2.95*len(kinds), 3.2 if len(kinds) == 2 else 3.5), sharey=True, squeeze=False, layout='constrained')
    for ax, dm in zip(axes[0], kinds):
        data = np.array([[float(x) for x in r[2:]] for r in rows if r[0] == dm])     # m, M, |Y|, coupling, L/L_nu in the cores
        masses, y = np.unique(data[:, 0]), np.geomspace(data[data[:, 0] == data[0, 0], 3].min(), data[data[:, 0] == data[0, 0], 3].max(), 700)
        fine = np.geomspace(masses[0], masses[-1], 700)

        def surface(column):
            """ln(L/L_nu) on a fine grid, interpolated along the coupling and then along the mass."""
            f = [smooth(np.log(d[:, 3]), np.log(np.maximum(column(d), 1e-30)))(np.log(y)) for d in (data[data[:, 0] == m] for m in masses)]
            return smooth(np.log(masses), np.array(f))(np.log(fine)).T

        color = '#1B7F6B'
        both = surface(lambda d: d[:, 4:].min(1))
        ax.contourf(fine, y, both, levels=[0, 1e9], colors=[color], alpha=0.3)
        ax.contour(fine, y, both, levels=[0], colors=[color], linewidths=1.5, zorder=3)
        for i, style in zip(range(len(cores)) if len(cores) > 1 else (), STYLES):
            ax.contour(fine, y, surface(lambda d: d[:, 4 + i]), levels=[0], colors=['0.45'], linewidths=0.9, linestyles=[style], zorder=2)
        ax.set(xscale='log', yscale='log', xlim=(masses[0], masses[-1]), ylim=(y[0], y[-1]))
        ax.xaxis.set_major_formatter('{x:g}')
        own, other = SYMBOL[dm]
        ax.set_xlabel(rf'Dark matter $m_{{{own}}}$ [MeV]')
        mediator = rf'$M=m_{{{other}}}$' if args.heavy else rf'$m_{{{other}}}={args.mediator/1e3:g}$ GeV' if args.mediator else rf'$m_{{{other}}}={args.ratio:g}\,m_{{{own}}}$'
        ax.set_title(f'{dm.capitalize()} DM, {mediator}', loc='left', fontsize=9)
    flavor = {'e': 'e', 'mu': r'\mu', 'tau': r'\tau'}[args.flavor]
    axes[0, 0].set_ylabel(rf'$|Y_{flavor}|^2/M^2$ [GeV$^{{-2}}$]' if args.heavy else rf'$|Y_{flavor}|$')
    where = {1: f'in the core {cores[0]}', 2: 'in both cores'}.get(len(cores), 'in all cores')
    handles = [plt.Rectangle((0, 0), 1, 1, fc=(*matplotlib.colors.to_rgb(color), 0.3), ec=color, lw=1.5, label=rf'Excluded, $L>L_\nu$ {where}')]
    handles += [plt.Line2D([], [], color='0.45', lw=0.9, ls=style, label=f'{name} core alone') for name, style in zip(cores, STYLES) if len(cores) > 1]
    fig.legend(handles=handles, loc='outside lower center', ncols=3 if len(kinds) == 2 else 1, frameon=False, fontsize=8)
    for ending in ('pdf', 'png'):
        fig.savefig(folder/f'{args.name}.{ending}', dpi=300)


if __name__ == '__main__':
    options = arguments()
    if options.point:
        one_point(options)
    else:
        start, target = time.time(), Path('results')
        target.mkdir(exist_ok=True)
        if not options.redraw:
            run(options, target)
        draw(options, target)
        print(f'{time.time() - start:.0f} s, files in {target}: {options.name}.csv, {options.name}_edges.csv, {options.name}.pdf, {options.name}.png')
