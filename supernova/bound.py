"""Scan over masses and couplings, and the couplings that SN 1987A excludes.

A coupling is excluded if the DM carries away more energy than the neutrinos, L > L_nu, one second after the bounce.
The condition has to hold in every core of the list.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.optimize import brentq

from .transport import Model

CORES = ('hot', 'cold')


def scan_mass(m, M, couplings, cores=CORES, accuracy=5e-3, **options):
    """Luminosities and excluded couplings for one DM mass m and mediator mass M in MeV.

    couplings  values of |Y|, a grid with at least four points per decade
    cores      names of cores, or Core objects
    accuracy   accuracy of the edges in ln|Y|
    options    passed on to Model (dm, flavor, sin_theta and the numerical ones)

    Returns a table with the columns |Y| and L/L_nu in each core, and a list with the excluded intervals of |Y|.
    An interval that reaches the smallest or the largest coupling of the grid continues beyond it.
    """
    models = [Model(m=m, M=M, core=core, **options) for core in cores]
    table = {}

    def log_ratio(x):
        if x not in table:
            table[x] = [model.luminosity(np.exp(x))/model.core.L_nu for model in models]
        return np.log(max(min(table[x]), 1e-300))

    grid = sorted(np.log(couplings))
    for _ in range(3):                  # a narrow interval can hide between two couplings, next to a maximum or minimum close to 0
        f = [log_ratio(x) for x in grid]
        turns = [i for i in range(1, len(grid) - 1) if abs(f[i]) < 1 and (f[i] - f[i-1])*(f[i+1] - f[i]) < 0]
        grid = sorted({*grid, *(0.5*(grid[i] + grid[i+side]) for i in turns for side in (-1, 1))})
    values = [log_ratio(x) for x in grid]
    intervals, start = [], grid[0] if values[0] > 0 else None
    for x1, x2, f1, f2 in zip(grid, grid[1:], values, values[1:]):
        if f1 <= 0 < f2:
            start = brentq(log_ratio, x1, x2, xtol=accuracy)
        if f2 <= 0 < f1:
            intervals.append((start, brentq(log_ratio, x1, x2, xtol=accuracy)))
            start = None
    if start is not None:
        intervals.append((start, grid[-1]))
    return np.array([[np.exp(x), *table[x]] for x in sorted(table)]), [tuple(np.exp(i).tolist()) for i in intervals]


def scan(masses, mediators, couplings, workers=None, report=None, **options):
    """scan_mass for a list of DM masses and the list of mediator masses that belong to them, in parallel.

    report(m, M, table, intervals) is called after each mass. Returns a list of (m, M, table, intervals).
    On macOS and Windows a script must call this function inside  if __name__ == '__main__':
    """
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(scan_mass, m, M, couplings, **options): (m, M) for m, M in zip(masses, mediators)}
        for job in as_completed(jobs):
            m, M = jobs[job]
            results[m, M] = job.result()
            if report:
                report(m, M, *results[m, M])
    return [(m, M, *results[m, M]) for m, M in sorted(results)]
