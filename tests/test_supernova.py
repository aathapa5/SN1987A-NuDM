"""Checks of the code, about one minute. Run them with  python tests/test_supernova.py  or with pytest."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from supernova import HEAVY, Model, rates                       # noqa: E402
from supernova.core import ERG_PER_S, KM                        # noqa: E402


def test_pair_cross_sections():
    """The closed forms agree with the integral of the squared amplitude over t."""
    m, M, G_Z = 30., 200., 3e-6
    for s in (4*m*m*1.1, 2e4, 4e5):
        b = np.sqrt(1 - 4*m*m/s)
        low, high = m*m - s/2*(1 + b), m*m - s/2*(1 - b)
        sigma = lambda square: quad(square, low, high, epsabs=0, epsrel=1e-10)[0]/(16*np.pi*s*s)
        fermions = sigma(lambda t: ((t - m*m)/(t - M*M))**2)
        assert np.isclose(rates.pairs_of_fermions(s, m, M)[0], fermions, rtol=1e-6)
        # t*u - m^4 with u = 2 m^2 - s - t. The Z adds G_Z to 1/(M^2 - t)
        for power, amplitude in enumerate((lambda t: 1/(M*M - t)**2, lambda t: 2*G_Z/(M*M - t), lambda t: G_Z**2)):
            scalars = sigma(lambda t: (t*(2*m*m - s - t) - m**4)*amplitude(t))
            assert np.isclose(rates.pairs_of_scalars(s, m, M, G_Z)[power], scalars, rtol=1e-6)


def test_free_streaming():
    """For a small coupling and light DM the luminosity is the volume integral of the pair production."""
    m, G = 0.5, 1e-15                                           # MeV, MeV^-2
    model = Model('fermion', m, HEAVY, 'tau', 'hot')
    # energy loss of a thermal neutrino gas for sigma = G^2 s/(48 pi)
    third, fourth = 7*np.pi**4/120, 23.330874490725823          # integrals of x^3/(e^x + 1) and x^4/(e^x + 1)
    loss = G**2/(48*np.pi)*8/3*2*third*fourth*model.T**9/(2*np.pi**2)**2
    expected = (loss*KM*model.volume*model.a**2).sum()*ERG_PER_S
    assert np.isclose(model.luminosity(np.sqrt(G)*HEAVY), expected, rtol=0.02)


def test_detailed_balance():
    """In equilibrium as many particles are captured into the mediator as come back from its decay."""
    model = Model('scalar', 20., 320., 'e', 'hot')
    for d in model.particles:
        dm, mediator = model.kinds
        there = d['flux'][:, dm][:, :, None]*d['capture']
        back = (d['flux'][:, mediator][:, :, None]*d['decay']).transpose(0, 2, 1)
        assert abs(there - back).sum() < 0.05*there.sum()


def test_luminosities_of_the_paper():
    """Luminosities from the runs behind the figures of the paper, which used a different implementation."""
    with open(HERE/'reference.csv', newline='') as file:
        rows = list(csv.DictReader(file))
    for r in rows:
        model = Model(r['dm'], float(r['m_MeV']), float(r['M_MeV']), r['flavor'], r['core'])
        result = model.luminosity(float(r['abs_Y']), full=True)
        ratio = result['L']/model.core.L_nu/float(r['L_over_Lnu'])
        print(f"  {r['dm']} DM, {r['flavor']}, m = {r['m_MeV']} MeV, M = {r['M_MeV']} MeV, {r['core']} core, |Y| = {r['abs_Y']}: "
              f"L/L_nu = {r['L_over_Lnu']}, this code {ratio:.3f} times that")
        assert result['converged'] and abs(ratio - 1) < 0.12


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            print(name)
            test()
    print('all tests passed')
