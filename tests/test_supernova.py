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


def test_leptons_like_neutrinos():
    """With the couplings of a neutrino and without a mass, the rates of charged leptons are those of neutrinos."""
    m, T, mu, G_Z = 30., 40., 25., 1e-12
    E = m + T*np.array([0.5, 2., 6.])
    V, A = rates.LEPTON_V, rates.LEPTON_A
    rates.LEPTON_V, rates.LEPTON_A = 0.5, 0.5
    try:
        for sign in (1, -1):
            opacity, transport = [table[2, 0] for table in rates.collisions('s', E, m, np.inf, T, sign*mu, G_Z)]
            x, w = rates.gauss(40)
            for e, k, turned in zip(E, opacity, transport):
                parts = [np.array(rates.collision_kernel(e, a + (b - a)*x*x, m, T, sign*mu, 1e-3, 0.5, 0.5, G_Z))@(2*(b - a)*x*w)
                         for a, b in ((m, e), (e, e + 30*T))]
                total, cosine = np.sum(parts, 0)
                assert np.isclose(total, k, rtol=0.02) and np.isclose(total - cosine, turned, rtol=0.02)
        pairs = rates.lepton_pairs(E, m, T, mu, 1e-3, G_Z)
        neutrinos = rates.annihilation(E, m, 1, T, mu, lambda s: rates.pairs_of_scalars(s, m, HEAVY, G_Z)[2:])[0]
        assert np.allclose(pairs, neutrinos, rtol=0.02)
    finally:
        rates.LEPTON_V, rates.LEPTON_A = V, A


def test_charged_leptons_and_nucleons():
    """Rates of S1 with electrons, muons and nucleons against a Monte Carlo integration over the phase space with explicit Dirac matrices."""
    random, n, G_Z = np.random.default_rng(1), 200000, 1e-12
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    gamma = [np.kron(np.diag([1, -1]), np.eye(2))] + [np.kron(np.array([[0, 1], [-1, 0]]), x) for x in pauli]
    gamma5 = 1j*gamma[0]@gamma[1]@gamma[2]@gamma[3]
    metric = np.array([1, -1, -1, -1])
    slash = lambda k: np.einsum('ni,i,iab->nab', k, metric, np.array(gamma))
    dot = lambda a, b: (a*b*metric).sum(1)

    def square(K, out, other, m_l, sign, V=rates.LEPTON_V, A=rates.LEPTON_A):
        """Sum over the spins of |ubar(out) Kslash (V - A gamma5)/2 w|^2 with w = u(other) for sign = 1 and w = v(other) for sign = -1."""
        vertex = slash(K)@(V*np.eye(4) - A*gamma5)/2
        conjugate = gamma[0]@np.conj(np.swapaxes(vertex, 1, 2))@gamma[0]
        return np.einsum('nab,nbc,ncd,nda->n', slash(out) + m_l*np.eye(4), vertex, slash(other) + sign*m_l*np.eye(4), conjugate).real

    def directions():
        c, phi = random.uniform(-1, 1, n), random.uniform(0, 2*np.pi, n)
        return np.stack([np.sqrt(1 - c*c)*np.cos(phi), np.sqrt(1 - c*c)*np.sin(phi), c], 1)

    def decay(P, m1, m2):
        """Two particles with the total momentum P, isotropic in their rest frame, and the volume of the phase space."""
        M = np.sqrt(np.maximum(dot(P, P), (m1 + m2)**2))
        k = np.sqrt(np.maximum((M**2 - (m1 + m2)**2)*(M**2 - (m1 - m2)**2), 0))/(2*M)
        e, k3 = np.sqrt(k*k + m1*m1), k[:, None]*directions()
        along = (P[:, 1:]*k3).sum(1)/M
        first = np.c_[(P[:, 0]*e)/M + along, k3 + P[:, 1:]/M[:, None]*(along/(P[:, 0]/M + 1) + e)[:, None]]
        return first, P - first, k/M/(4*np.pi)

    M_N, (neutron, proton) = rates.M_NUCLEON, [x[1:] for x in rates.NUCLEONS]
    lepton = rates.LEPTON_V, rates.LEPTON_A
    for m, m_l, T, mu, E, (V, A) in ((20., 0.511, 50., 150., 120., lepton), (100., 0.511, 38., 165., 180., lepton),
                                     (150., 105.658, 38., 100., 220., lepton), (100., M_N, 38., M_N + 40, 180., neutron),
                                     (20., M_N, 15., M_N - 30, 60., neutron), (150., M_N, 38., M_N - 20, 220., proton)):
        p = np.sqrt(E*E - m*m)
        incoming = np.tile([E, 0, 0, p], (n, 1))
        if m_l < M_N:
            # the density of the partners is p2^2 dp2 f/(2 pi^2), sampled with the distribution x exp(-x/T)/T^2 of their kinetic energy x
            x = random.gamma(2, T, n)
            e2, p2 = m + x, np.sqrt(x*(x + 2*m))
            partner = np.c_[e2, p2[:, None]*directions()]
            pair, antiparticle, volume = decay(incoming + partner, m_l, m_l)
            weight = 2*p2/(8*np.pi**2)*np.exp(-e2/T)*T*T/(x*np.exp(-x/T))*volume*square(incoming - partner, pair, antiparticle, m_l, -1)
            weight *= rates.fermi((mu - pair[:, 0])/T)*rates.fermi((-mu - antiparticle[:, 0])/T)*G_Z**2*KM/(2*p)
            assert abs(weight.mean() - rates.lepton_pairs(np.array([E]), m, T, mu, m_l, G_Z)[0]) < 4*weight.std()/np.sqrt(n) < 0.05*weight.mean()
        # collisions with particles of a flat distribution in the kinetic energy
        most = max(mu - m_l, 0) + 12*T
        x = random.uniform(0, most, n)
        e2, p2 = m_l + x, np.sqrt(x*(x + 2*m_l))
        target = np.c_[e2, p2[:, None]*directions()]
        out, recoil, volume = decay(incoming + target, m, m_l)
        weight = 2*p2/(8*np.pi**2)*rates.fermi((e2 - mu)/T)*most*volume*square(incoming + out, recoil, target, m_l, 1, V, A)
        weight *= rates.fermi((mu - recoil[:, 0])/T)*G_Z**2*KM/(2*p)
        cosine = out[:, 3]/np.sqrt((out[:, 1:]**2).sum(1))
        y, w = rates.gauss(40)
        for a, b in ((m, E), (E, E + 25*T)):                    # collisions with loss and with gain of energy
            inside = (out[:, 0] > a) & (out[:, 0] < b)
            kernel = np.array(rates.collision_kernel(E, a + (b - a)*y*y, m, T, mu, m_l, V, A, G_Z))@(2*(b - a)*y*w)
            for value, sample in zip(kernel, (weight*inside, weight*inside*cosine)):
                assert abs(value - sample.mean()) < 4*sample.std()/np.sqrt(n) < 0.05*(weight*inside).mean()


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
    """Luminosities from the runs behind the figures of the paper, which used a different implementation, no charged leptons and heavy nucleons."""
    with open(HERE/'reference.csv', newline='') as file:
        rows = list(csv.DictReader(file))
    for r in rows:
        model = Model(r['dm'], float(r['m_MeV']), float(r['M_MeV']), r['flavor'], r['core'], leptons=False, heavy_nucleons=True)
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
