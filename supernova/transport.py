"""Stationary transport of the dark matter through the core and its luminosity.

The core is divided into spherical zones and the energy into groups. A group has a constant energy at infinity,
which is the local energy times the lapse, so that gravity needs no extra term. For every zone j and group g the
number density phi obeys the balance

  outflow through the two surfaces + collisions + absorption = particles after collisions + emission .

The flux between two zones follows from the first angular moment of the transport equation, with an Eddington
factor that connects diffusion in the opaque center with free streaming outside. Absorption means annihilation, and
it is proportional to the density of the antiparticles. This is the only nonlinear part of the equations. It enters
through the occupation X of the antiparticles in each zone, relative to equilibrium. Two steps are repeated until
nothing changes. The equations of all groups are solved for given X, and the sums of these equations over the groups
then give the new X.
"""
import warnings

import numpy as np

from . import rates
from .core import ERG_PER_S, Core

HEAVY = 3e5                             # MeV, default for a mediator far above the energies in the core
LOSS = 3.3e-7                           # 1/km, the rate 1/(10 s): particles bound by gravity cannot pile up for longer
MIN_OPACITY = 1e-4                      # 1/km
FREE_PATH = 10.                         # km, distance over which a particle that never collides keeps its direction in the core
EMPTY = 1e-280                          # number of particles where the mass is so large that there are none
SURFACE_DRIFT = 3/16                    # drift velocity of the neutrinos at the neutrino sphere, flux over enthalpy density


class Groups:
    """Energy groups of one kind of particle, in all zones.

    Besides the free groups there are groups with an energy at infinity below the mass. These particles are bound
    by gravity and exist only where their local energy exceeds the mass.
    """

    def __init__(self, mass, lapse, lapse_edge, kinetic, bound):
        self.mass, self.n = mass, bound + len(kinetic)
        step, deepest = np.log(kinetic[1]/kinetic[0]), lapse.min()
        depth = (1 - deepest)*mass
        self.E_inf = np.r_[mass*deepest + depth*(np.arange(bound) + 0.5)/bound, mass + kinetic]
        dE = np.r_[np.full(bound, depth/bound), kinetic*step]
        edges = mass + kinetic[0]*np.exp((np.arange(len(kinetic) + 1) - 0.5)*step)
        edges = np.r_[mass*deepest + depth*np.arange(bound)/bound, mass, edges[1:-1], np.inf]

        def local(a):
            E = self.E_inf/a[:, None]
            exists = E > mass*(1 + 1e-9)
            p = np.sqrt(np.where(exists, (E - mass)*(E + mass), 1.))
            return E, p, exists, np.where(exists, p*E, 0)*dE/a[:, None]

        self.E, self.p, self.exists, self.space = local(lapse)       # space: p E dE, the volume of phase space
        E_edge, p_edge, self.exists_edge, self.space_edge = local(lapse_edge)
        self.v, self.v_edge = np.where(self.exists, self.p/self.E, 0), np.where(self.exists_edge, p_edge/E_edge, 0)
        self.dE = dE/lapse[:, None]
        limits = np.maximum(edges/lapse[:, None], mass)
        self.low, self.high = limits[:, :-1].copy(), limits[:, 1:].copy()
        first = self.exists.argmax(1)
        self.low[np.arange(len(lapse)), first] = mass
        self.low[~self.exists] = self.high[~self.exists] = mass

    def thermal(self, spins, T, mu=0.):
        """Number density in each group for the temperature T and the chemical potential mu."""
        exponent = np.where(self.exists, (self.E - mu)/T[:, None], 0)
        return spins*self.space/(2*np.pi**2)*np.exp(-exponent)

    def zone(self, j, flux):
        return dict(E=self.E[j], p=self.p[j], low=self.low[j], high=self.high[j], exists=self.exists[j], flux=flux[j])


class Model:
    """Luminosity in DM of a supernova core one second after the bounce, for one choice of the masses.

    dm         'scalar': the DM is S1 and the mediator is F, 'fermion': the DM is F and the mediator is S1
    m, M       masses of the DM and of the mediator in MeV
    flavor     'e', 'mu' or 'tau', the neutrino that couples to the DM
    core       'hot', 'cold' or a Core of your own
    sin_theta  mixing of S1 with the neutral component of the doublet, which fixes the coupling to the Z.
               0 switches the exchange of the Z off
    leptons    False leaves out the reactions of S1 with electrons and muons
    heavy_nucleons   True takes the nucleons as heavy particles without Pauli blocking in their collisions with S1
    groups, bound, width   number of energy groups, of groups bound by gravity, and scale of the zones
    """

    def __init__(self, dm='scalar', m=10., M=HEAVY, flavor='tau', core='hot', sin_theta=0.2, leptons=True, heavy_nucleons=False,
                 groups=40, bound=8, width=1.):
        if dm not in ('scalar', 'fermion'):
            raise ValueError("dm must be 'scalar' or 'fermion'")
        if not M > m > 0:
            raise ValueError('The mediator must be heavier than the DM')
        self.core = core = core if isinstance(core, Core) else Core(core)
        self.dm, self.m, self.M, self.flavor, self.sin_theta = dm, float(m), float(M), flavor, sin_theta
        self.fermion = dm == 'fermion'

        # zones
        self.edges = core.zones(width)
        self.r = 0.5*(self.edges[1:] + self.edges[:-1])
        self.N = len(self.r)
        self.volume = 4*np.pi/3*np.diff(self.edges**3)
        self.T, self.rho = core.temperature(self.r), core.density(self.r)
        self.a, self.a_edge = core.lapse(self.r), core.lapse(self.edges[1:])
        self.mu = {f: core.chemical_potential(f, self.r) for f in ('e', 'mu', 'tau')}
        self.mu_lepton = core.charged_leptons(self.r) if leptons else {}
        self.heavy_nucleons = heavy_nucleons
        self.drift = core.neutrino_drift(self.edges[1:])                             # at the outer edge of each zone

        # particles: the DM (one set of groups for each helicity of F) and, if the neutrinos in the core can reach the
        # pole, the on-shell mediator
        kinetic = np.geomspace(0.02*self.T.min(), 42*self.T.max(), groups)
        light = Groups(self.m, self.a, self.a_edge, kinetic, bound)
        self.on_shell = self.M - self.m < 30*self.T.max()
        self.helicities = 2 if self.fermion else 1
        self.states = [light]*self.helicities
        if self.on_shell:
            self.states.append(Groups(self.M, self.a, self.a_edge, kinetic, bound))
        self.n_dm = self.helicities*light.n
        self.n = sum(g.n for g in self.states)
        self.kinds = [slice(0, self.n_dm)] + ([slice(self.n_dm, self.n)] if self.on_shell else [])
        self.kind = np.repeat(np.arange(len(self.kinds)), [k.stop - k.start for k in self.kinds])
        for name in ('E_inf', 'v', 'v_edge', 'space', 'space_edge', 'exists', 'exists_edge'):
            setattr(self, name, np.concatenate([getattr(g, name) for g in self.states], -1))
        self.escapes = np.concatenate([g.E_inf > g.mass for g in self.states])

        # DM and anti-DM differ if the neutrinos have a chemical potential. The mediator forms from S1 and a neutrino or
        # from F and an antineutrino
        sign = -1 if self.fermion else 1
        self.mu_pole = [sign*self.mu[flavor]] + ([-sign*self.mu[flavor]] if np.any(self.mu[flavor] != 0) else [])
        self.last = None
        self._absorption()
        self._collisions()

    # ------------------------------------------------------------------------------------------------------------------
    # Rates for Y = 1. The first index of the opacities is the power of Y: Y^4, Y^2 and 1
    # ------------------------------------------------------------------------------------------------------------------
    def _absorption(self):
        """Annihilation of each particle on antiparticles in equilibrium at zero chemical potential."""
        self.absorption = np.zeros((3, self.N, self.n))
        m_F, m_S = (self.m, self.M) if self.fermion else (self.M, self.m)
        G_Z = rates.contact_strength_z(self.sin_theta)
        for j in range(self.N):
            T, mu = self.T[j], {f: float(self.mu[f][j]) for f in self.mu}
            start = 0
            for i, g in enumerate(self.states):
                at, start = start + np.flatnonzero(g.exists[j]), start + g.n
                E, table = g.E[j, g.exists[j]], self.absorption[:, j]
                if self.fermion == (g is self.states[0]):                            # F
                    total = rates.annihilation(E, m_F, 2, T, mu[self.flavor], lambda s: rates.pairs_of_fermions(s, m_F, m_S))[0]
                    helicity = (1, -1)[i] if self.fermion else 0
                    table[0, at] = total*(1 + helicity*rates.annihilation_helicity(E, m_F, T))
                    continue
                table[:, at] = rates.annihilation(E, m_S, 1, T, mu[self.flavor], lambda s: rates.pairs_of_scalars(s, m_S, m_F, G_Z))
                if G_Z > 0:
                    for f in {'e', 'mu', 'tau'} - {self.flavor}:
                        table[2, at] += rates.annihilation(E, m_S, 1, T, mu[f], lambda s: rates.pairs_of_scalars(s, m_S, m_F, G_Z)[2:])[0]
                    for l in self.mu_lepton:
                        table[2, at] += rates.lepton_pairs(E, m_S, T, float(self.mu_lepton[l][j]), rates.LEPTON_MASS[l], G_Z)
                    p, dE = g.p[j, g.exists[j]], g.dE[j, g.exists[j]]
                    table[2, at] += rates.bremsstrahlung(E, p, dE, m_S, self.rho[j], T, self.sin_theta)

    def _collisions(self):
        """Collisions with matter and neutrinos, capture into the mediator and its decay, for DM and anti-DM."""
        N, n, one, G_Z = self.N, self.n, self.states[0], rates.contact_strength_z(self.sin_theta)
        # Collisions of S1 with nucleons, electrons and muons. matter: transport opacity. exchange, direction: opacity between two
        # groups and the same times the mean cosine of the deflection
        self.matter, self.exchange, self.direction = np.zeros((N, n)), np.zeros((N, n, n)), np.zeros((N, n, n))
        S1 = self.states[-1] if self.fermion and self.on_shell else None if self.fermion else one
        if G_Z > 0 and S1 is not None:
            slot = self.kinds[1] if self.fermion else self.kinds[0]
            flux = S1.v*S1.thermal(1, self.T)
            if self.heavy_nucleons:
                self.matter[:, slot] = np.where(S1.exists, rates.nucleon_transport(S1.E, S1.p, self.rho[:, None], self.sin_theta), 0)
            if self.heavy_nucleons and not self.fermion:
                recoil = np.array([rates.nucleon_recoil(S1.E[j], S1.p[j], S1.low[j], S1.high[j], S1.exists[j], self.m,
                                                        self.rho[j], self.T[j], self.sin_theta) for j in range(N)])
                flow = flux[:, :, None]*recoil                                       # equal in both directions in equilibrium
                flow = 0.5*(flow + flow.transpose(0, 2, 1))
                self.exchange[:, slot, slot] = np.divide(flow, flux[:, :, None], out=np.zeros_like(flow), where=flux[:, :, None] > 0)
            # gases of fermions: chemical potentials in each zone, mass and couplings to the Z
            gases = [(np.stack([mu, -mu], 1), rates.LEPTON_MASS[l], rates.LEPTON_V, rates.LEPTON_A) for l, mu in self.mu_lepton.items()]
            if not self.heavy_nucleons:
                density = self.rho/rates.AMU*rates.HBARC**3
                gases += [(np.array([[rates.nucleon_potential(share*n, T)] for n, T in zip(density, self.T)]), rates.M_NUCLEON, V, A)
                          for share, V, A in rates.NUCLEONS]
            for potentials, mass, V, A in gases:
                for j in range(N):
                    collisions, direction = rates.collisions_with(S1.E[j], S1.low[j], S1.high[j], S1.exists[j], flux[j], S1.mass,
                                                                  self.T[j], potentials[j], mass, V, A, G_Z)
                    self.exchange[j, slot, slot] += collisions
                    self.direction[j, slot, slot] += direction
                    self.matter[j, slot] += collisions.sum(1)
        self.particles = [self._species(mu) for mu in self.mu_pole]

    def _species(self, mu_pole):
        """Density in equilibrium and collision rates of the DM (or of the anti-DM). mu_pole is the chemical potential
        of the neutrinos that form the mediator with it."""
        N, n_dm, one, G_Z = self.N, self.n_dm, self.states[0], rates.contact_strength_z(self.sin_theta)
        thermal = [one.thermal(1, self.T)]*self.helicities
        balance = np.ones((N, self.n))
        if self.on_shell:
            thermal.append(self.states[-1].thermal(1 if self.fermion else 2, self.T, mu_pole[:, None]))
            balance[:, n_dm:] = np.exp(-mu_pole/self.T)[:, None]
        thermal = np.concatenate(thermal, 1)
        scattering = np.zeros((2, 3, N, n_dm))                                       # opacity, and opacity times <1 - cos>
        for j in range(N):
            ok, T = np.flatnonzero(one.exists[j]), self.T[j]
            for channel, mu in (('s', mu_pole[j]), ('u', -mu_pole[j])):
                table = np.array(rates.collisions(channel, one.E[j, ok], self.m, self.M, T, mu, None if self.fermion else G_Z))
                for h in range(self.helicities):
                    scattering[:, :table.shape[1], j, ok + h*one.n] += table[:, :, h]
            if G_Z > 0 and not self.fermion:                                         # Z exchange with the other two flavors
                others = [sign*float(self.mu[f][j]) for f in self.mu if f != self.flavor for sign in (1, -1)]
                for mu, times in zip(*np.unique(others, return_counts=True)):
                    table = np.array(rates.collisions('s', one.E[j, ok], self.m, np.inf, T, mu, G_Z))
                    scattering[:, 2, j, ok] += times*table[:, 2, 0]
        result = dict(thermal=thermal, flux=self.v*thermal, balance=balance, scattering=scattering[0], turning=scattering[1])
        if self.on_shell:
            flux = result['flux']
            zones = [rates.capture_and_decay(one.zone(j, flux[:, :one.n]), self.states[-1].zone(j, flux[:, n_dm:]), self.m, self.M,
                                             self.T[j], float(mu_pole[j]), self.fermion) for j in range(N)]
            result['capture'], result['decay'], result['capture_cos'], result['decay_cos'] = [np.array(z) for z in zip(*zones)]
        return result

    # ------------------------------------------------------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------------------------------------------------------
    def _system(self, Y, d):
        """Coefficients of the balance equations for the coupling Y and the species d."""
        N, n, n_dm = self.N, self.n, self.n_dm
        powers = np.array([Y**4, Y**2, 1.])
        scattering, turning = np.tensordot(powers, d['scattering'], 1), np.tensordot(powers, d['turning'], 1)
        absorption = np.tensordot(powers, self.absorption, 1)*d['balance']
        # collisions[j, g, g']: opacity of group g for collisions that lead to group g'. After a collision with a neutrino away from
        # the pole the DM has a thermal energy. direction: the same times the mean cosine of the deflection
        share = d['flux'][:, :n_dm]*scattering
        share = share/np.maximum(share.sum(1, keepdims=True), 1e-300)
        collisions, direction = np.zeros((N, n, n)), np.zeros((N, n, n))
        collisions[:, :n_dm, :n_dm] = scattering[:, :, None]*share[:, None, :]
        direction[:, :n_dm, :n_dm] = np.maximum(scattering - turning, 0)[:, :, None]*share[:, None, :]
        if self.on_shell:
            collisions[:, :n_dm, n_dm:], collisions[:, n_dm:, :n_dm] = Y**2*d['capture'], Y**2*d['decay']
            direction[:, :n_dm, n_dm:], direction[:, n_dm:, :n_dm] = Y**2*d['capture_cos'], Y**2*d['decay_cos']
        with_neutrinos = collisions.sum(2) + absorption
        collisions += self.exchange
        direction += self.direction
        # Transport opacity. A collision hands the mean direction of the particle on to its new energy group. The equations
        # for the first angular moment are solved for a gradient with the shape of the thermal spectrum
        total = with_neutrinos + self.matter + 1e-300
        matrix = -direction.transpose(0, 2, 1)
        matrix[:, range(n), range(n)] += np.hypot(total, 1/FREE_PATH)
        flux = d['flux'] + 1e-300
        moment = np.linalg.solve(matrix, flux[:, :, None])[:, :, 0]
        handed_on = np.einsum('jgh,jg->jh', direction, moment)/flux
        opacity = total/np.maximum(1 + handed_on, 0.05) + MIN_OPACITY
        forward, backward, out = self._flux(opacity, (with_neutrinos + 1e-300)/total)
        rate = (self.volume*self.a)[:, None]*self.v                                  # opacity x rate x density = events per zone and time
        return dict(forward=forward, backward=backward, out=out, rate=rate, gain=rate[:, :, None]*collisions,
                    absorption=rate*absorption, thermal=d['thermal'], opacity=opacity)

    def _flux(self, opacity, share):
        """Flux between neighboring zones and through the surface, in terms of the densities phi of the groups:
        forward[j]*phi[j] - backward[j]*phi[j+1] between the zones j and j + 1, and out*phi[-1] at the neutrino sphere.

        share: part of the collisions that happen with neutrinos. DM that is coupled to them drifts outwards with them.
        """
        dr, r, inner, R = np.diff(self.edges)[:, None], self.r[:, None], self.edges[:-1], self.edges[-1]
        area = 4*np.pi*self.edges[1:, None]**2*self.a_edge[:, None]
        density = np.where(self.exists, 1/np.maximum(self.space, 1e-300), 0)        # from the number in a group to its occupation
        # Eddington factor f: isotropic below the radius of the last collision, free streaming from it outside
        depth = np.cumsum((opacity*dr)[::-1], 0)[::-1]                               # from the inner edge of a zone to the surface
        last = np.array([np.interp(0.67, x[::-1], inner[::-1]) if x[0] > 0.67 else 0. for x in depth.T])
        ball = np.where(last > 0, last, np.minimum(9., r))                           # transparent core: a source of 9 km
        cosine = np.sqrt(np.clip(1 - (ball/r)**2, 0, 1))
        f = (1 + cosine + cosine**2)/3
        slope = (3*f - 1)/f
        log_q = np.zeros_like(f)                                                     # ln(q r^2) with the sphericity factor q
        log_q[1:] = np.cumsum(0.5*(slope[1:] + slope[:-1])*np.diff(np.log(self.r))[:, None], 0)
        log_q -= log_q[-1]
        weight = f*np.exp(log_q)*density
        link = self.exists[:-1] & self.exists[1:] & self.exists_edge[:-1]
        conductance = link*area[:-1]*self.v_edge[:-1]*self.space_edge[:-1]*np.exp(-0.5*(log_q[1:] + log_q[:-1]))
        conductance /= 0.5*(opacity[:-1]*dr[:-1] + opacity[1:]*dr[1:])
        forward, backward = conductance*weight[:-1], conductance*weight[1:]

        # drift with the neutrinos, for particles that collide within one scale height of the temperature
        T = 0.5*(self.T[1:] + self.T[:-1])
        height = np.clip(T*np.diff(self.r)/np.maximum(abs(np.diff(self.T)), 1e-12), dr[:-1, 0], self.edges[1:-1])[:, None]
        coupled = 0.5*(opacity[1:] + opacity[:-1])*height
        E_edge = self.E_inf/self.a_edge[:, None]
        drift = area*E_edge*self.v_edge**2/3*self.space_edge*density
        forward += link*(drift[:-1]/T[:, None])*self.drift[:-1, None]*coupled/(1 + coupled)*share[:-1]

        # surface: emission into the outer half space, or flow with the neutrinos if the particles are still coupled to them
        cosine = np.sqrt(np.clip(1 - (np.where(last > 0, last, 9.)/R)**2, 0, 1))
        thick = opacity[-1]*dr[-1]
        out = area[-1]*self.v_edge[-1]*self.space_edge[-1]*density[-1]*(1 + cosine)/2*(1 + thick/2)/(1 + thick)
        coupled = opacity[-1]*height[-1]
        coupled = coupled/(1 + coupled)*share[-1]
        out = (1 - coupled)*out + coupled*SURFACE_DRIFT*drift[-1]/self.T[-1]
        return forward, backward, np.where(self.escapes, out, 0)

    @np.errstate(divide='ignore', over='ignore', invalid='ignore')      # false warnings of numpy before 2.4 on Macs with M4 or later
    def _densities(self, d, X):
        """Densities of all groups for given occupations X[zone, kind] of the antiparticles.

        These linear equations are solved exactly, by elimination of one zone after the other from the center outwards.
        """
        N, n, forward, backward = self.N, self.n, d['forward'], d['backward']
        diagonal = d['gain'].sum(2) + d['absorption']*X[:, self.kind] + LOSS*(self.volume*self.a)[:, None]
        diagonal[:-1] += forward
        diagonal[1:] += backward
        diagonal[-1] += d['out']
        inverse, source = [], []
        for j in range(N):
            matrix, b = -d['gain'][j].T, d['absorption'][j]*d['thermal'][j]
            matrix[range(n), range(n)] += diagonal[j]
            if j > 0:
                matrix -= forward[j-1][:, None]*inverse[-1]*backward[j-1]
                b += forward[j-1]*(inverse[-1]@source[-1])
            scale = 1/abs(matrix).max(0)
            inverse.append(scale[:, None]*np.linalg.inv(matrix*scale))
            source.append(b)
        phi = np.zeros((N, n))
        phi[-1] = inverse[-1]@source[-1]
        for j in range(N - 2, -1, -1):
            phi[j] = inverse[j]@(source[j] + backward[j]*phi[j+1])
        return np.where(self.exists, np.maximum(phi, 0), 0)

    def _occupations(self, systems, densities):
        """Occupations X[species, zone, kind] for which production, annihilation and transport balance in every zone.

        The spectra keep the shape that they have in densities. Then one unknown is left for each species, kind of particle and
        zone, the factor c that multiplies the densities. Returns X, c and the numbers of annihilations in each zone and kind.
        """
        S, K, N, i = len(systems), len(self.kinds), self.N, np.arange(self.N)
        total = lambda x: np.stack([x[:, kind].sum(1) for kind in self.kinds])       # [kind, zone]
        produced = total(systems[0]['absorption']*systems[0]['thermal']) + EMPTY     # the same for DM and anti-DM
        X = np.array([total(d['absorption']*phi) + EMPTY for d, phi in zip(systems, densities)])/produced
        transport, exchange = np.zeros((S, K, N, N)), np.zeros((S, 2, N))
        for q, (d, phi) in enumerate(zip(systems, densities)):
            transport[q][:, i, i] = LOSS*self.volume*self.a*total(phi) + EMPTY
            transport[q][:, -1, -1] += total(d['out'][None]*phi[-1:])[:, 0]
            outwards, inwards = total(d['forward']*phi[:-1]), total(d['backward']*phi[1:])
            transport[q][:, i[:-1], i[:-1]] += outwards
            transport[q][:, i[1:], i[:-1]] -= outwards
            transport[q][:, i[1:], i[1:]] += inwards
            transport[q][:, i[:-1], i[1:]] -= inwards
            if K == 2:                                                               # captures and decays
                light, heavy = self.kinds
                exchange[q] = [(d['gain'][:, a, b].sum(2)*phi[:, a]).sum(1) for a, b in ((light, heavy), (heavy, light))]
        c = np.ones((S, K, N))
        for _ in range(100):                                                         # Newton's method for ln c
            annihilated = produced*X[0]*X[-1]*c[0]*c[-1]
            matrix, missing = np.zeros((S, K, N, S, K, N)), np.zeros((S, K, N))
            for q in range(S):
                flow = transport[q]*c[q][:, None]
                for k in range(K):
                    # Sum over the kinds of particles, where captures and decays cancel. For the second species the
                    # difference to the first one, where the annihilations cancel: as many DM as anti-DM particles leave a zone
                    if q == 0:
                        matrix[0, 0, :, 0, k] += flow[k]
                        matrix[0, 0, i, 0, k, i] += annihilated[k]
                        matrix[0, 0, i, S-1, k, i] += annihilated[k]
                        missing[0, 0] += produced[k] - annihilated[k] - flow[k].sum(1)
                    if S == 2:
                        matrix[1, 0, :, q, k] += (1 - 2*q)*flow[k]
                        missing[1, 0] -= (1 - 2*q)*flow[k].sum(1)
                if K == 2:                                                           # balance of the mediator alone
                    capture, decay = exchange[q]*c[q]
                    matrix[q, 1, :, q, 1] += flow[1]
                    matrix[q, 1, i, q, 1, i] += annihilated[1] + decay
                    matrix[q, 1, i, S-1-q, 1, i] += annihilated[1]
                    matrix[q, 1, i, q, 0, i] -= capture
                    missing[q, 1] = produced[1] - annihilated[1] - flow[1].sum(1) + capture - decay
            matrix, missing = matrix.reshape(S*K*N, -1), missing.ravel()
            scale = 1/abs(matrix).max(1)
            change = np.linalg.solve(matrix*scale[:, None], missing*scale).reshape(S, K, N)
            c *= np.exp(np.clip(change, -3, 3))
            if abs(change).max() < 1e-6:
                break
        return (X*c).transpose(0, 2, 1), c.transpose(0, 2, 1), annihilated.T

    def luminosity(self, Y, full=False, tol=2e-3, steps=60):
        """Energy in DM that leaves the core per second, for a distant observer in erg/s.

        full=True returns a dictionary with the luminosity 'L', the flag 'converged', the energies at infinity 'E' and the
        numbers 'escaping' in each group (relative units), the densities 'phi' and the occupations 'X'.
        """
        if not Y > 0:
            raise ValueError('The coupling Y must be positive')
        systems = [self._system(Y, d) for d in self.particles]
        S, L, converged = len(systems), None, False
        near = self.last is not None and abs(np.log(Y/self.last[0])) < 1.2
        X = self.last[1] if near else np.ones((S, self.N, len(self.kinds)))
        for step in range(steps):
            densities = [self._densities(d, X[S-1-q]) for q, d in enumerate(systems)]
            X_old, L_old = X, L
            X, c, annihilated = self._occupations(systems, densities)
            escaping = [d['out']*phi[-1]*factor[-1, self.kind] for d, phi, factor in zip(systems, densities, c)]
            L = sum((e*self.E_inf).sum() for e in escaping)*(2 if S == 1 else 1)*ERG_PER_S
            # changes count where annihilation matters for the number of particles that escape
            relevance = np.minimum(annihilated/(1e-3*sum(e.sum() for e in escaping) + 1e-300), 1)
            converged = L_old is not None and abs(L/L_old - 1) < tol and (abs(np.log(X/X_old))*relevance).max() < 5*tol
            if converged:
                break
        self.last = (Y, X) if converged else None
        if near and not converged:                                                   # once more without the solution of the last coupling
            return self.luminosity(Y, full, tol, steps)
        if not converged:
            warnings.warn(f'No convergence for m = {self.m:g} MeV, M = {self.M:g} MeV and |Y| = {Y:g}, the luminosity is uncertain')
        if not full:
            return L
        return dict(L=L, converged=converged, steps=step + 1, E=self.E_inf, escaping=escaping, phi=densities, X=X,
                    opacity=[d['opacity'] for d in systems])
