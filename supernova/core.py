"""Model of the proto-neutron star one second after the bounce.

Units: energies in MeV, radii in km, luminosities in erg/s.
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

HBARC = 1.973269804e-11                                 # MeV cm
KM = 1e5/HBARC                                          # 1 km in 1/MeV
ERG_PER_S = 1.602176634e-6*2.99792458e10*1e10/HBARC**3  # 1 MeV^4 km^2 c in erg/s
AMU = 1.66053907e-24                                    # atomic mass unit in g
G_NEWTON = 7.4256e-29                                   # G/c^2 in cm/g
FLUX = 7*np.pi**2/960                                   # energy flux of one thermal neutrino species in T^4

PROFILES = Path(__file__).resolve().parent.parent/'profiles'
# Luminosity in all neutrinos for a distant observer, one second after the bounce (see profiles/README.md)
L_NU = {'hot': 7.09e52, 'cold': 4.4e52}


class Core:
    """Profiles of temperature, density, chemical potentials and gravitational redshift.

    name    file profiles/<name>.csv with the columns r_km, T_MeV, rho_g_cm3, mu_nue_MeV and, for a core
            with muons, mu_numu_MeV, from the center to beyond the neutrino sphere. The columns mu_e_MeV
            and mu_mu_MeV with the chemical potentials of electrons and muons (including their masses)
            switch on the reactions of S1 with these particles
    L_nu    luminosity in neutrinos of all flavors for a distant observer in erg/s
    """

    def __init__(self, name='hot', L_nu=None, folder=PROFILES):
        if L_nu is None and name not in L_NU:
            raise ValueError(f"Give L_nu, the neutrino luminosity of the core '{name}' in erg/s")
        table = np.genfromtxt(Path(folder)/f'{name}.csv', delimiter=',', names=True)
        r = table['r_km']
        self.name, self.r_max = name, r.max()
        self.L_nu = float(L_NU[name] if L_nu is None else L_nu)
        self.temperature = PchipInterpolator(r, table['T_MeV'])
        self._log_density = PchipInterpolator(r, np.log10(table['rho_g_cm3']))
        self._mu = {'e': PchipInterpolator(r, table['mu_nue_MeV'])}
        if 'mu_numu_MeV' in table.dtype.names:
            self._mu['mu'] = PchipInterpolator(r, table['mu_numu_MeV'])
        self._mu_lepton = {l: PchipInterpolator(r, table[f'mu_{l}_MeV']) for l in ('e', 'mu') if f'mu_{l}_MeV' in table.dtype.names}
        self._solve_metric()
        self.R_nu = self._neutrino_sphere()

    def density(self, r):
        """Mass density in g/cm^3."""
        return 10**self._log_density(r)

    def chemical_potential(self, flavor, r):
        """Chemical potential of the neutrinos (that of the antineutrinos has the opposite sign)."""
        return self._mu[flavor](r) if flavor in self._mu else np.zeros_like(np.asarray(r, float))

    def charged_leptons(self, r):
        """Chemical potentials of the electrons 'e' and the muons 'mu', as far as the profile contains them."""
        return {l: mu(r) for l, mu in self._mu_lepton.items()}

    def _solve_metric(self):
        """Metric function Phi(r) from hydrostatic equilibrium, matched to the vacuum at the edge of the profile."""
        r = np.linspace(0.02, self.r_max, 6000)
        x = r*1e5
        rho = G_NEWTON*self.density(r)
        shell = 4*np.pi*x**2*rho
        mass = np.r_[0, np.cumsum(0.5*(shell[1:] + shell[:-1])*np.diff(x))]
        pressure, dphi = np.zeros(len(r)), np.zeros(len(r))
        for i in range(len(r) - 1, -1, -1):
            dphi[i] = (mass[i] + 4*np.pi*x[i]**3*pressure[i])/(x[i]*(x[i] - 2*mass[i]))
            if i > 0:
                pressure[i-1] = pressure[i] + (rho[i] + pressure[i])*dphi[i]*(x[i] - x[i-1])
        phi = np.r_[0, np.cumsum(0.5*(dphi[1:] + dphi[:-1])*np.diff(x))]
        self._r_metric = r
        self._phi = phi - phi[-1] + 0.5*np.log(1 - 2*mass[-1]/x[-1])

    def lapse(self, r):
        """Redshift factor. A particle with the local energy E has the energy E*lapse(r) at infinity."""
        return np.exp(np.interp(r, self._r_metric, self._phi))

    def blackbody_luminosity(self, r):
        """Luminosity at infinity of six thermal neutrino species that are emitted at the radius r."""
        r = np.asarray(r, float)
        return 6*FLUX*self.temperature(r)**4*4*np.pi*r**2*self.lapse(r)**2*ERG_PER_S

    def _neutrino_sphere(self):
        """Radius at which six thermal neutrino species radiate the neutrino luminosity."""
        low, high = 15., 24.
        if not self.blackbody_luminosity(16.) > self.L_nu > self.blackbody_luminosity(high):
            raise ValueError(f"The neutrino sphere of the core '{self.name}' must lie between 16 and 24 km")
        for _ in range(60):
            mid = 0.5*(low + high)
            low, high = (mid, high) if self.blackbody_luminosity(mid) > self.L_nu else (low, mid)
        return round(low, 2)

    def zones(self, width=1.):
        """Edges of the radial zones from the center to the neutrino sphere. width scales their size."""
        n = int(round((self.R_nu - 16)/(0.1*width)))
        return np.r_[np.arange(0, 12, 0.5*width), np.arange(12, 16, 0.2*width), np.linspace(16, self.R_nu, n + 1)]

    def neutrino_drift(self, r, sigma_10=1.5e-42, species=4.5):
        """Drift velocity u/c with which the diffusing neutrinos carry their energy outwards.

        Diffusion of thermal neutrinos with the transport cross section sigma_10*(E/10 MeV)^2 (in cm^2) per baryon.
        The number of species counts the heavy-lepton flavors in full and the electron flavor less, because
        its opacity is larger. The flow carries at most the neutrino luminosity of the core, u <= 3/16 at the
        neutrino sphere, and it vanishes where the temperature rises outwards.
        """
        r = np.asarray(r, float)
        T = self.temperature(r)
        slope = (self.temperature(r + 1e-3) - self.temperature(r - 1e-3))/2e-3/1e5       # MeV/cm
        baryons = self.density(r)/AMU
        diffusion = 1.206*species*np.maximum(-slope, 0)/(baryons*sigma_10*T**3)
        return np.minimum(diffusion, 3/16*np.minimum(self.L_nu/self.blackbody_luminosity(r), 1))
