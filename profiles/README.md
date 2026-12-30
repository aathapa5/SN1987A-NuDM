# Models of the core

Both models describe the proto-neutron star one second after the bounce.

| File | Model | Source |
|---|---|---|
| `hot.csv` | 20 solar masses, SFHo equation of state, without muons | Read from the figures of [arXiv:2503.09691](https://arxiv.org/abs/2503.09691) |
| `cold.csv` | 18.8 solar masses, SFHo equation of state, with muons (SFHo-18.8 of [arXiv:2005.07141](https://arxiv.org/abs/2005.07141)) | Read from the figures of [arXiv:2109.03244](https://arxiv.org/abs/2109.03244) |

The columns are the radius `r_km`, the temperature `T_MeV`, the mass density `rho_g_cm3` and the chemical potentials `mu_nue_MeV` and `mu_numu_MeV` of the electron and muon neutrinos. The tau neutrinos have no chemical potential, and neither do the muon neutrinos in the hot core. The curves were read from published figures and are not the data of the simulations.

The columns `mu_e_MeV` and `mu_mu_MeV` are the chemical potentials of the electrons and muons, including their masses.

- Cold core. Both were read from the vector graphic of Fig. 1 of [arXiv:2109.03244](https://arxiv.org/abs/2109.03244). They reproduce the electron density in the same figure within 0.3% and the muon density within 2%. The last value is repeated outside the range of the figure, which lies outside the neutrino sphere.
- Hot core. The source does not show them. They follow from the density, the temperature and `mu_nue_MeV` with the equation of state SFHo ([arXiv:1207.2184](https://arxiv.org/abs/1207.2184)) and the condition of beta equilibrium. For the cold core this method gives the published chemical potential of the electrons within 1% at radii below 10 km and within 13% at all radii inside the neutrino sphere. The simulation of the hot core contains no muons.

The luminosities in neutrinos of all flavors are those for a distant observer.

- Hot core, 7.09 × 10<sup>52</sup> erg/s. This is the local luminosity of 9.86 × 10<sup>52</sup> erg/s at 20.5 km that [arXiv:2612.15469](https://arxiv.org/abs/2612.15469) gives for the version of the model with muons, times the square of the redshift factor of 0.848 at this radius.
- Cold core, 4.4 × 10<sup>52</sup> erg/s, as given in [arXiv:2109.03244](https://arxiv.org/abs/2109.03244).

The redshift factor follows from the density profile and the equations of hydrostatic equilibrium. The neutrino sphere is the radius at which thermal neutrinos of all flavors radiate the luminosity. It lies at 20.9 km in the hot core and at 19.4 km in the cold core.
