# Models of the core

Both models describe the proto-neutron star one second after the bounce.

| File | Model | Source |
|---|---|---|
| `hot.csv` | 20 solar masses, SFHo equation of state, without muons | Read from the figures of [arXiv:2503.09691](https://arxiv.org/abs/2503.09691) |
| `cold.csv` | 18.8 solar masses, SFHo equation of state, with muons (SFHo-18.8 of [arXiv:2005.07141](https://arxiv.org/abs/2005.07141)) | Read from the figures of [arXiv:2109.03244](https://arxiv.org/abs/2109.03244) |

The columns are the radius `r_km`, the temperature `T_MeV`, the mass density `rho_g_cm3` and the chemical potentials `mu_nue_MeV` and `mu_numu_MeV` of the electron and muon neutrinos. The tau neutrinos have no chemical potential, and neither do the muon neutrinos in the hot core. The curves were read from published figures and are not the data of the simulations.

The luminosities in neutrinos of all flavors are those for a distant observer.

- Hot core, 7.09 × 10<sup>52</sup> erg/s. This is the local luminosity of 9.86 × 10<sup>52</sup> erg/s at 20.5 km that [arXiv:2612.15469](https://arxiv.org/abs/2612.15469) gives for the version of the model with muons, times the square of the redshift factor of 0.848 at this radius.
- Cold core, 4.4 × 10<sup>52</sup> erg/s, as given in [arXiv:2109.03244](https://arxiv.org/abs/2109.03244).

The redshift factor follows from the density profile and the equations of hydrostatic equilibrium. The neutrino sphere is the radius at which thermal neutrinos of all flavors radiate the luminosity. It lies at 20.9 km in the hot core and at 19.4 km in the cold core.
