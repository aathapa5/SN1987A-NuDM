# Models of the core

Both models describe the proto-neutron star one second after the bounce of the core.

| File | Star | Equation of state | Muons | Source |
|---|---|---|---|---|
| `hot.csv` | 20 solar masses | SFHo | no | [arXiv:2503.09691](https://arxiv.org/abs/2503.09691) |
| `cold.csv` | 18.8 solar masses (SFHo-18.8 of [arXiv:2005.07141](https://arxiv.org/abs/2005.07141)) | SFHo | yes | [arXiv:2109.03244](https://arxiv.org/abs/2109.03244) |

We read the curves from the published figures. They are not the original data of the simulations.

## Columns

| Column | Content |
|---|---|
| `r_km` | Radius in km |
| `T_MeV` | Temperature in MeV |
| `rho_g_cm3` | Mass density in g/cm<sup>3</sup> |
| `mu_nue_MeV` | Chemical potential of the electron neutrinos in MeV |
| `mu_numu_MeV` | Chemical potential of the muon neutrinos in MeV, only in the cold core |
| `mu_e_MeV` | Chemical potential of the electrons in MeV, including their mass |
| `mu_mu_MeV` | Chemical potential of the muons in MeV, including their mass, only in the cold core |

The chemical potential of the tau neutrinos is zero in both cores. The chemical potential of the muon neutrinos is zero in the hot core.

## Chemical potentials of the electrons and muons

**Cold core.** We read both from the vector graphic of Fig. 1 of [arXiv:2109.03244](https://arxiv.org/abs/2109.03244). They reproduce the electron density in the same figure within 0.3% and the muon density within 2%. The figure ends outside the neutrino sphere. Beyond its range we repeat the last value.

**Hot core.** The source does not show the chemical potential of the electrons. We calculate it from the density, the temperature and `mu_nue_MeV` with the equation of state SFHo ([arXiv:1207.2184](https://arxiv.org/abs/1207.2184)) and the condition of beta equilibrium. As a test we applied this method to the cold core. It gives the published chemical potential of the electrons within 1% at radii below 10 km and within 13% at all radii inside the neutrino sphere.

## Luminosity in neutrinos

The luminosities include all flavors and are those for a distant observer.

**Hot core.** The luminosity is 7.09 × 10<sup>52</sup> erg/s. [arXiv:2612.15469](https://arxiv.org/abs/2612.15469) gives a local luminosity of 9.86 × 10<sup>52</sup> erg/s at a radius of 20.5 km for the version of this model with muons. We multiply it by the square of the redshift factor at this radius, which is 0.848.

**Cold core.** The luminosity is 4.4 × 10<sup>52</sup> erg/s, as given in [arXiv:2109.03244](https://arxiv.org/abs/2109.03244).

The redshift factor follows from the density profile and the equations of hydrostatic equilibrium.

## Neutrino sphere

The code defines the neutrino sphere as the radius at which thermal neutrinos of all flavors radiate the luminosity above. It lies at 20.9 km in the hot core and at 19.4 km in the cold core.
