# SN1987A-NuDM

This code calculates the supernova bound on dark matter (DM) that interacts with neutrinos. The hot core of a supernova produces DM particles, and the particles that escape carry energy away. SN 1987A excludes a coupling if the DM carries away more energy than the neutrinos.

The code belongs to the paper *Neutrino-Dark Matter Interactions in Spikes: Matter Potential, Flavor Composition, and Neutrino Mass* (to appear on the arXiv). It reproduces the supernova regions of Figs. 7, 8 and 9.

![Region excluded by SN 1987A for a heavy mediator](examples/both_tau_heavy.png)

*Excluded coupling to the tau neutrino for scalar DM (left) and fermion DM (right) with a heavy mediator. The green region is excluded in both models of the supernova core. The gray lines show the edges for each core alone.*

**Contents:** [Quick start](#quick-start) · [Results](#results) · [Model](#model) · [Other cases](#other-cases) · [Your own core](#your-own-core) · [Method](#method) · [Limitations](#limitations) · [Tests](#tests) · [Files](#files) · [References](#references) · [Citation](#citation)

## Quick start

You need Python 3.9 or later. There is nothing to compile. On macOS and Linux, enter these commands in a terminal.

```
git clone https://github.com/aathapa5/SN1987A-NuDM.git
cd SN1987A-NuDM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_bound.py
```

On Windows, replace the third and the fourth line by `py -m venv .venv` and `.venv\Scripts\activate`.

The first two commands download the code. The next two create and activate a Python environment for it. The fifth command installs numpy, scipy and matplotlib in this environment. If you open a new terminal later, go to the folder `SN1987A-NuDM` and activate the environment again.

The last command calculates the figure above. It takes about five minutes on four processor cores. The program uses all processor cores of the computer. The option `--workers 2` limits it to two.

## Results

The program writes four files into the folder `results`. Our own results are in the folder `examples`, so that you can compare.

| File | Content |
|---|---|
| `both_tau_heavy.pdf`, `both_tau_heavy.png` | Figure with the excluded region |
| `both_tau_heavy_edges.csv` | Smallest and largest excluded coupling for each DM mass |
| `both_tau_heavy.csv` | Luminosity in DM for each mass and coupling, divided by the luminosity in neutrinos |

A coupling is excluded if the luminosity ratios of both cores, `L_over_Lnu_hot` and `L_over_Lnu_cold`, are larger than 1. If an edge is equal to the smallest or the largest coupling of the scan, the excluded range continues beyond the scan.

The file names contain the DM, the flavor, the mediator and the options for the physics that you change. They do not contain the grids of `--masses` and `--couplings`. A later run with the same name replaces the files. The option `--name NAME` chooses another name.

The program finds the luminosity by iteration. If the iteration does not converge for a coupling, the program prints the message "No convergence" with the masses and the coupling. The luminosity at this point is then uncertain. You can judge it from the neighboring couplings in the table. This message does not appear for the regions of the tau neutrino in Figs. 7, 8 and 9.

## Model

The interaction is

```math
\mathcal{L} = -Y_\ell\,\bar{\nu}_\ell P_R F S_1^* + \mathrm{h.c.}
```

Here $\nu_\ell$ is the neutrino of flavor $\ell=e,\mu,\tau$, $F$ is a Dirac fermion, $S_1$ is a complex scalar and $Y_\ell$ is the coupling. The lighter of $F$ and $S_1$ is the DM with the mass $m$. The heavier one is the mediator with the mass $M$. If the mediator is much heavier than the energies in the core, the bound depends only on $|Y_\ell|^2/M^2$.

The scalar $S_1$ is a mixture of a singlet and the neutral component of a doublet, with the mixing angle $\theta$. It therefore couples to the $Z$ boson with $\sin^2\theta$ times the strength of a neutrino. The default is $\sin\theta=0.2$. With this value the exchange of the $Z$ alone produces enough scalar DM below a mass of 175 MeV, and the excluded region has no lower edge.

A coupling is excluded if the luminosity in DM exceeds the luminosity in neutrinos,

```math
L_{\rm DM} > L_\nu ,
```

one second after the bounce of the core. Both luminosities are those for a distant observer. The condition has to hold in two models of the core.

| Name | Mass of the star | Highest temperature | $L_\nu$ in all flavors |
|---|---|---|---|
| `hot` | 20 solar masses | 58 MeV | 7.1 × 10<sup>52</sup> erg/s |
| `cold` | 18.8 solar masses | 39 MeV | 4.4 × 10<sup>52</sup> erg/s |

The file [profiles/README.md](profiles/README.md) gives the sources of both models.

## Other cases

These commands reproduce the supernova regions of Figs. 8 and 9 for $Y_\tau$.

| Figure | DM | Command | Mediator mass for $Y_\tau$ | For $Y_e$ | For $Y_\mu$ |
|---|---|---|---|---|---|
| 8 | scalar | `python run_bound.py --dm scalar --flavor tau --ratio 16` | $16 m$ | $13 m$ | $12 m$ |
| 9 | fermion | `python run_bound.py --dm fermion --flavor tau --ratio 40` | $40 m$ | $40 m$ | $25 m$ |

For the other flavors, replace `tau` by `e` or `mu` and use the ratio from the table. For example, `python run_bound.py --dm scalar --flavor mu --ratio 12` gives the region for $Y_\mu$ in Fig. 8.

The most useful options are

| Option | Meaning |
|---|---|
| `--dm scalar`, `--dm fermion` | Choose $S_1$ or $F$ as the DM. Without this option the program calculates both. |
| `--flavor e`, `--flavor mu`, `--flavor tau` | Neutrino that couples to the DM |
| `--mediator 10000` | Mediator with a fixed mass in MeV, here 10 GeV |
| `--ratio 40` | Mediator mass in units of the DM mass |
| `--sin-theta 0` | Value of $\sin\theta$. The value 0 removes the exchange of the $Z$. |
| `--masses 1 100 20` | 20 DM masses between 1 and 100 MeV |
| `--couplings 1e-6 1 25` | 25 couplings between 10<sup>-6</sup> and 1. The values are $Y$, or $Y^2/M^2$ in GeV<sup>-2</sup> for a heavy mediator. |
| `--ratio 40 --point 10 1e-3` | One DM mass in MeV and one coupling, which takes about 20 seconds |
| `--no-leptons` | Leave out the reactions of $S_1$ with electrons and muons |
| `--heavy-nucleons` | Treat the nucleons as particles at rest, without recoil and Pauli blocking |
| `--name NAME` | Name of the output files |

The command `python run_bound.py --help` lists all options.

You can also use the code from Python.

```python
from supernova import Model

model = Model(dm='fermion', m=10, M=400, flavor='tau', core='hot')     # masses in MeV
L = model.luminosity(1e-3)                                             # erg/s for the coupling |Y| = 1e-3
print(L/model.core.L_nu)                                               # excluded in this core if larger than 1
```

The function `supernova.scan_mass` returns the excluded range of the coupling for one DM mass and one mediator mass.

## Your own core

You can replace the two cores by your own model.

1. Write the file `profiles/NAME.csv`. The first line contains the names of the columns, `r_km,T_MeV,rho_g_cm3,mu_nue_MeV`. Each of the following lines contains the values at one radius, separated by commas, from the center to a point outside the neutrino sphere. The columns are the radius, the temperature, the mass density and the chemical potential of the electron neutrinos. The file `profiles/hot.csv` is an example.
2. Add the column `mu_numu_MeV` with the chemical potential of the muon neutrinos if the core contains muons.
3. Add the columns `mu_e_MeV` and `mu_mu_MeV` with the chemical potentials of the electrons and muons, including their masses, if you want to include the reactions of $S_1$ with these particles.
4. Start the program with the name of the core and its luminosity in neutrinos for a distant observer in erg/s.

```
python run_bound.py --core NAME 5e52
```

The results are then in the files `both_tau_heavy_NAME`.

In Python the same core is

```python
from supernova import Core, Model

core = Core('NAME', L_nu=5e52)
model = Model(dm='scalar', m=20, M=1e4, flavor='mu', core=core)
```

The code defines the neutrino sphere as the radius at which thermal neutrinos of all flavors radiate the luminosity $L_\nu$. This radius must lie between 16 and 24 km.

## Method

The code divides the core into spherical shells and the energy of the DM into groups. It then solves the stationary transport equation, in which production, annihilation, collisions and the flow between the shells balance each other. The luminosity counts the energy of all DM particles that cross the neutrino sphere and escape from the gravity of the star.

**Production and annihilation.** A neutrino and an antineutrino annihilate into a pair of DM particles. Pairs of the mediator are included as well if the mediator is light enough. The exchange of the $Z$ adds three sources of scalar DM.

- Neutrinos and antineutrinos of all three flavors annihilate into $S_1S_1^{\ast}$. The interference with the exchange of $F$ is included.
- Electrons and muons annihilate, $e^+e^-\to S_1S_1^{\ast}$ and $\mu^+\mu^-\to S_1S_1^{\ast}$.
- Two nucleons $N$ radiate a pair in a collision, $NN\to NNS_1S_1^{\ast}$.

**Collisions with neutrinos.** Scattering exchanges energy between the DM and the neutrinos. If the energy matches the mass of the mediator, the DM and the neutrino form a real mediator. The code follows the mediator as a second kind of particle until it decays.

**Collisions with nucleons, electrons and muons.** The scalar $S_1$ scatters on these particles through the exchange of the $Z$. The rates contain the exact kinematics, the thermal motion and the recoil of the target and Pauli blocking. The nucleons form a free gas with 10% protons.

**Motion of the neutrinos.** The neutrinos diffuse outwards and drag the DM along.

**Gravity.** The code includes the redshift of the energy. Particles that are bound by gravity do not contribute to the luminosity.

**Transport.** The code solves the first two angular moments of the transport equation. An Eddington factor connects the opaque center with free streaming outside. The two helicities of $F$ are followed separately. The annihilation rate depends on the density of the antiparticles, so the code repeats the solution until this density no longer changes.

## Limitations

- **Fixed core.** The code uses the core at one second after the bounce. It does not follow the cooling, and the DM does not change the core.
- **Trapped DM.** Above the upper edge of the excluded region the DM is trapped. It can still transport heat inside the core. The code does not test this effect, so a coupling above the upper edge is not necessarily allowed.
- **Very light DM with a large coupling.** Such particles leave the core together with the neutrinos and carry a similar luminosity. For $m_{S_1}=40 m_F$ and $m_F$ below 0.2 MeV, the luminosity stays between 1.0 and 1.1 $L_\nu$ for all large couplings. The upper edge has no meaning there.
- **Profiles.** The profiles of the two cores were read from published figures. They are not the original data of the simulations.
- **Nuclear forces.** The nucleons are a free gas of point particles. Nuclear forces reduce the collisions further at the highest densities ([astro-ph/9801082](https://arxiv.org/abs/astro-ph/9801082)). This effect is not included.
- **Pairs from nucleon collisions.** The rate of $NN\to NNS_1S_1^{\ast}$ is taken from [astro-ph/0003054](https://arxiv.org/abs/astro-ph/0003054) with the parameter $\zeta=0.5$. A more complete rate ([arXiv:1906.11844](https://arxiv.org/abs/1906.11844)) is 4 to 17 times smaller in the two cores. The figures of the paper do not depend on this rate, as shown in [tests/README.md](tests/README.md).
- **Missing reactions.** Reactions of higher order in the electromagnetic coupling, such as the decay of plasmons into $S_1S_1^{\ast}$, are not included. The exchange of the Higgs boson and of the heavier scalar states of the doublet is not included either.

## Tests

The command

```
python tests/test_supernova.py
```

runs the tests in one to two minutes. The table shows how accurate the rates and the solution are.

| Quantity | Compared with | Agreement |
|---|---|---|
| Rates of $S_1$ with electrons, muons and nucleons | Monte Carlo integration over the phase space with explicit Dirac matrices | 1% |
| Rates of $S_1$ with electrons and muons | Squared amplitudes that a second program derives from the Lagrangian | 0.2% |
| Luminosity for small couplings and light DM | Volume integral of the production rate | 2% |
| Luminosity | Twice as many shells, and 60 instead of 40 energy groups | about 1% |
| Edges of the excluded regions, with `--no-leptons --heavy-nucleons` | Earlier program with the same method and the same approximations | 3% |

The last comparison refers to $|Y|^2/M^2$ for a heavy mediator and to $|Y|$ for the mass ratios of Figs. 8 and 9. The difference is larger where an excluded region closes, because the edges are steep there. For scalar DM and for light mediators, the luminosities of the earlier program agree within about 30% with a Monte Carlo simulation of single particles.

The file [tests/README.md](tests/README.md) describes a comparison with a time-dependent program and the effect of single reactions on the bound.

## Files

| File | Content |
|---|---|
| `run_bound.py` | Program that scans the masses and couplings and writes the tables and the figure |
| `supernova/core.py` | Profiles of the core, redshift, neutrino sphere and flow of the neutrinos |
| `supernova/rates.py` | Cross sections and rates |
| `supernova/transport.py` | Transport equation and luminosity |
| `supernova/bound.py` | Excluded range of the coupling |
| `profiles` | Data of the two cores |
| `examples` | Our results for Figs. 7, 8 and 9 |
| `tests` | Tests, reference luminosities and comparisons |

## References

- **Criterion and cold core.** A. Caputo, G. Raffelt and E. Vitagliano, [arXiv:2109.03244](https://arxiv.org/abs/2109.03244). The simulation of the cold core is from R. Bollig, W. DeRocco, P. W. Graham and H.-T. Janka, [arXiv:2005.07141](https://arxiv.org/abs/2005.07141).
- **Hot core.** C. V. Cappiello, P. S. B. Dev and A. V. Patwardhan, [arXiv:2503.09691](https://arxiv.org/abs/2503.09691).
- **Nucleon bremsstrahlung.** T. A. Thompson, A. Burrows and J. E. Horvath, [astro-ph/0003054](https://arxiv.org/abs/astro-ph/0003054).
- **Another public code** for DM that couples to neutrinos is [SupernovaDM](https://github.com/ccapp413/SupernovaDM), which belongs to [arXiv:2611.17604](https://arxiv.org/abs/2611.17604).

## Citation

If you use this code, please cite the paper named at the top of this page.

Author: Anil Thapa. The code was written with the help of Claude Opus 5.6 (Anthropic). It is available under the [MIT License](LICENSE).
