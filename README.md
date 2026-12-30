# SN1987A-NuDM

This code computes the bound on the interaction of dark matter (DM) with neutrinos from the energy loss of SN 1987A. It accompanies the paper *Probing Neutrino-Dark Matter Interactions using Spikes: Matter Potential, Flavor Composition, and Radiative Neutrino Mass* (arXiv number to be added) and reproduces the supernova bound of its Figs. 7, 8 and 9.

![Region excluded by SN 1987A for a heavy mediator](examples/both_tau_heavy.png)

## Quick start

The code needs Python 3.9 or later with numpy, scipy and matplotlib. There is nothing to compile.

```
git clone https://github.com/aathapa5/SN1987A-NuDM.git
cd SN1987A-NuDM
python -m pip install -r requirements.txt
python run_bound.py
```

The last command computes the figure above, with the excluded regions of Fig. 7 of the paper. The program uses all processor cores of the computer, with one dark matter mass on each core at a time, and takes about five minutes on four cores. The option `--workers 2` limits it to two cores. The folder `results` then contains

- `both_tau_heavy.pdf` and `.png` with the figure,
- `both_tau_heavy_edges.csv` with the excluded range of the coupling for each DM mass,
- `both_tau_heavy.csv` with the luminosity for every mass and coupling of the scan.

The folder `examples` holds the same files from our run for comparison.

## Model

The interaction is

```math
\mathcal{L} = -Y_\ell\,\bar{\nu}_\ell P_R F S_1^* + \mathrm{h.c.}
```

with a Dirac fermion $F$ and a complex scalar $S_1$. The lighter of the two is the DM and the heavier one is the mediator. The scalar is a mixture of a singlet and the neutral component of a doublet. The mixing angle $s_\theta$ fixes its coupling to the $Z$.

A coupling is excluded if

```math
L_{\rm DM} > L_\nu
```

one second after the bounce, where both luminosities are those for a distant observer. The condition has to hold in both models of the core.

| Name | Core | Highest temperature | $L_\nu$ in all flavors |
|---|---|---|---|
| `hot` | 20 solar masses | 58 MeV | 7.1 × 10<sup>52</sup> erg/s |
| `cold` | 18.8 solar masses | 39 MeV | 4.4 × 10<sup>52</sup> erg/s |

## Other cases

| Command | Result |
|---|---|
| `python run_bound.py --dm scalar --flavor tau --ratio 16` | Scalar DM with $m_F = 16 m_{S_1}$, the supernova region of Fig. 8 for $Y_\tau$. The ratios for $Y_e$ and $Y_\mu$ are 13 and 12. |
| `python run_bound.py --dm fermion --flavor tau --ratio 40` | Fermion DM with $m_{S_1} = 40 m_F$, the supernova region of Fig. 9 for $Y_\tau$. The ratios for $Y_e$ and $Y_\mu$ are 40 and 25. |
| `python run_bound.py --dm fermion --mediator 10000` | A mediator with a mass of 10 GeV |
| `python run_bound.py --dm scalar --sin-theta 0` | Scalar DM without the exchange of the $Z$ |
| `python run_bound.py --dm scalar --no-leptons` | Scalar DM without the reactions of $S_1$ with electrons and muons |
| `python run_bound.py --dm scalar --heavy-nucleons` | Scalar DM that scatters on nucleons at rest, without their recoil and Pauli blocking |
| `python run_bound.py --dm fermion --ratio 40 --point 10 1e-3` | One DM mass in MeV and one coupling, which takes about 20 seconds |

The options `--masses` and `--couplings` change the grids. The command `python run_bound.py --help` explains all options.

The same calculation in Python is

```python
from supernova import Model

model = Model(dm='fermion', m=10, M=400, flavor='tau', core='hot')     # masses in MeV
L = model.luminosity(1e-3)                                             # erg/s for the coupling |Y| = 1e-3
print(L/model.core.L_nu)
```

The function `supernova.scan_mass` returns the excluded range of the coupling for one pair of masses.

## Your own core

Write a file `profiles/NAME.csv` with the columns `r_km`, `T_MeV`, `rho_g_cm3`, `mu_nue_MeV` and, for a core with muons, `mu_numu_MeV`, from the center to a radius outside the neutrino sphere. The columns `mu_e_MeV` and `mu_mu_MeV` with the chemical potentials of the electrons and muons are optional. Without them the reactions with these particles are left out. The command

```
python run_bound.py --core NAME 5e52
```

computes the bound with this core instead of the other two, where the last number is the neutrino luminosity for a distant observer in erg/s. In Python the same core is

```python
from supernova import Core, Model

core = Core('NAME', L_nu=5e52)
model = Model(dm='scalar', m=20, M=1e4, flavor='mu', core=core)
```

The neutrino sphere is the radius at which thermal neutrinos of all flavors radiate this luminosity. It must lie between 16 and 24 km, because the zones are chosen for this range. The file [profiles/README.md](profiles/README.md) gives the sources of the two cores that come with the code.

## Method

The code solves the stationary transport equation of the DM in radial zones and energy groups.

- **Production and annihilation.** Pairs of DM particles come from $\nu\bar\nu$ annihilation, with Fermi-Dirac distributions and Pauli blocking. If the mediator is light enough, its pairs are included as well. For $S_1$ the exchange of the $Z$ adds the annihilation of all three neutrino flavors, with the interference, the annihilation of electrons and muons, $e^+e^-\to S_1S_1^*$ and $\mu^+\mu^-\to S_1S_1^*$, and pairs from collisions of two nucleons, $NN\to NNS_1S_1^*$.
- **Collisions with neutrinos.** Scattering away from the pole of the mediator gives the DM a thermal energy. On the pole the DM is captured into the mediator, which is followed as a second kind of particle until it decays.
- **Collisions with nucleons, electrons and muons.** They act on $S_1$ through the exchange of the $Z$. The electrons are degenerate, and the neutrons in the center are partly degenerate. All these rates therefore contain the exact energies and angles of the particles, with thermal motion, recoil, Pauli blocking and the mass of the target. The nucleons form a free gas with 10% protons.
- **Gravity.** The energy at infinity is constant along a path. Particles that are bound by gravity do not reach the observer.
- **Flow of the neutrinos.** DM that is coupled to the neutrinos drifts outwards with them.
- **Transport.** The first two angular moments of the transport equation are solved with an Eddington factor that connects the opaque center with free streaming outside. The two helicities of $F$ are followed separately. The density of the antiparticles enters the annihilation, and the equations are repeated until it no longer changes.

The luminosity counts the energy of all dark particles that cross the neutrino sphere and escape from gravity.

## Checks

The command `python tests/test_supernova.py` runs the tests in one to two minutes.

- An earlier implementation of the same method leaves out the reactions of $S_1$ with electrons and muons and takes the nucleons at rest. With the options `--no-leptons --heavy-nucleons` the edges of the excluded regions agree with it within 3%, in $|Y|^2/M^2$ for a heavy mediator and in $|Y|$ for the mass ratios of Figs. 8 and 9. The difference is larger next to the points where a region closes, because the edges are steep there.
- The reactions with electrons and muons change the bound very little. For a heavy mediator the upper edge for scalar DM moves by less than 0.1% in $|Y|^2/M^2$ below 90 MeV, by less than 1% below 130 MeV and by 8% at 155 MeV. For $Y_\tau$ in Figs. 8 and 9 the edges move by less than 1.5% in $|Y|$, except where they are steep. This is the case for $m_{S_1}$ between 8 and 13 MeV and above 130 MeV in Fig. 8, with changes of up to 9%, and for $m_F$ between 2.5 and 4 MeV in Fig. 9, with changes of up to 26%.
- The recoil, the thermal motion and the Pauli blocking of the nucleons reduce their collisions with $S_1$, and more scalar DM leaves the core. The upper edge in $|Y|$ rises by 1% at 60 MeV, 5% at 86 MeV, 13% at 105 MeV, 30% at 127 MeV and a factor of two at 155 MeV. The largest mass of scalar DM that is excluded for every small coupling changes from 157 to 175 MeV. A second program with the time-dependent transport of $S_1$ and of the neutrinos gives 178 MeV. The edges for fermion DM do not change.
- The rates of $S_1$ with electrons, muons and nucleons agree within 1% with a Monte Carlo integration over the phase space that uses explicit Dirac matrices. For electrons and muons the second program derives the squared amplitudes from the Lagrangian and gives the same rates within 0.2%. With the couplings of a neutrino they agree with the rates of the neutrinos.
- The second program derives all reactions from the Lagrangian and follows the neutrinos together with the DM. We compared 38 points on the edges for $Y_\tau$ and the mass ratios of Figs. 8 and 9. For fermion DM the edges agree within 3% in $|Y|$ at 29, 97 and 190 MeV. At 13 MeV the upper edge of the second program is 6 to 8% higher, because the DM carries tau neutrinos along and their flow grows. This code keeps the flow of the neutrinos fixed, and its upper edge is on the safe side.
- For scalar DM the upper edges of both programs agree within 5% in $|Y|$ from 15 to 97 MeV. At 140 and 160 MeV the second program gives an upper edge that is higher by 1 to 3% in the hot core and by 9 to 16% in the cold core. At 11 MeV the luminosity hardly changes with the coupling for $|Y|$ between $0.9\times10^{-3}$ and $3.4\times10^{-3}$, and the two luminosities agree within 4 to 17%.
- For scalar DM and for light mediators the luminosities of the earlier implementation agree within about 30% with a Monte Carlo simulation of single particles.
- For small couplings and light DM the luminosity agrees within 2% with the volume integral of the production rate.
- Twice as many zones and 60 instead of 40 energy groups change the luminosity by about 1%.

## Limits of the calculation

- The core is a fixed background. The code does not follow its cooling.
- Above the upper edge the DM is trapped. It can still transport heat inside the core. The criterion does not test this, and the region above the upper edge is therefore not shown as excluded.
- Dark particles that are light and strongly coupled leave the core with the neutrinos and carry a similar luminosity. For $m_{S_1} = 40 m_F$ and $m_F$ below 0.2 MeV the luminosity stays between 1.0 and 1.1 $L_\nu$ for all large couplings, and the upper edge has no meaning there.
- The profiles of the cores were read from published figures. They are not the data of the simulations.
- The nucleons are a free gas of point particles. Nuclear forces suppress their collisions further at the highest densities ([astro-ph/9801082](https://arxiv.org/abs/astro-ph/9801082)). This is not included.
- The rate of $NN\to NNS_1S_1^*$ is that of [astro-ph/0003054](https://arxiv.org/abs/astro-ph/0003054) with $\zeta=0.5$. The rate of the second program contains the exchange of a $\rho$ meson, effective masses, the degeneracy and the multiple scattering of the nucleons ([arXiv:1906.11844](https://arxiv.org/abs/1906.11844)), and it is 4 to 17 times smaller in the two cores. The figures of the paper do not depend on this rate. Without these pairs the upper edges in Fig. 7 and those above $|Y|=10^{-3}$ in Fig. 8 change by less than 0.01%, and at small couplings the luminosity changes by less than 1% at $m_{S_1}=160$ and 175 MeV. The upper edges at $|Y|$ between $10^{-7}$ and $10^{-5}$, for $m_{S_1}$ up to 11 MeV and a mediator 16 times heavier, change by 6 to 28%.
- Reactions of $S_1$ with electrons and photons of higher order in the electromagnetic coupling, such as the decay of plasmons into $S_1S_1^*$, are not included. The decay of plasmons is also suppressed by the small vector coupling of the electrons to the $Z$.
- The exchange of the Higgs boson and the heavier scalar states of the doublet are not included.

## Files

| File | Content |
|---|---|
| `run_bound.py` | Scan, tables and figure |
| `supernova/core.py` | Profiles, redshift, neutrino sphere and flow of the neutrinos |
| `supernova/rates.py` | Cross sections and rates |
| `supernova/transport.py` | Transport equation and luminosity |
| `supernova/bound.py` | Excluded range of the coupling |
| `profiles` | The two cores |
| `examples` | Tables and figures of our runs |
| `tests` | Tests and reference luminosities |

## References

- The criterion and the cold core are described in A. Caputo, G. Raffelt and E. Vitagliano, [arXiv:2109.03244](https://arxiv.org/abs/2109.03244). The simulation of this core is from R. Bollig, W. DeRocco, P. W. Graham and H.-T. Janka, [arXiv:2005.07141](https://arxiv.org/abs/2005.07141).
- The hot core is described in C. V. Cappiello, P. S. B. Dev and A. V. Patwardhan, [arXiv:2503.09691](https://arxiv.org/abs/2503.09691). Another public code for DM that couples to neutrinos is [SupernovaDM](https://github.com/ccapp413/SupernovaDM), which belongs to [arXiv:2611.17604](https://arxiv.org/abs/2611.17604).
- The rate of nucleon bremsstrahlung is from T. A. Thompson, A. Burrows and J. E. Horvath, [astro-ph/0003054](https://arxiv.org/abs/astro-ph/0003054).

## Author

Anil Thapa

If you use this code, please cite the paper. The code was written with the help of Claude Opus 5.6 (Anthropic) and is available under the [MIT License](LICENSE).
