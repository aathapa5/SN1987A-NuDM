# Comparisons

The command `python tests/test_supernova.py` runs the tests of the code. This page describes further comparisons. The notation is that of the [main page](../README.md).

## Comparison with a time-dependent program

A second program, which is not part of this repository, derives all reactions from the Lagrangian and follows the DM and the neutrinos in time. We compared both programs at 38 points on the edges for $Y_\tau$, with the mass ratios of Figs. 8 and 9. The table shows the difference in $|Y|$ at the edges.

| DM | DM mass | Difference |
|---|---|---|
| Fermion | 13 MeV | The upper edge of the second program is 6 to 8% higher. |
| Fermion | 29, 97 and 190 MeV | Less than 3% |
| Scalar | 15 to 97 MeV | Less than 5% at the upper edge |
| Scalar | 140 and 160 MeV | The upper edge of the second program is 1 to 3% higher in the hot core and 9 to 16% higher in the cold core. |

For fermion DM of 13 MeV the DM drags the tau neutrinos along, and their flow grows. This code keeps the flow of the neutrinos fixed, which gives the weaker and therefore conservative upper edge. For scalar DM of 11 MeV the luminosity hardly changes for $|Y|$ between $0.9\times10^{-3}$ and $3.4\times10^{-3}$, so we compared the luminosities instead. They agree within 4 to 17%.

## Effect of single reactions on the bound

**Recoil, thermal motion and Pauli blocking of the nucleons.** These effects reduce the collisions of $S_1$, and more scalar DM leaves the core. The upper edge in $|Y|$ rises with the DM mass. The bound on fermion DM does not change.

| Scalar DM mass | 60 MeV | 86 MeV | 105 MeV | 127 MeV | 155 MeV |
|---|---|---|---|---|---|
| Increase of the upper edge | 1% | 5% | 13% | 30% | factor of 2 |

Scalar DM is excluded for every small coupling up to a mass of 175 MeV. This limit is 157 MeV for nucleons at rest and 178 MeV in the second program.

**Electrons and muons.** Their reactions change the bound very little.

- For a heavy mediator, the upper edge of scalar DM in $|Y|^2/M^2$ moves by less than 0.1% below 90 MeV, by less than 1% below 130 MeV and by 8% at 155 MeV.
- For $Y_\tau$ in Figs. 8 and 9, the edges in $|Y|$ move by less than 1.5% at most masses. The change is larger where the edges are steep. It reaches 9% in Fig. 8 for $m_{S_1}$ between 8 and 13 MeV and above 130 MeV. It reaches 26% in Fig. 9 for $m_F$ between 2.5 and 4 MeV.

**Pairs from nucleon collisions.** The figures of the paper do not depend on the rate of $NN\to NNS_1S_1^{\ast}$. Without this reaction

- the upper edges in Fig. 7, and those above $|Y|=10^{-3}$ in Fig. 8, change by less than 0.01%,
- the luminosity at small couplings changes by less than 1% at $m_{S_1}=160$ and 175 MeV,
- the upper edges at $|Y|$ between $10^{-7}$ and $10^{-5}$ change by 6 to 28%, for $m_{S_1}$ up to 11 MeV and a mediator 16 times heavier. These couplings lie below the range shown in Fig. 8.
