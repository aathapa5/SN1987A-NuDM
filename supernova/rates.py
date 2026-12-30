"""Rates of the dark particles in the neutrino gas and among the nucleons of the core.

The interaction is  L = -Y nubar_l P_R F S1^* + h.c.  with a Dirac fermion F and a complex scalar S1.
The lighter of the two is the dark matter (DM), the heavier one is the mediator. S1 also couples to the
Z boson with sin^2(theta) times the coupling of a neutrino. For heavy mediators both exchanges give the
same contact interaction, with the strengths |Y|^2/M^2 and G_Z = 2 sqrt(2) G_F sin^2(theta).

The rates are polynomials in Y. The coefficients of Y^4, Y^2 and 1 are the first index of the arrays
(portal, interference with the Z, Z exchange). Energies are in MeV and opacities in 1/km.
The DM is a classical gas, the neutrinos follow a Fermi-Dirac distribution, and the Pauli blocking of
the neutrinos in the final state is included, so that every process obeys detailed balance.
"""
import numpy as np
from scipy.special import erf, spence

from .core import AMU, HBARC, KM

G_F = 1.1663788e-11                     # MeV^-2
M_NUCLEON = 938.9                       # MeV
PROTON_FRACTION = 0.1                   # protons per nucleon in the collisions with nucleons
# Vector and axial couplings of neutrons and protons to the Z, L = -(G_F/sqrt 2) nubar g_mu (1-g_5) nu Nbar g^mu (C_V - C_A g_5) N
VECTOR2 = (1 - PROTON_FRACTION)*0.5**2 + PROTON_FRACTION*0.038**2
AXIAL2 = 0.635**2
POLE = 0.2                              # |s - M^2| < POLE*(M^2 - m^2) counts as the on-shell mediator


def gauss(n, low=0., high=1.):
    """Nodes and weights of the Gauss-Legendre rule on an interval."""
    x, w = np.polynomial.legendre.leggauss(n)
    return low + (high - low)*(x + 1)/2, (high - low)*w/2


def fermi(x):
    return 1/(np.exp(np.clip(x, -700, 700)) + 1)


def softplus(x):
    """ln(1 + e^x)"""
    return np.logaddexp(0, x)


def contact_strength_z(sin_theta):
    """G_Z in MeV^-2. The exchange of the Z acts like a portal with |Y|^2/M^2 = G_Z."""
    return 2*np.sqrt(2)*G_F*sin_theta**2


# ---------------------------------------------------------------------------------------------------------------------
# Production of pairs and annihilation
# ---------------------------------------------------------------------------------------------------------------------
def pairs_of_fermions(s, m, M):
    """Cross section of nu nubar -> F Fbar for Y = 1, by exchange of a scalar of mass M."""
    b, D = np.sqrt(np.clip(1 - 4*m*m/s, 0, 1)), M*M - m*m
    exact = (b*(2*D*D + M*M*s)/(D*D + M*M*s) - 4*D/s*np.arctanh(b*s/(s + 2*D)))/(16*np.pi*s)
    contact = b*s*(1 + b*b/3)/(64*np.pi*D*D)
    return np.array([np.where(s < 2e-3*abs(D), contact, exact)])


def pairs_of_scalars(s, m, M, G_Z):
    """Cross section of nu nubar -> S1 S1^* by exchange of a fermion of mass M and of the Z: coefficients of Y^4, Y^2 and 1."""
    b, D = np.sqrt(np.clip(1 - 4*m*m/s, 0, 1)), M*M - m*m
    contact = b**3*s/(96*np.pi)
    A = 1 + 2*D/s
    log = np.log((A + b)/(A - b))
    heavy = s < 2e-3*abs(D)
    portal = np.where(heavy, contact/D**2, (A*log - 2*b)/(16*np.pi*s))
    interference = np.where(heavy, 2*contact/D, ((b*b - A*A)*log + 2*A*b)/(32*np.pi))
    return np.array([portal, G_Z*interference, G_Z**2*contact])


def annihilation(E, m, spins, T, mu, cross_section):
    """Absorption of a dark particle by annihilation, X Xbar -> nu nubar, on thermal antiparticles.

    By detailed balance this opacity times the thermal density is the rate of nu nubar -> X Xbar.
    cross_section(s) belongs to the production, summed over the spins of X. mu is the chemical potential
    of the neutrinos. The energy of the neutrino is uniform between its limits (isotropic emission).
    """
    p = np.sqrt((E - m)*(E + m))[:, None, None]
    E1 = E[:, None, None]
    t, wt = gauss(24)
    kinetic = 36*T*t*t                                               # kinetic energy of the antiparticle
    w2 = 72*T*t*wt*np.exp(-(m + kinetic)/T)
    E2 = (m + kinetic)[None, :, None]
    p2 = np.sqrt(kinetic*(kinetic + 2*m))[None, :, None]
    angle, wa = gauss(16, 0, np.pi)
    s = 2*m*m + 2*E1*E2 - 2*p*p2*np.cos(angle)
    ds = 2*p*p2*np.sin(angle)*wa
    b2 = np.clip(1 - 4*m*m/s, 1e-12, 1)
    total = E1 + E2
    P = np.sqrt(np.maximum(total**2 - s, 1e-12*total**2))
    e, high, low = total/T, ((total + P)/2 - mu)/T, ((total - P)/2 - mu)/T
    unblocked = T/P/(1 - np.exp(-e))*(softplus(high) - softplus(high - e) - softplus(low) + softplus(low - e))
    integrand = ds*0.5*s*np.sqrt(b2)*cross_section(s)/(spins**2*b2)*unblocked
    return KM*spins/(8*np.pi**2*p[:, 0, 0]**2)*np.einsum('cijk,j->ci', integrand, w2)


def annihilation_helicity(E, m, T):
    """Asymmetry (k_+ - k_-)/(k_+ + k_-) of the annihilation rates of the two helicities of F, for a heavy mediator.

    The portal is chiral. In the squared amplitude the momentum p of a particle with the helicity h stands
    as (E + h p)(1, h p/|p|), so that the helicity -1 decouples for energies far above the mass.
    """
    p = np.sqrt((E - m)*(E + m))[:, None, None]
    E1 = E[:, None, None]
    t, wt = gauss(24)
    kinetic = 36*T*t*t
    E2 = (m + kinetic)[None, :, None]
    p2 = np.sqrt(kinetic*(kinetic + 2*m))[None, :, None]
    c, wc = gauss(16, -1, 1)
    product = E1*E2 - p*p2*c
    s = 2*m*m + 2*product
    weight = (t*wt*np.exp(-kinetic/T))[None, :, None]*wc*p2
    plus, minus = [(weight*(s*q + 2*(m*m + q)*(m*m + product))).sum((1, 2))
                   for q in ((E1 + p)*(E2 - p2*c), (E1 - p)*(E2 + p2*c))]
    return (plus - minus)/(plus + minus)


# ---------------------------------------------------------------------------------------------------------------------
# Collisions with neutrinos
# ---------------------------------------------------------------------------------------------------------------------
_T, _WT = gauss(12)
_Q, _WQ = gauss(6)
_L, _WL = gauss(6)
_COS_PHI = np.cos(np.pi*(np.arange(3) + 0.5)/3)


def collisions(channel, E, m, M, T, mu, G_Z=None):
    """Collisions DM + nu -> DM + nu away from the pole of the mediator, for one zone of the core.

    channel  's': the mediator is in the s channel, 'u': it is in the u channel
    mu       chemical potential of the neutrinos (of the antineutrinos: minus that of the neutrinos)
    G_Z      None for the fermion F, else the strength of Z exchange for the scalar S1
    Returns the opacity and the opacity times the mean of 1 - cos(angle of deflection), each with the
    indices [power of Y, helicity, energy]. The helicities are +1 and -1 for F, and there is one entry for S1.

    With y = s - m^2 and w = m^2 - u the opacity is
      k = 1/(256 pi^3 p^2) Int dy/y Int dk f(k) Int dw |M|^2 <1 - f(k')>,
    where k and k' are the energies of the incoming and outgoing neutrino and <> is the average over the azimuth.
    """
    D = M*M - m*m
    p = np.sqrt((E - m)*(E + m))
    y_max = 2*(E + p)*(max(mu, 0) + 25*T)
    if channel == 's':                                               # the window around the pole is left out
        ends = [(0*E, np.minimum(y_max, (1 - POLE)*D)), (np.minimum(y_max, (1 + POLE)*D), y_max)]
    else:
        ends = [(0*E, y_max)]
    y = np.concatenate([a[:, None] + (b - a)[:, None]*_T**3 for a, b in ends], 1)
    dlny = np.concatenate([(b - a)[:, None]*3*_T**2*_WT for a, b in ends], 1)/np.maximum(y, 1e-300)
    E_, p_ = E[:, None, None, None, None], p[:, None, None, None, None]

    # energy k of the incoming neutrino between its limits, with the weight f(k) dk
    q1, q2 = softplus((mu - y/(2*(E + p)[:, None]))/T), softplus((mu - y*(E + p)[:, None]/(2*m*m))/T)
    q = q2[..., None] + (q1 - q2)[..., None]*_Q
    k = mu - T*np.log(np.where(q > 1e-8, np.expm1(np.maximum(q, 1e-300)), q) + 1e-300)
    weight = (dlny*T*(q1 - q2))[..., None]*_WQ
    k, weight = k[..., None, None], weight[..., None, None]
    y = y[:, :, None, None, None]
    s = y + m*m

    # scattering angle in the center-of-mass frame, squared amplitude for Y = 1
    if channel == 's':
        cos_star = (2*_L - 1)[:, None]
        w = y - y*y/(2*s)*(1 - cos_star)
        dw = y*y/s*_WL[:, None]
        portal = 1/(D - y)
        square = w*0 + y*y if G_Z is None else y*y*(1 + cos_star)/2
    else:
        w_min, span = m*m*y/s, y*y/s
        scale = np.log1p(span/(D + w_min))
        z = (D + w_min)*np.expm1(scale*_L[:, None])
        w, dw = w_min + z, scale*(D + w_min + z)*_WL[:, None]
        cos_star = 1 - 2*(1 - np.minimum(z/span, 1))
        portal = 1/(D + w)
        square = w*w if G_Z is None else s*z
    parts = [portal**2] if G_Z is None else [portal**2, 2*portal*G_Z, 0*portal + G_Z**2]

    # energy of the outgoing neutrino and deflection of the DM
    k_star, E_tot = y/(2*np.sqrt(s)), E_ + k
    P = np.sqrt(np.maximum(E_tot**2 - s, 1e-300))
    c0 = np.clip((k*np.sqrt(s)/k_star - E_tot)/P, -1, 1)
    c1 = c0*cos_star + np.sqrt((1 - c0*c0)*(1 - cos_star**2))*_COS_PHI
    k_out = k_star*(E_tot + P*c1)/np.sqrt(s)
    E_out = np.maximum(E_tot - k_out, m*(1 + 1e-12))
    p_out = np.sqrt((E_out - m)*(E_out + m))
    cos_dm = np.clip((E_*E_out - m*m - (y - w)/2)/(p_*p_out), -1, 1)
    weight = weight*dw*square*fermi((mu - k_out)/T)/len(_COS_PHI)
    if G_Z is None:                                                  # the helicity h couples with (1 + h a)/2 of the sum of both
        a = np.clip((E_ - 2*m*m*(k/y if channel == 's' else k_out/w))/p_, -1, 1)
        helicities = [(1 + a)/2, (1 - a)/2]
    else:
        helicities = [1.]
    norm = KM/(256*np.pi**3*p*p)
    table = np.array([[[norm*(weight*part*h*f).sum((1, 2, 3, 4)) for h in helicities] for part in parts]
                      for f in (1., 1 - cos_dm)])
    return table[0], table[1]


# ---------------------------------------------------------------------------------------------------------------------
# On-shell mediator: capture DM + nu -> mediator and decay mediator -> DM + nu
# ---------------------------------------------------------------------------------------------------------------------
def _fermi_moments(k, mu, T):
    """Integrals of f and of (k' - k) f over the energies k' above k."""
    x = np.clip((mu - k)/T, -700, 700)
    y = np.minimum(x, 30.)
    first = np.where(x < -30, np.exp(np.minimum(x, 0.)),
                     np.where(x > 30, x*x/2 + np.pi**2/6, -spence(1 + np.exp(y))))
    return T*softplus(x), T*T*first


def capture_and_decay(dm, mediator, m, M, T, mu, fermion):
    """Capture and decay between the energy groups of the DM and of the mediator, for one zone and Y = 1.

    dm, mediator   dictionaries with the energies E, momenta p, limits low and high of the groups, and the
                   flux v*n of the thermal gas in each group (for F as DM: of one helicity)
    mu             chemical potential of the neutrinos that form the mediator
    Returns the opacities capture[group of the DM, group of the mediator] and decay[mediator, DM], and the same
    arrays times the mean cosine of the angle between the DM and the mediator.
    For F as DM the first half of the DM groups has the helicity +1 and the second half -1.
    """
    D = M*M - m*m
    E, p, Em, pm = dm['E'], dm['p'], mediator['E'], mediator['p']
    a, b = np.flatnonzero(dm['exists']), np.flatnonzero(mediator['exists'])
    na, nb, nh = len(E), len(Em), 2 if fermion else 1
    zero = np.zeros((nh*na, nb))
    if len(a) == 0 or len(b) == 0:
        return zero, zero.T, zero, zero.T
    Ea, pa, Eb, pb = E[a, None], p[a, None], Em[None, b], pm[None, b]
    low_k, high_k = D/(2*(Ea + pa)), D*(Ea + pa)/(2*m*m)              # energies of the neutrinos that can reach the pole
    share = lambda k, EE, pp: np.clip((EE - 2*m*m*k/D)/pp, -1, 1)     # asymmetry of the coupling between the two helicities

    # capture of a DM particle with the central energy of its group into each group of the mediator
    k1, k2 = [np.clip(x[None, b] - Ea, low_k, high_k) for x in (mediator['low'], mediator['high'])]
    (i1, j1), (i2, j2) = _fermi_moments(k1, mu, T), _fermi_moments(k2, mu, T)
    all_h = np.where(k2 > k1, np.maximum(i1 - i2, 0), 0)
    prefactor = KM*D/(16*np.pi*pa**2)
    if fermion:
        minus = (j1 + (k1 - low_k)*i1 - j2 - (k2 - low_k)*i2)/(high_k - low_k)
        minus = np.where(k2 > k1, np.clip(minus, 0, all_h), 0)
        capture = np.concatenate((prefactor*(all_h - minus), prefactor*minus))
    else:
        capture = prefactor*all_h

    # decay of a mediator with the central energy of its group: the energy of the DM is uniform between two limits
    E_rest, p_rest = (M*M + m*m)/(2*M), D/(2*M)
    first, last = (Eb*E_rest - pb*p_rest)/M, (Eb*E_rest + pb*p_rest)/M
    lo, hi = np.maximum(dm['low'][a, None], first), np.minimum(dm['high'][a, None], last)
    center = 0.5*(lo + hi)
    k = np.maximum(Eb - center, 1e-300)
    decay = np.maximum(hi - lo, 0)/(last - first)*fermi((mu - k)/T)
    if fermion:
        h = share(k, center, np.sqrt(np.maximum((center - m)*(center + m), 1e-300)))
        decay = np.concatenate((decay*(1 + h)/2, decay*(1 - h)/2))

    # total rates and mean angles from integrals over the energy of the neutrino
    x, wx = gauss(48)
    c = 2*x[:, None] - 1                                              # direction of the DM in the rest frame of the mediator
    along = Eb/M*p_rest*c + pb/M*E_rest
    k = Eb - (Eb*E_rest + pb*p_rest*c)/M
    free = fermi((mu - k)/T)*wx[:, None]
    unblocked = free.sum(0)
    turn_b = (free*(1 - along/np.sqrt(along**2 + p_rest**2*(1 - c*c)))).sum(0)/unblocked
    width = D*D/((16 if fermion else 32)*np.pi*M*M)                  # M*Gamma/Y^2, one half for the two spins of F
    total_b = KM*width*unblocked/pb[0]
    top = np.maximum(np.minimum(high_k, low_k + 45*T + max(mu, 0)), low_k*(1 + 1e-12))
    kk = low_k*(top/low_k)**x                                         # shape (DM groups, nodes)
    f = kk*np.log(top/low_k)*fermi((kk - mu)/T)*wx
    cn = np.clip((Ea - D/(2*kk))/pa, -1, 1)
    turn = 1 - np.clip((pa + kk*cn)/np.sqrt(pa**2 + kk**2 + 2*pa*kk*cn), -1, 1)
    ws = [f*(1 + z*share(kk, Ea, pa)) for z in ((1, -1) if fermion else (0,))]
    turn_a = np.concatenate([(w*turn).sum(1)/np.maximum(w.sum(1), 1e-300) for w in ws])
    total_a = capture.sum(1)

    # In equilibrium the flows a -> b and b -> a are equal. Mean of the two estimates, scaled to the total rates
    flux_a, flux_b = np.tile(dm['flux'][a], nh), mediator['flux'][b]
    flow = 0.5*(flux_a[:, None]*capture + flux_b*decay/np.maximum(decay.sum(0), 1e-300)*total_b)
    out_b, out_a = flux_b*total_b, flux_a*total_a
    out_a = out_a*out_b.sum()/max(out_a.sum(), 1e-300)
    for _ in range(8):
        flow = flow*(out_b/np.maximum(flow.sum(0), 1e-300))
        flow = flow*(out_a/np.maximum(flow.sum(1), 1e-300))[:, None]

    # angle between the DM and the mediator from their energies, scaled to the exact mean of each group
    turn = np.tile(1 - np.clip((pa**2 + pb**2 - (Eb - Ea)**2)/(2*pa*pb), -1, 1), (nh, 1))
    share_a = flow/np.maximum(flow.sum(1, keepdims=True), 1e-300)
    share_b = flow/np.maximum(flow.sum(0, keepdims=True), 1e-300)
    mean_a, mean_b = (share_a*turn).sum(1), (share_b*turn).sum(0)
    fa = np.divide(turn_a, mean_a, out=np.ones_like(mean_a), where=mean_a > 1e-12)[:, None]
    fb = np.divide(turn_b, mean_b, out=np.ones_like(mean_b), where=mean_b > 1e-12)
    index = np.concatenate([a + h*na for h in range(nh)])
    capture, decay, capture_cos, decay_cos = zero.copy(), zero.T.copy(), zero.copy(), zero.T.copy()
    capture[np.ix_(index, b)] = share_a*total_a[:, None]
    decay[np.ix_(b, index)] = (share_b*total_b).T
    capture_cos[np.ix_(index, b)] = share_a*total_a[:, None]*(1 - np.minimum(turn*fa, 2))
    decay_cos[np.ix_(b, index)] = (share_b*total_b*(1 - np.minimum(turn*fb, 2))).T
    return capture, decay, capture_cos, decay_cos


# ---------------------------------------------------------------------------------------------------------------------
# Z exchange of S1 with nucleons
# ---------------------------------------------------------------------------------------------------------------------
def nucleon_transport(E, p, rho, sin_theta):
    """Transport opacity of S1 in collisions with nucleons, for nucleons at rest."""
    sigma = G_F**2*sin_theta**4/np.pi*(2*VECTOR2*E**2 + 2/3*AXIAL2*p**2)*HBARC**2
    return rho/AMU*sigma*1e5


def nucleon_recoil(E, p, low, high, exists, m, rho, T, sin_theta):
    """Opacity [group a, group b] of S1 for collisions with thermal nucleons that recoil (non-degenerate and non-relativistic).

    For the momentum transfer q the nucleons take the energy w with the probability
    exp(-(w - e)^2/(4 T e))/sqrt(4 pi T e), where e = q^2/(2 M_N).
    """
    a = np.flatnonzero(exists)
    c, wc = gauss(12, -1, 1)
    Ea, Eb, pa, pb = E[a, None, None], E[None, a, None], p[a, None, None], p[None, a, None]
    recoil = np.maximum(pa**2 + pb**2 - 2*pa*pb*c, 1e-300)/(2*M_NUCLEON)
    width = np.sqrt(4*T*recoil)
    probability = 0.5*(erf((Ea - low[None, a, None] - recoil)/width) - erf((Ea - high[None, a, None] - recoil)/width))
    square = (VECTOR2*(Ea + Eb)**2 + AXIAL2*(pa**2 + pb**2 + 2*pa*pb*c))/4
    rate = np.zeros((len(E), len(E)))
    rate[np.ix_(a, a)] = rho/AMU*G_F**2*sin_theta**4/np.pi*HBARC**2*1e5*((square*probability)@wc)*p[a]/p[a, None]
    return rate


def bremsstrahlung(E, p, dE, m, rho, T, sin_theta):
    """Absorption of S1 that balances its emission in pairs by nucleon collisions, N N -> N N S1 S1^*.

    The emission of neutrino pairs of one flavor is Eq. (3.44) of Thompson, Burrows and Horvath, astro-ph/0003054, with
    zeta = 0.5. Pairs of S1 carry one half of it times sin^4(theta), reduced by the Boltzmann factor of their mass.
    """
    n, x = 1 - PROTON_FRACTION, m/T
    emission = 1.04e30*0.5*(n**2 + PROTON_FRACTION**2 + 28/3*n*PROTON_FRACTION)*(rho/1e14)**2*T**5.5*sin_theta**4/2  # erg/cm^3/s
    emission *= np.exp(-2*x)*(1 + 2*x)/2                              # one of the two scalars
    emission *= HBARC**3*1e5/(1.602176634e-6*2.99792458e10)           # MeV^4 per km
    thermal = (p*E*dE/(2*np.pi**2)*E*np.exp(-E/T)).sum()              # energy density of S1 in equilibrium
    return emission/thermal*E/p
