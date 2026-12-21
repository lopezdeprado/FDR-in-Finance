import numpy as np
import math
import matplotlib.pyplot as plt

plt.rcParams['mathtext.fontset'] = 'dejavusans'

# Case A parameters for Section 4.4.1
pi0 = 0.95          # trial-level null prevalence
delta1 = 0.3
K = 10
c = 1.96

def phi(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

def Phi(x):
    x = np.asarray(x, dtype=float)
    erf_vec = np.vectorize(math.erf)
    return 0.5 * (1 + erf_vec(x / np.sqrt(2)))

def F0(x):
    return Phi(x)

def f0(x):
    return phi(x)

def F1(x):
    return Phi(x - delta1)

def f1(x):
    return phi(x - delta1)

def mixF(x):
    return pi0 * F0(x) + (1 - pi0) * F1(x)

def mixf(x):
    return pi0 * f0(x) + (1 - pi0) * f1(x)

# Search-adjusted densities under H0 and H1
def f0K(x):
    return K * f0(x) * (F0(x) ** (K - 1))

def f1K(x):
    numerator = (
        K * (mixF(x) ** (K - 1)) * mixf(x)
        - K * ((pi0 * F0(x)) ** (K - 1)) * pi0 * f0(x)
    )
    denominator = 1 - pi0**K
    return numerator / denominator

alpha = 1 - float(Phi(c))
beta = float(Phi(c - delta1))
pi0K = pi0**K
alpha_K = 1 - (1 - alpha)**K
beta_K = ((pi0 * (1 - alpha) + (1 - pi0) * beta)**K - (pi0 * (1 - alpha))**K) / (1 - pi0**K)

false_mass = pi0K * alpha_K
true_mass = (1 - pi0K) * (1 - beta_K)
fdr = false_mass / (false_mass + true_mass)

x = np.linspace(-2.5, 5.5, 2000)
y0_w = pi0K * f0K(x)
y1_w = (1 - pi0K) * f1K(x)

fig, ax = plt.subplots(figsize=(7.6, 4.8))

ax.plot(
    x,
    y0_w,
    linewidth=2,
    label=r'$\pi_{0,K}\times$ search-adjusted $H_0$ density',
)
ax.plot(
    x,
    -y1_w,
    linewidth=2,
    label=r'$(1-\pi_{0,K})\times$ search-adjusted $H_1$ density (inverted)',
)

mask = x >= c
ax.fill_between(
    x[mask],
    0,
    y0_w[mask],
    alpha=0.25,
    label=r'Blue area = $\pi_{0,K}\,\alpha_K$',
)
ax.fill_between(
    x[mask],
    0,
    -y1_w[mask],
    alpha=0.20,
    label=r'Orange area = $(1-\pi_{0,K})(1-\beta_K)$',
)

ax.axvline(c, linestyle='--', linewidth=2)
ax.axhline(0, linewidth=1)

ylim_top = y0_w.max() * 1.12
ylim_bottom = -y1_w.max() * 1.12
ax.set_ylim(ylim_bottom, ylim_top)
ax.set_xlim(x.min(), x.max())

ax.text(c + 0.05, ylim_top * 0.95, rf'$c={c:.2f}$', rotation=90, va='top')

ax.set_title(
    'Case A: Weighted search-adjusted null and alternative tails\n'
    + rf'$\pi_0={pi0:.2f},\ \pi_{{0,K}}={pi0K:.3f},\ K={K},\ '\
      rf'\alpha_K={alpha_K:.3f},\ 1-\beta_K={1-beta_K:.3f},\ \mathrm{{FDR}}\approx{fdr:.3f}$'
)
ax.set_xlabel('Reported Sharpe ratio', fontsize=12)
ax.set_ylabel('Weighted density', fontsize=12)

txt = (
    'Blue area = $\\pi_{0,K}\\,\\alpha_K$ = ' + f'{false_mass:.3f}' + '\n'
    + 'Orange area = $(1-\\pi_{0,K})(1-\\beta_K)$ = ' + f'{true_mass:.3f}' + '\n'
    + '$\\mathrm{FDR} = \\dfrac{\\mathrm{blue}}{\\mathrm{blue}+\\mathrm{orange}} = '
    + f'{fdr:.3f}$'
)
ax.text(
    0.03,
    0.945,
    txt,
    transform=ax.transAxes,
    ha='left',
    va='top',
    fontsize=9.5,
    bbox=dict(boxstyle='round,pad=1', facecolor='white', alpha=0.9),
)

ax.legend(frameon=False, loc='lower right')
plt.tight_layout()

out_path = 'Figure_2.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close(fig)
