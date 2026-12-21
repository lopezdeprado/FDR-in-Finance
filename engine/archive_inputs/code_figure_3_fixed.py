import numpy as np
import math
import matplotlib.pyplot as plt

plt.rcParams['mathtext.fontset'] = 'dejavusans'

# Case B parameters for Section 4.4.2
pi0 = 0.15
delta1 = 0.3
K = 1
c = 1.96

def phi(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

def Phi(x):
    x = np.asarray(x, dtype=float)
    erf_vec = np.vectorize(math.erf)
    return 0.5 * (1 + erf_vec(x / np.sqrt(2)))

def f0(x):
    return phi(x)

def f1(x):
    return phi(x - delta1)

alpha = 1 - float(Phi(c))
beta = float(Phi(c - delta1))

false_mass = pi0 * alpha
true_mass = (1 - pi0) * (1 - beta)
fdr = false_mass / (false_mass + true_mass)

x = np.linspace(-2.5, 5.5, 2000)
y0_w = pi0 * f0(x)
y1_w = (1 - pi0) * f1(x)

fig, ax = plt.subplots(figsize=(7.6, 4.8))

ax.plot(
    x,
    y0_w,
    linewidth=2,
    label=r'$\pi_0^{\prime}\times$ $H_0$ density',
)
ax.plot(
    x,
    -y1_w,
    linewidth=2,
    label=r'$(1-\pi_0^{\prime})\times$ $H_1$ density (inverted)',
)

mask = x >= c
ax.fill_between(
    x[mask],
    0,
    y0_w[mask],
    alpha=0.25,
    label=r'Blue area = $\pi_0^{\prime}\,\alpha^{\prime}$',
)
ax.fill_between(
    x[mask],
    0,
    -y1_w[mask],
    alpha=0.20,
    label=r'Orange area = $(1-\pi_0^{\prime})(1-\beta^{\prime})$',
)

ax.axvline(c, linestyle='--', linewidth=2)
ax.axhline(0, linewidth=1)

ax.set_ylim(-0.405, 0.085)
ax.set_xlim(x.min(), x.max())

ymin, ymax = ax.get_ylim()
ax.text(c + 0.05, ymin + 0.01, rf'$c={c:.2f}$', rotation=90, va='bottom')

ax.set_title(
    'Case B: Weighted null and alternative tails under no search\n'
    + rf'$\pi_0^{{\prime}}={pi0:.2f},\ 1-\pi_0^{{\prime}}={1-pi0:.2f},\ K^{{\prime}}={K},\ '
      rf'\alpha^{{\prime}}={alpha:.3f},\ 1-\beta^{{\prime}}={1-beta:.3f},\ \mathrm{{FDR}}\approx{fdr:.3f}$'
)
ax.set_xlabel('Reported Sharpe ratio', fontsize=12)
ax.set_ylabel('Weighted density', fontsize=12)

txt = (
    'Blue area = $\\pi_0^{\\prime}\\,\\alpha^{\\prime}$ = ' + f'{false_mass:.3f}' + '\n'
    + 'Orange area = $(1-\\pi_0^{\\prime})(1-\\beta^{\\prime})$ = ' + f'{true_mass:.3f}' + '\n'
    + '$\\mathrm{FDR} = \\dfrac{\\mathrm{blue}}{\\mathrm{blue}+\\mathrm{orange}} = '
    + f'{fdr:.3f}$'
)
ax.text(
    0.95,
    0.54,
    txt,
    transform=ax.transAxes,
    ha='right',
    va='center',
    fontsize=9.5,
    bbox=dict(boxstyle='round,pad=1.', facecolor='white', alpha=0.95),
)

ax.legend(frameon=False, loc='lower right')
plt.tight_layout()

out_path = 'Figure_3.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close(fig)
