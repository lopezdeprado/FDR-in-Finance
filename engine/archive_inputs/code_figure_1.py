"""Figure 1: candidate generation, selection, and the observable cross-section."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif'})
fig, ax = plt.subplots(figsize=(9, 5.7))
ax.set(xlim=(0, 10), ylim=(0, 7.2))
ax.axis('off')

boxes = [(0.3, 4.0), (5.3, 4.0), (0.3, 0.7), (5.3, 0.7)]
for x, y in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 4.4, 2.7,
        boxstyle='round,pad=0.03,rounding_size=0.08',
        facecolor='white', edgecolor='black', linewidth=1.1))

def label(x, y, text, size=11, bold=False):
    ax.text(x, y, text, ha='center', va='center', fontsize=size,
            fontweight='bold' if bold else 'normal', linespacing=1.25)

label(2.5, 6.35, '1. Candidate population', 12, True)
label(2.5, 5.78, 'Prespecified candidate statistic')
label(2.5, 5.20, r'$H_0:\ \widehat{SR}\sim F_0$     $H_1:\ \widehat{SR}\sim F_1$', 12)
label(2.5, 4.55, r'$G=\pi_0F_0+(1-\pi_0)F_1$', 13)

label(7.5, 6.35, '2. Within-study search', 12, True)
label(7.5, 5.78, 'The study evaluates K candidates')
label(7.5, 5.16, r'$\widehat{SR}_1,\;\widehat{SR}_2,\;\ldots,\;\widehat{SR}_K$', 13)
label(7.5, 4.55, 'Exact formulas assume independent\ncandidate statistics and null statuses', 10.8)

label(2.5, 3.05, '3. Reporting rule', 12, True)
label(2.5, 2.48, 'Select the highest Sharpe ratio')
label(2.5, 1.86, r'$X=\Theta[\widehat{SR}_1,\ldots,\widehat{SR}_K]=\max_k\widehat{SR}_k$', 12)
label(2.5, 1.20, 'The selected statistic has CDF '+r'$G(x)^K$', 10.8)

label(7.5, 3.05, '4. Observable cross-section', 12, True)
label(7.5, 2.42, r'$\{X_n\}_{n=1}^{N}$', 14)
label(7.5, 1.78, 'Mixture and reporting assumptions\njointly determine the observable law', 10.8)
label(7.5, 1.07, 'Publication selection is a separate stage', 10.5)

arrow = dict(arrowstyle='->', color='black', linewidth=1.2)
ax.annotate('', xy=(5.25, 5.35), xytext=(4.75, 5.35), arrowprops=arrow)
# The row transition stays in the clear channel between the boxes.
ax.plot([7.5, 7.5, 2.5], [3.95, 3.68, 3.68], color='black', linewidth=1.2)
ax.annotate('', xy=(2.5, 3.43), xytext=(2.5, 3.68), arrowprops=arrow)
ax.annotate('', xy=(5.25, 2.05), xytext=(4.75, 2.05), arrowprops=arrow)
label(5.0, 0.20, 'Identification depends on the null, alternative, and selection restrictions', 11)
fig.savefig('Figure_1.png', dpi=300, bbox_inches='tight')
plt.close(fig)
