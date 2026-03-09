import numpy as np
import matplotlib.pyplot as plt

# ── Measured values ────────────────────────────────────────────────────────────
# From V-I curve slope and 63% tau method
data = {
    'Cell 1': {'R': 8.9,   'tau': 15.76, 'C': 1.77},
    'Cell 2': {'R': 7.6,   'tau': 0.45,  'C': 0.059},
}

labels    = ['Cell 1', 'Cell 2']
colors    = ['#7BB8E8', '#E88080']
params    = ['R',       'tau',              'C']
titles    = ['Membrane Resistance', 'Time Constant (τ)', 'Capacitance']
units     = ['MΩ',     'ms',               'nF']

fig, axes = plt.subplots(1, 3, figsize=(11, 5))


x = np.arange(len(labels))
bar_width = 0.45

for ax, param, title, unit in zip(axes, params, titles, units):
    values = [data[cell][param] for cell in labels]

    bars = ax.bar(x, values, width=bar_width, color=colors, edgecolor='black',
                  linewidth=0.8, zorder=3)

    # Value labels on top of each bar
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.03,
                f'{val:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylabel(unit, fontsize=14)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(values) * 1.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)

plt.tight_layout()
plt.savefig('membrane_properties.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved membrane_properties.png")