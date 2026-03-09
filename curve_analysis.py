import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# ── Load data ──────────────────────────────────────────────────────────────────
raw = pd.read_csv('NEUSCI301_Lab_3_Ramp_Cleaned__1_.csv', header=None)

# Columns E, F, G are at index 4, 5, 6 (0-indexed)
df = raw.iloc[:, [4, 5, 6]].copy()
df.columns = ['page', 'voltage', 'current']

# Drop header rows and any rows where page is not a number
df = df[pd.to_numeric(df['page'], errors='coerce').notna()]
df = df.astype({'page': int, 'voltage': float, 'current': float})
df = df.reset_index(drop=True)

print(f"Loaded {len(df)} rows")
print(df.groupby('page').size().to_string())

# ── Cell grouping ──────────────────────────────────────────────────────────────
cell_map = {
    'Cell 1': [1, 2, 3, 4, 5],
    'Cell 2': [11, 12, 13, 14, 15],
}
colors = {'Cell 1': '#7BB8E8', 'Cell 2': '#E88080'}

# ── Average trials within each cell ───────────────────────────────────────────
def average_trials(pages, df):
    trials = [df[df['page'] == p].reset_index(drop=True) for p in pages]
    trials = [t for t in trials if len(t) > 0]
    min_len = min(len(t) for t in trials)
    trials = [t.iloc[:min_len] for t in trials]
    avg = pd.DataFrame({
        'current': np.mean([t['current'].values for t in trials], axis=0),
        'voltage': np.mean([t['voltage'].values for t in trials], axis=0),
    })
    return avg

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

results = {}

for ax, (cell_name, pages) in zip(axes, cell_map.items()):
    color = colors[cell_name]
    avg = average_trials(pages, df)
    threshold_currents = {'Cell 1': 0.5, 'Cell 2': 10.5}
    thresh = threshold_currents[cell_name]
    avg['supra'] = avg['current'] > thresh

    sub   = avg[~avg['supra']]
    supra = avg[avg['supra']]

    # Linear fit on subthreshold region only
    slope, intercept, r, p, se = stats.linregress(sub['current'], sub['voltage'])
    resistance_MOhm = slope  # mV/nA = MΩ
    results[cell_name] = {'R_MOhm': resistance_MOhm, 'r2': r**2}

    # Extend fit line across full x range for visual continuity through origin
    x_max = max(abs(avg['current'].min()), abs(avg['current'].max())) * 1.15
    x_fit = np.linspace(-x_max, x_max, 300)
    y_fit = slope * x_fit + intercept

    # Scatter plots
    ax.scatter(sub['current'], sub['voltage'],
               color=color, s=55, zorder=3, label='Subthreshold')
    ax.scatter(supra['current'], supra['voltage'],
               color=color, s=55, marker='^', alpha=0.55, zorder=3,
               label='Suprathreshold (AP)')

    # Fit line extended across all four quadrants
    ax.plot(x_fit, y_fit, color='black', linewidth=1.5, linestyle='--',
            label=f'R = {resistance_MOhm:.1f} MΩ  ($R^2$={r**2:.3f})')

    # Bold axes through origin
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axvline(0, color='black', linewidth=0.8)

    # Symmetric axis limits to show all four quadrants
    y_max = max(abs(avg['voltage'].min()), abs(avg['voltage'].max())) * 1.2
    ax.set_xlim(-x_max, x_max)
    ax.set_ylim(-y_max, y_max)

    ax.set_title(cell_name, fontsize=12, fontweight='bold')
    ax.set_xlabel('Injected Current (nA)', fontsize=14)
    ax.set_ylabel('Voltage Deflection (mV)', fontsize=14)
    ax.legend(fontsize=13, framealpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_position(('axes', 0))
    ax.spines['bottom'].set_position(('axes', 0))
    ax.axhline(0, color='black', linewidth=0.6, zorder=0)
    ax.axvline(0, color='black', linewidth=0.6, zorder=0)
    ax.grid(False)

plt.tight_layout()
plt.savefig('vi_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved vi_curves.png")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n── Membrane Resistance Summary ──")
for cell, vals in results.items():
    print(f"{cell}: R = {vals['R_MOhm']:.1f} MΩ  (R² = {vals['r2']:.3f})")
print("\nSquid giant axon reference: R ≈ 1–10 MΩ")