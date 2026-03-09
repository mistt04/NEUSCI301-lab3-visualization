import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import StringIO

# ── Cell 1 data (pages 6-10) ───────────────────────────────────────────────────
cell1_raw = """page	events
6	0.0
6	10.0
6	6.0
6	2.0
6	2.0
6	1.0
6	1.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
6	0.0
7	0.0
7	7.0
7	3.0
7	0.0
7	0.0
7	0.0
7	0.0
7	1.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
7	0.0
8	0.0
8	7.0
8	1.0
8	1.0
8	0.0
8	1.0
8	0.0
8	0.0
8	0.0
8	1.0
8	0.0
8	0.0
8	0.0
8	0.0
8	0.0
8	0.0
8	0.0
8	0.0
8	0.0
8	0.0
9	0.0
9	6.0
9	3.0
9	0.0
9	0.0
9	0.0
9	0.0
9	1.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
9	0.0
10	0.0
10	6.0
10	4.0
10	0.0
10	0.0
10	0.0
10	3.0
10	0.0
10	0.0
10	2.0
10	0.0
10	0.0
10	0.0
10	0.0
10	0.0
10	0.0
10	0.0
10	0.0
10	0.0
10	0.0"""

# ── Cell 2 data (pages 16-20) ──────────────────────────────────────────────────
cell2_raw = """page	events
16	0.0
16	1.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
16	0.0
17	0.0
17	1.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
17	0.0
18	0.0
18	1.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
18	0.0
19	0.0
19	1.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
19	0.0
20	0.0
20	1.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0
20	0.0"""

# ── Helper: parse and average trials ──────────────────────────────────────────
def parse_and_average(raw_str):
    df = pd.read_csv(StringIO(raw_str), sep='\t')
    pages = sorted(df['page'].unique())
    trials = np.array([df[df['page'] == p]['events'].values for p in pages])
    mean = trials.mean(axis=0)
    sem  = trials.std(axis=0) / np.sqrt(len(trials))
    return mean, sem


mean1, sem1 = parse_and_average(cell1_raw)
mean2, sem2 = parse_and_average(cell2_raw)

# Stimulus window: seconds 1-10, rebased to 0
stim_start, stim_end = 1, 11
time = np.arange(stim_end - stim_start)

mean1_plot = mean1[stim_start:stim_end]
sem1_plot  = sem1[stim_start:stim_end]
mean2_plot = mean2[stim_start:stim_end]
sem2_plot  = sem2[stim_start:stim_end]

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 5))

ax.plot(time, mean1_plot, color='#7BB8E8', linewidth=2.5,
        marker='o', markersize=6, label='Cell 1 (mean)')
ax.fill_between(time, mean1_plot - sem1_plot, mean1_plot + sem1_plot,
                color='#7BB8E8', alpha=0.25, label='Cell 1 ±SEM')
ax.plot(time, mean2_plot, color='#E88080', linewidth=2.5,
        marker='o', markersize=6, label='Cell 2 (mean)')
ax.fill_between(time, mean2_plot - sem2_plot, mean2_plot + sem2_plot,
                color='#E88080', alpha=0.25, label='Cell 2 ±SEM')

ax.set_xlabel('Time from Stimulus Onset (s)', fontsize=18)
ax.set_ylabel('Firing Rate (APs / s)', fontsize=18)

ax.set_xlim(-0.3, time[-1] + 0.3)
ax.set_ylim(0, 8)
ax.tick_params(axis='both', labelsize=16)
ax.legend(fontsize=17)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(False)

plt.tight_layout()
plt.savefig('adaptation_both_cells.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved adaptation_both_cells.png")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n── Adaptation Summary ──")
for name, mean in [('Cell 1', mean1_plot), ('Cell 2', mean2_plot)]:
    print(f"{name}: peak = {mean.max():.1f} APs/s, "
          f"final = {mean[-1]:.1f} APs/s, "
          f"adaptation ratio = {mean[-1]/mean.max():.2f}")
    
print("\n── SEM Values ──")
print(f"Cell 1: peak SEM = {sem1_plot[0]:.2f}, final SEM = {sem1_plot[-1]:.2f}")
print(f"Cell 2: peak SEM = {sem2_plot[0]:.2f}, final SEM = {sem2_plot[-1]:.2f}")