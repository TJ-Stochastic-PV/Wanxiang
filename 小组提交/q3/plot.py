"""Recreate the case study figure from saved point predictions."""
import pandas as pd
import matplotlib.pyplot as plt

points = pd.read_csv('results/predictions.csv.gz', parse_dates=['time'])
case = points[(points.site == 'C') & (points.time.dt.strftime('%Y-%m-%d') == '2025-09-02')]
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC']
fig, ax = plt.subplots(figsize=(10, 3.3), layout='constrained')
hours = case.time.dt.hour + case.time.dt.minute / 60
for name, label, color in [('actual', '实测', '#132d47'), ('previous', '旧版相似日', '#8199b4'),
                           ('no_history', '去掉历史', '#cf773d'), ('full', '完整模型', '#00766e')]:
    ax.plot(hours, case[name], label=label, color=color, lw=2.1)
ax.set(xlim=(5, 19), ylim=(0, 20), xticks=range(5, 20, 2), xlabel='本地时间（时）', ylabel='功率（MW）')
ax.legend(ncol=4, frameon=False, loc='upper center')
ax.grid(axis='y', alpha=0.22)
ax.spines[['top', 'right']].set_visible(False)
fig.savefig('results/case.png', dpi=180)
