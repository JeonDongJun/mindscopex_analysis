import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
base=root/'results/ct_or_sae_followup_20261114/report'
rows={r['condition']:r for r in csv.DictReader((base/'policies.csv').open(encoding='utf-8-sig'))}
keys=['SAE_natural','raw_matched_norm','SAE_negative','random_direction_1114','random_direction_2114','random_direction_3114']
labels=['SAE\n16 features','Residual\nmatched norm','Negative\nSAE','Random\n1114','Random\n2114','Random\n3114']
values=[int(rows[k]['corrected_and_control_kept']) for k in keys]
fig,ax=plt.subplots(figsize=(8.4,4.7))
ax.bar(range(len(keys)),values,color=['#1b8c7a','#546e7a','#a46a6a','#aab5bc','#aab5bc','#aab5bc'])
for index,value in enumerate(values):
    ax.text(index,value+.13,f'{value}/6',ha='center',fontsize=11)
ax.set_ylim(0,6.4)
ax.set_yticks(range(7))
ax.set_xticks(range(len(keys)),labels)
ax.set_ylabel('Trap corrected + paired control retained')
ax.set_title('27B: fixed SAE decoder steering at natural coefficient doses\nTwo task families, six previously exposed evaluation worlds',fontsize=11)
ax.grid(axis='y',alpha=.2)
ax.set_axisbelow(True)
fig.text(.5,.025,'C/previously correct CF damage: 0 for positive SAE and matched residual; negative SAE damages 6/6 C.\nExploratory small cohort; this is the older CT-OR dataset, not the new Clear bank.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.10,1,1))
fig.savefig(base/'SAE_natural_steering.png',dpi=180)
plt.close(fig)
print(base/'SAE_natural_steering.png')
