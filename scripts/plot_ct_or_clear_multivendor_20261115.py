import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/ct_or_clear_multivendor_20261115/report'
s=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
rows=s['models'];names={'openai/gpt-6.1-terra':'GPT-6.1 Terra [historical]','openai/gpt-6-luna':'GPT-6 Luna [historical]','deepseek/deepseek-v4-pro-0813':'DeepSeek V4 Pro [historical]','anthropic/claude-opus-5':'Claude Opus 5 [OFF unstable]','anthropic/claude-haiku-5.5':'Claude Haiku 5.5','google/gemini-2.5-flash':'Gemini 2.5 Flash [legacy]','x-ai/grok-4.3':'Grok 4.3','mistralai/mistral-medium-3-5':'Mistral Medium 3.5','qwen/qwen3.8-27b':'Qwen3.8-27B [open-weight]','moonshotai/kimi-k3.1-pro':'Kimi K3.1 Pro','z-ai/glm-5.2':'GLM5.2'}
names['moonshotai/kimi-k3.1-pro']='Kimi K3.1 Pro [MXFP4]'
names['z-ai/glm-5.2']='GLM5.2 [FP8]'
y=np.arange(len(rows));fig,ax=plt.subplots(figsize=(11.7,7.5))
strict=[r['exact_TSP']for r in rows];semantic=[r['semantic_TSP']for r in rows]
colors=['#9da9b2'if r['historical_reference']or r['OFF_stability'].startswith('unstable')else'#287f8d'for r in rows]
ax.barh(y-.15,strict,height=.3,color=colors,label='Frozen exact grade')
ax.barh(y+.15,semantic,height=.3,color='none',edgecolor='#b36832',linewidth=1.5,label='Format/rounding audit')
for i,r in enumerate(rows):ax.text(max(strict[i],semantic[i])+.10,i,f"{strict[i]} / {semantic[i]}   (usable exact {r['exact_usable_answer_pairs']}/96; audit {r['semantic_usable_answer_pairs']}/96)",va='center',fontsize=8)
ax.set_yticks(y,[names[r['model']]for r in rows]);ax.invert_yaxis();ax.set_xlim(0,12.7);ax.set_xticks(range(0,7));ax.set_xlabel('TSP situations among 96 fixed v0 C/T pairs')
ax.set_title('CT-OR Clear: fixed 96-world multi-vendor validation\nEach model received the same original prompts; no adaptive rewrites',fontsize=12)
ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.legend(loc='lower right',fontsize=9)
fig.text(.5,.015,'Exact / semantic counts are shown separately. Opus remains diagnostic because of OFF/output instability.\nGoogle is a legacy OFF-compatible reference. Historical rows reuse 2026-11-14 initial responses.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.075,1,1));fig.savefig(OUT/'CT_OR_Clear_multivendor_TSP.png',dpi=170);plt.close(fig)
families=json.loads((ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json').read_text())['families']
import csv
ff=list(csv.DictReader((OUT/'families.csv').open(encoding='utf-8-sig')))
matrix=np.array([[int(next(r['TSP']for r in ff if r['model']==m['model']and r['family']==f))for m in rows]for f in families])
fig,ax=plt.subplots(figsize=(12.5,6.5));im=ax.imshow(matrix,aspect='auto',cmap='Blues',vmin=0,vmax=max(1,matrix.max()))
ax.set_yticks(range(len(families)),[f.replace('_',' ')for f in families]);ax.set_xticks(range(len(rows)),[names[r['model']].replace(' [','\n[')for r in rows],rotation=45,ha='right',fontsize=8)
for i in range(len(families)):
    for j in range(len(rows)):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white'if matrix[i,j]>matrix.max()*.6 else'black',fontsize=9)
ax.set_title('Strict TSP by task family: eight fixed discovery worlds per family\nCounts are observed situations, not general-population failure rates',fontsize=11)
c=fig.colorbar(im,ax=ax,shrink=.6);c.set_ticks(range(max(1,int(matrix.max()))+1));fig.tight_layout();fig.savefig(OUT/'CT_OR_Clear_multivendor_types.png',dpi=170);plt.close(fig)
print('Saved two figures.')
