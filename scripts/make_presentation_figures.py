from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

root = Path(__file__).resolve().parents[1]
out = root / 'presentation' / 'figures'
out.mkdir(parents=True, exist_ok=True)
navy, terracotta, sage, sand = '#18324B', '#C15B4A', '#6F8F78', '#E9E2D0'
sns.set_theme(style='whitegrid', font='DejaVu Sans')
plt.rcParams.update({'axes.titleweight':'bold','axes.titlesize':13,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10})

def metrics(folder, key):
    return json.loads((root / folder / f'{key}_classification_metrics.json').read_text())

ms = metrics('results/reproduction_corrected','ms')
iac = metrics('results/reproduction_final','iac')
names = ['Accuracy','Macro-F1','Precision','Recall']
original = [0.925,0.941,0.933,0.949]
repro = [ms[k] for k in ['accuracy','macro_f1','precision','recall']]
x = range(len(names)); width=.36
fig, ax = plt.subplots(figsize=(8.2,3.8))
ax.bar([i-width/2 for i in x], original, width, label='Paper target', color=sand, edgecolor=navy, linewidth=.8)
ax.bar([i+width/2 for i in x], repro, width, label='Reproduction', color=terracotta)
ax.set_ylim(.8,1.0); ax.set_xticks(list(x), names); ax.set_ylabel('Score'); ax.set_title('M&S classification: paper target and reproduction')
ax.legend(frameon=False, ncols=2, loc='lower left'); sns.despine(ax=ax); fig.tight_layout(); fig.savefig(out/'metrics_comparison.pdf', bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(7.4,3.3))
for ax, title, matrix in [(axes[0],'M&S',ms['confusion_matrix']),(axes[1],'IAC',iac['confusion_matrix'])]:
    sns.heatmap(matrix, annot=True, fmt='d', cmap=sns.light_palette(navy, as_cmap=True), cbar=False, square=True, ax=ax, linewidths=1, linecolor='white', annot_kws={'fontsize':13})
    ax.set_title(title); ax.set_xlabel('Predicted'); ax.set_ylabel('Observed')
    ax.set_xticklabels(['Dem.','Auth.']); ax.set_yticklabels(['Dem.','Auth.'], rotation=0)
fig.suptitle('Classification errors by corpus', color=navy, weight='bold', y=1.02); fig.tight_layout(); fig.savefig(out/'confusion_matrices.pdf', bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(8.2,3.6))
for ax, corpus, key, color in [(axes[0],'M&S','ms',terracotta),(axes[1],'IAC','iac',sage)]:
    df = pd.read_parquet(root / ('results/reproduction_corrected' if key=='ms' else 'results/reproduction_final') / f'{key}_country_year.parquet').dropna(subset=['observed_edi','predicted_edi'])
    sns.regplot(data=df,x='predicted_edi',y='observed_edi',scatter_kws={'alpha':.35,'s':16,'color':color},line_kws={'color':navy,'lw':1.5},ax=ax)
    rho=json.loads((root / ('results/reproduction_corrected' if key=='ms' else 'results/reproduction_final') / f'{key}_edi_metrics.json').read_text())['spearman_rho']
    ax.set_title(f'{corpus}  |  Spearman $\\rho$ = {rho:.3f}'); ax.set_xlabel('Predicted EDI'); ax.set_ylabel('Observed EDI'); ax.set_xlim(0,1); ax.set_ylim(0,1)
fig.suptitle('Country-year validation', color=navy, weight='bold', y=1.02); fig.tight_layout(); fig.savefig(out/'edi_validation.pdf', bbox_inches='tight'); plt.close(fig)

leaders = pd.DataFrame({'Leader':['Angela Merkel','Emmanuel Macron','Viktor Orbán','Edi Rama','Vladimir Putin','Ali Khamenei'],
                        'Mean score':[.834189,.762878,.634571,.524336,.433602,.243703]})
fig, ax = plt.subplots(figsize=(7.8,3.4))
colors=[sage,sage,terracotta,terracotta,terracotta,terracotta]
bars=ax.barh(leaders['Leader'],leaders['Mean score'],color=colors)
ax.axvline(.5,color=navy,ls='--',lw=1.2); ax.text(.505,5.35,'0.5 threshold',color=navy,fontsize=9)
ax.set_xlim(0,1); ax.set_xlabel('Mean predicted discourse score'); ax.set_title('Average predicted score by leader/context',color=navy,weight='bold')
for bar,val in zip(bars,leaders['Mean score']): ax.text(val+.02,bar.get_y()+bar.get_height()/2,f'{val:.3f}',va='center',fontsize=9)
sns.despine(ax=ax); fig.tight_layout(); fig.savefig(out/'leader_scores.pdf',bbox_inches='tight'); plt.close(fig)
