from pathlib import Path
import json
import nbformat as nbf

root = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
cells = []
cells.append(nbf.v4.new_markdown_cell("""# Authoritarianism reproduction report

This notebook summarizes the completed GPU inference runs for the Maerz–Schneider (M&S) and IAC corpora. It compares reproduced classification and EDI metrics with the proposal/paper targets and provides diagnostic visualizations.

The IAC classification analysis excludes documents with missing reference labels; continuous EDI analysis uses available country-year reference values."""))
cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()
if not (ROOT / 'results').exists():
    ROOT = Path('..').resolve()
RESULTS = {
    'M&S': ROOT / 'results/reproduction_corrected',
    'IAC': ROOT / 'results/reproduction_final',
}
sns.set_theme(style='whitegrid')

def load(corpus, name):
    return pd.read_parquet(RESULTS[corpus] / f'{name}.parquet')

def metric(corpus, name):
    return json.loads((RESULTS[corpus] / f'{name}.json').read_text())

for corpus in RESULTS:
    print(corpus, 'documents:', len(load(corpus, 'ms_documents' if corpus == 'M&S' else 'iac_documents')))
"""))
cells.append(nbf.v4.new_markdown_cell("## Reproduction metrics"))
cells.append(nbf.v4.new_code_cell("""targets = pd.DataFrame([
    {'corpus':'M&S','accuracy_target':0.925,'macro_f1_target':0.941,'precision_target':0.933,'recall_target':0.949},
    {'corpus':'IAC','accuracy_target':None,'macro_f1_target':None,'precision_target':None,'recall_target':None},
])
rows = []
for corpus, key in [('M&S','ms'),('IAC','iac')]:
    m = metric(corpus, f'{key}_classification_metrics')
    e = metric(corpus, f'{key}_edi_metrics')
    rows.append({'corpus':corpus, **{k:m[k] for k in ['accuracy','macro_f1','precision','recall']}, 'edi_spearman':e['spearman_rho'], 'edi_n':int(e['n'])})
summary = pd.DataFrame(rows).merge(targets, on='corpus', how='left')
summary"""))
cells.append(nbf.v4.new_markdown_cell("## Confusion matrices"))
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (corpus, key) in zip(axes, [('M&S','ms'),('IAC','iac')]):
    cm = metric(corpus, f'{key}_classification_metrics')['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['democratic','authoritarian'], yticklabels=['democratic','authoritarian'])
    ax.set_title(f'{corpus} confusion matrix')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Observed')
plt.tight_layout()
plt.show()"""))
cells.append(nbf.v4.new_markdown_cell("## EDI validation"))
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (corpus, key) in zip(axes, [('M&S','ms'),('IAC','iac')]):
    df = pd.read_parquet(RESULTS[corpus] / f'{key}_country_year.parquet').dropna(subset=['observed_edi','predicted_edi'])
    sns.regplot(data=df, x='predicted_edi', y='observed_edi', scatter_kws={'alpha':0.35,'s':18}, line_kws={'color':'black'}, ax=ax)
    ax.axhline(.5, color='grey', ls='--', lw=1); ax.axvline(.5, color='grey', ls='--', lw=1)
    rho = metric(corpus, f'{key}_edi_metrics')['spearman_rho']
    ax.set_title(f'{corpus}: country-year EDI (rho={rho:.3f})')
    ax.set_xlim(0,1); ax.set_ylim(0,1)
plt.tight_layout()
plt.show()"""))
cells.append(nbf.v4.new_markdown_cell("## M&S leader-level errors"))
cells.append(nbf.v4.new_code_cell("""errors = metric('M&S', 'ms_leader_misclassification')['by_leader']
err = pd.DataFrame(errors)
if len(err):
    top = err.sort_values('count', ascending=False).head(15).copy()
    top['leader_error'] = top['speaker'] + ' — ' + top['error_type'].str.replace('_',' ')
    sns.barplot(data=top, y='leader_error', x='count', hue='error_type', dodge=False, legend=False)
    plt.title('Largest M&S leader-level misclassification counts')
    plt.tight_layout(); plt.show()
else:
    print('No leader-level error table available.')
"""))
cells.append(nbf.v4.new_markdown_cell("""## Interpretation

The completed M&S run is close to the proposal accuracy target and reproduces a strong positive EDI relationship, while its macro-F1/precision/recall and exact confusion counts differ from the paper's reported table. The IAC run provides a full independent validation corpus; its metrics should be reported as this implementation's reproduction, not silently substituted for the paper's M&S targets."""))
nb["cells"] = cells
out = root / 'notebooks/reproduction_report.ipynb'
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
