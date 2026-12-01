"""Evaluate both locked models once on the held-out test partition."""
import argparse, json
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, precision_recall_curve,
    confusion_matrix, f1_score, precision_score, recall_score)
from src.data_pipeline import FEATURES, TARGET
from src.train import cost


def evaluate(data_dir, artifacts):
    data_dir, artifacts = Path(data_dir), Path(artifacts)
    meta = json.loads((artifacts/'metadata.json').read_text())
    test = pd.read_csv(data_dir/'test.csv'); y = test[TARGET]
    results = {}; fig, ax = plt.subplots(figsize=(6,4))
    for name, m in meta['models'].items():
        pipe = joblib.load(artifacts/f'{name}.joblib')
        p = pipe.predict_proba(test[FEATURES])[:,1]; pred = p>=m['threshold']
        precision, recall, _ = precision_recall_curve(y,p)
        eligible = recall[precision>=0.5]
        results[name] = {'threshold':m['threshold'], 'pr_auc_ap': float(average_precision_score(y,p)),
          'recall_at_precision_0_5_curve_diagnostic':float(eligible.max()) if len(eligible) else 0.0,
          'precision':float(precision_score(y,pred,zero_division=0)),
          'recall':float(recall_score(y,pred,zero_division=0)),
          'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),
          'confusion_matrix_tn_fp_fn_tp':confusion_matrix(y,pred,labels=[0,1]).ravel().tolist(),
          'relative_business_cost':cost(y,pred)}
        ax.plot(recall,precision,label=f"{name} (AP={results[name]['pr_auc_ap']:.3f})")
    ax.axhline(y.mean(),ls='--',label='Positive prevalence'); ax.set(xlabel='Recall',ylabel='Precision',title='Held-out precision–recall curves'); ax.legend(); fig.tight_layout(); fig.savefig(artifacts/'pr_curve.png',dpi=150); plt.close(fig)
    (artifacts/'evaluation.json').write_text(json.dumps(results,indent=2))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='data/processed'); p.add_argument('--artifacts',default='artifacts'); a=p.parse_args(); print(json.dumps(evaluate(a.data_dir,a.artifacts),indent=2))
