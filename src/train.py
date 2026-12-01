"""Fit only training data; select operating threshold and model on validation."""
import argparse, json, hashlib
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
from src.data_pipeline import FEATURES, TARGET, SEED, prepare, preprocess

# Illustrative relative business costs; replace with justified stakeholder values.
FP_COST, FN_COST = 1, 5

def cost(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return int(FP_COST*fp + FN_COST*fn)


def choose_threshold(y, p):
    grid = np.linspace(0, 1, 101)
    return float(min(grid, key=lambda t: (cost(y, p>=t), -t)))


def train(raw, data_dir, artifacts):
    data_dir, artifacts = Path(data_dir), Path(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    audit = prepare(raw, data_dir)
    tr, va = [pd.read_csv(data_dir/f'{n}.csv') for n in ('train','validation')]
    models = {'logistic': LogisticRegression(max_iter=1000, random_state=SEED),
              'random_forest': RandomForestClassifier(n_estimators=150, max_depth=8,
                min_samples_leaf=5, class_weight='balanced', random_state=SEED, n_jobs=1)}
    meta = {'seed': SEED, 'features': FEATURES, 'costs': {'fp':FP_COST,'fn':FN_COST},
            'source_sha256': hashlib.sha256(Path(raw).read_bytes()).hexdigest(),
            'audit': audit, 'models': {}}
    for name, model in models.items():
        pipe = Pipeline([('preprocess', preprocess()), ('model', model)])
        pipe.fit(tr[FEATURES], tr[TARGET])
        p = pipe.predict_proba(va[FEATURES])[:,1]
        threshold = choose_threshold(va[TARGET], p)
        meta['models'][name] = {'threshold': threshold,
                                'validation_cost': cost(va[TARGET], p>=threshold)}
        joblib.dump(pipe, artifacts/f'{name}.joblib')
    meta['selected'] = min(models, key=lambda n: meta['models'][n]['validation_cost'])
    (artifacts/'metadata.json').write_text(json.dumps(meta, indent=2))
    return meta

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--input', required=True)
    p.add_argument('--data-dir', default='data/processed'); p.add_argument('--artifacts', default='artifacts')
    a = p.parse_args(); print(json.dumps(train(a.input,a.data_dir,a.artifacts),indent=2))
