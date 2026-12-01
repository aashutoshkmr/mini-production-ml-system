"""Batch scoring: no model fitting; explicit CLI error contracts."""
import argparse, json, logging, os, sys, tempfile
from pathlib import Path
import joblib, numpy as np, pandas as pd
from src.data_pipeline import FEATURES, ID, normalize_columns, validate_features

LOG=logging.getLogger(__name__)

def load_bundle(artifacts):
    artifacts=Path(artifacts); meta=json.loads((artifacts/'metadata.json').read_text())
    if meta['features'] != FEATURES: raise ValueError('Artifact feature contract mismatch')
    name=meta['selected']; return joblib.load(artifacts/f'{name}.joblib'), meta['models'][name]['threshold'], name


def score(df, bundle):
    df=normalize_columns(df)
    if set(df.columns) != set(FEATURES+[ID]): raise ValueError('Input must contain exactly record_id and model feature columns')
    if df.empty or df[ID].isna().any() or df[ID].duplicated().any(): raise ValueError('Nonempty batch with unique, nonmissing IDs required')
    x=validate_features(df); pipe, threshold, name=bundle
    p=pipe.predict_proba(x)[:,1]
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise RuntimeError('Invalid scores')
    return pd.DataFrame({ID:df[ID], 'churn_score':p, 'churn_prediction':(p>=threshold).astype(int), 'model':name})


def run(input_path, output_path, artifacts):
    try:
        df=pd.read_csv(input_path,dtype={ID:'string'})
        df=normalize_columns(df)
        # Check input separately so malformed input is distinguishable from model failure.
        if set(df.columns)!=set(FEATURES+[ID]) or df.empty or df[ID].isna().any() or df[ID].duplicated().any():
            raise ValueError('Invalid batch schema or IDs')
        validate_features(df)
    except (ValueError,OSError) as exc:
        LOG.error('Input rejected: %s',exc); return 2
    tmp=None
    try:
        output=Path(output_path)
        if output.resolve()==Path(input_path).resolve(): raise ValueError('Output must differ from input')
        out=score(df,load_bundle(artifacts)); output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent,delete=False,suffix='.csv') as f: tmp=Path(f.name)
        out.to_csv(tmp,index=False); os.replace(tmp,output)
        LOG.info('Scored %d records; output=%s',len(out),output); return 0
    except Exception as exc:
        LOG.error('Scoring/output failed (%s); no new predictions published',type(exc).__name__); return 3
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--artifacts',default='artifacts'); a=p.parse_args(); sys.exit(run(a.input,a.output,a.artifacts))
