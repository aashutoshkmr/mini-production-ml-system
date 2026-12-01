"""Shared feature contract and leak-resistant customer partitioning."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

NUM = ['call_failure', 'subscription_length', 'seconds_of_use', 'frequency_of_use',
       'frequency_of_sms', 'distinct_called_numbers']
CAT = ['complains', 'charge_amount', 'age_group', 'tariff_plan']
FEATURES = NUM + CAT
TARGET = 'churn'
ID = 'record_id'
SEED = 42
# Age is redundant with age_group; status and derived customer_value are omitted
# conservatively because their exact operational availability/formula is uncertain.

def normalize_columns(df):
    df = df.copy()
    df.columns = ['_'.join(str(c).strip().lower().split()) for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names')
    return df


def validate_features(df):
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    x = df[FEATURES].copy()
    for col in FEATURES:
        x[col] = pd.to_numeric(x[col], errors='raise').astype(float)
        observed = x[col].dropna().to_numpy()
        if not np.isfinite(observed).all() or (observed < 0).any():
            raise ValueError(f'{col}: non-finite or negative value')
        if not np.equal(observed, np.floor(observed)).all():
            raise ValueError(f'{col}: expected integer-valued data')
    for col, allowed in {"complains": {0,1}, "age_group": {1,2,3,4,5}, "tariff_plan": {1,2}}.items():
        if not set(x[col].dropna().unique()).issubset(allowed):
            raise ValueError(f"{col}: invalid category code")
    # Charge amount is ordinal and nonnegative; verify its maximum against the raw file.
    # A valid code absent during training is handled by the fitted encoder.
    return x


def preprocess():
    return ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), NUM),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore'))]), CAT),
    ])


def split_data(path):
    raw = normalize_columns(pd.read_csv(path))
    x = validate_features(raw)
    y = pd.to_numeric(raw[TARGET], errors='raise')
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError('Target must contain both binary classes, no missing labels')
    # Stable row ID is for output traceability, never a predictor.
    ids = pd.Series(np.arange(1, len(raw)+1), name=ID, index=raw.index)
    groups = pd.util.hash_pandas_object(x, index=False)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    remaining, test = next(outer.split(x, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    tr, va = next(inner.split(x.iloc[remaining], y.iloc[remaining], groups.iloc[remaining]))
    train, val = remaining[tr], remaining[va]
    indices = {'train': train, 'validation': val, 'test': test}
    for a,b in [('train','validation'), ('train','test'), ('validation','test')]:
        assert not set(groups.iloc[indices[a]]) & set(groups.iloc[indices[b]])
    for name, idx in indices.items():
        if y.iloc[idx].nunique() != 2:
            raise ValueError(f'{name} partition lacks one class')
    frames = {k: pd.concat([ids.iloc[v], x.iloc[v], y.iloc[v].rename(TARGET)], axis=1)
              for k,v in indices.items()}
    audit = {'rows': len(raw), 'raw_columns': list(raw.columns),
             'missing_by_feature': x.isna().sum().to_dict(),
             'identical_feature_rows_beyond_first': int(x.duplicated().sum()),
             'partitions': {k: {'rows': len(v), 'positive': int(v[TARGET].sum()),
                                 'positive_rate': float(v[TARGET].mean())} for k,v in frames.items()}}
    return frames, audit


def prepare(path, out):
    frames, audit = split_data(path)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(out / f'{name}.csv', index=False)
    frames['test'].drop(columns=TARGET).to_csv(out/'unseen.csv', index=False)
    return audit
