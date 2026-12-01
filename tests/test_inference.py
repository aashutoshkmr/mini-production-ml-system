"""Synthetic fixtures are strictly for software tests, not model evidence."""
import numpy as np, pandas as pd, pytest
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from src.data_pipeline import FEATURES, ID, preprocess, validate_features, split_data
from serving.predict_batch import score, run

@pytest.fixture
def fixture():
    rng=np.random.default_rng(42)
    x=pd.DataFrame({c:rng.integers(1,5,100) for c in FEATURES}); x['seconds_of_use']=np.arange(100)*10
    x['complains']=rng.integers(0,2,100); x['tariff_plan']=1
    x[ID]=[f'r{i}' for i in range(100)]; y=np.array([0,1]*50)
    pipe=Pipeline([('preprocess',preprocess()),('model',LogisticRegression(max_iter=1000))]); pipe.fit(x[FEATURES],y)
    return x,(pipe,0.5,'fixture')

def test_batch_parity(fixture):
    x,b=fixture; out=score(x,b); np.testing.assert_allclose(out.churn_score,b[0].predict_proba(x[FEATURES])[:,1]); assert list(out[ID])==list(x[ID])

@pytest.mark.parametrize('column,value',[('seconds_of_use',np.nan),('tariff_plan',2),('frequency_of_sms',1000000)])
def test_valid_edge_cases(fixture,column,value):
    x,b=fixture; x.loc[0,column]=value; assert np.isfinite(score(x,b).churn_score).all()

@pytest.mark.parametrize('column,value',[('seconds_of_use',-1),('frequency_of_sms',np.inf),('tariff_plan','bad'),('tariff_plan',99)])
def test_invalid_values(fixture,column,value):
    x,b=fixture; x[column]=x[column].astype(object); x.loc[0,column]=value
    with pytest.raises(ValueError): score(x,b)

def test_missing_column(fixture):
    x,b=fixture
    with pytest.raises(ValueError): score(x.drop(columns=FEATURES[0]),b)

def test_duplicate_ids(fixture):
    x,b=fixture; x.loc[1,ID]=x.loc[0,ID]
    with pytest.raises(ValueError): score(x,b)

def test_artifact_failure(fixture,tmp_path):
    x,_=fixture; inp=tmp_path/'in.csv'; out=tmp_path/'out.csv'; x.to_csv(inp,index=False)
    assert run(inp,out,tmp_path/'missing')==3; assert not out.exists()

def test_bad_csv(fixture,tmp_path):
    x,_=fixture; inp=tmp_path/'in.csv'; out=tmp_path/'out.csv'; x.drop(columns=FEATURES[0]).to_csv(inp,index=False)
    assert run(inp,out,tmp_path)==2; assert not out.exists()

def test_split_disjoint(fixture,tmp_path):
    x,_=fixture; x['churn']=[0,1]*50; path=tmp_path/'raw.csv'; x.drop(columns=ID).to_csv(path,index=False)
    parts,audit=split_data(path); assert sum(map(len,parts.values()))==100
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not set(parts[a][ID]) & set(parts[b][ID])

def test_training_evaluation_serving_roundtrip(fixture,tmp_path):
    from src.train import train
    from src.evaluate import evaluate
    x,_=fixture; x['churn']=[0,1]*50
    raw=tmp_path/'raw.csv'; x.drop(columns=ID).to_csv(raw,index=False)
    data=tmp_path/'processed'; artifacts=tmp_path/'artifacts'
    meta=train(raw,data,artifacts)
    metrics=evaluate(data,artifacts)
    assert set(metrics)=={'logistic','random_forest'}
    assert run(data/'unseen.csv',tmp_path/'predictions.csv',artifacts)==0
    assert len(pd.read_csv(tmp_path/'predictions.csv'))==meta['audit']['partitions']['test']['rows']
