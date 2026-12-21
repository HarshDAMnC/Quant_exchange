import numpy as np
from sklearn.linear_model import LogisticRegression
from validation import temporal_calibrated_predict


def test_temporal_calibration_returns_valid_probabilities():
    rng=np.random.default_rng(17); X=rng.normal(size=(240,5))
    latent=1.2*X[:,0]-0.7*X[:,1]+rng.normal(scale=0.8,size=240); y=(latent>0).astype(int)
    p,model,info=temporal_calibrated_predict(lambda:LogisticRegression(max_iter=1000),
        X[:200],y[:200],X[200:],calibration_fraction=0.25,min_calibration=20,min_initial_train=30)
    assert len(p)==40 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    assert info["calibrated"] and info["method"]=="Platt scaling"
    assert hasattr(model,"predict_proba")


def test_temporal_calibration_falls_back_for_one_class_tail():
    rng=np.random.default_rng(18); X=rng.normal(size=(160,3)); y=np.array(([0,1]*60)+([0]*40))
    p,_,info=temporal_calibrated_predict(lambda:LogisticRegression(max_iter=1000),
        X,y,X[-5:],calibration_fraction=0.25,min_calibration=20,min_initial_train=30)
    assert len(p)==5 and np.isfinite(p).all()
    assert not info["calibrated"] and info["method"].startswith("identity")


def test_evaluation_rows_do_not_fit_the_calibrator():
    rng=np.random.default_rng(19); X=rng.normal(size=(180,4)); y=(X[:,0]+rng.normal(size=180)>0).astype(int)
    X_eval=rng.normal(size=(12,4))
    p1,_,i1=temporal_calibrated_predict(lambda:LogisticRegression(max_iter=1000),X,y,X_eval)
    changed=X_eval.copy(); changed[:,0]+=100
    p2,_,i2=temporal_calibrated_predict(lambda:LogisticRegression(max_iter=1000),X,y,changed)
    assert i1==i2 and i1["calibrated"] and not np.allclose(p1,p2)
