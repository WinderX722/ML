"""Numerical checks on deterministic synthetic data; sklearn is a reference only."""
import json
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_ridge import KernelRidge
from kernel_classifier import NystromRBFClassifier, IsotonicCalibrator
from sklearn.metrics import roc_auc_score, f1_score, mean_squared_error
from hotel_project import (LinearRegressionScratch,LogisticRegressionScratch,
 ELMScratch,Preprocessor,metrics)
import pandas as pd
rng=np.random.default_rng(123); X=rng.normal(size=(1200,6)); y=X@np.array([2,-1,.3,0,.5,1])+rng.normal(0,.1,1200)
a=LinearRegressionScratch().fit(X,y); b=LinearRegression().fit(X,y)
assert np.allclose(a.predict(X),b.predict(X),atol=1e-8)
yc=(X[:,0]+.5*X[:,1]+rng.normal(size=1200)>.2).astype(float)
scores=np.round(rng.normal(size=1200),2)
a=IsotonicCalibrator().fit(scores,yc); b=IsotonicRegression(out_of_bounds='clip').fit(scores,yc)
grid=np.linspace(-5,5,2001); iso_error=float(np.max(abs(a.predict(grid)-b.predict(grid))));assert iso_error<1e-12
small=X[:120];target=yc[:120];k=NystromRBFClassifier(landmarks=120).fit(small,target)
K=k.kernel(small,small);row=K.mean(1);Kc=K-row[:,None]-row[None,:]+K.mean()
refk=KernelRidge(alpha=.1,kernel='precomputed').fit(Kc,target-target.mean())
kernel_error=float(np.max(abs(k.predict(small)-(refk.predict(Kc)+target.mean()))));assert kernel_error<1e-6
constant=NystromRBFClassifier(landmarks=10).fit(np.ones((20,3)),np.array([0,1]*10));assert np.isfinite(constant.predict(np.ones((2,3)))).all()
log=LogisticRegressionScratch(epochs=250).fit(X,yc)
ref=LogisticRegression(C=1/(.001*len(yc)),tol=1e-10,max_iter=2000).fit(X,yc)
log_error=float(np.mean(abs(log.predict(X)-ref.predict_proba(X)[:,1])))
assert log_error<.025
elm=ELMScratch(hidden=64).fit(X,y)
assert np.mean((elm.predict(X)-y)**2)<np.var(y)*.15
m=metrics('classification',yc,log.predict(X))
assert abs(m['auc']-roc_auc_score(yc,log.predict(X)))<1e-10
assert abs(m['f1']-f1_score(yc,log.predict(X)>=.5))<1e-10
assert abs(metrics('regression',y,elm.predict(X))['rmse']-np.sqrt(mean_squared_error(y,elm.predict(X))))<1e-10
train=pd.DataFrame({'adults':[1,2,3],'meal':['A','B','C']})
p=Preprocessor().fit(train,['adults','meal']); spec=repr(p.spec)
z=p.transform(pd.DataFrame({'adults':[np.nan,999],'meal':['UNSEEN',None]}))
assert np.isfinite(z).all() and repr(p.spec)==spec
result={'linear_matches_sklearn':True,'isotonic_max_error':iso_error,'kernel_max_error':kernel_error,
 'logistic_mean_probability_error':log_error,'elm_synthetic_mse':float(np.mean((elm.predict(X)-y)**2)),
 'metrics_match_sklearn':True,'unseen_and_missing_handled_without_refitting':True}
print(json.dumps(result,indent=2))

from pathlib import Path
(Path(__file__).resolve().parent/'results/verification.json').write_text(json.dumps(result,indent=2))
