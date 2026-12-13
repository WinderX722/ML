"""Classification protocol: disjoint fitting/calibration/threshold/validation roles."""
from pathlib import Path
import json,pickle,time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hotel_project as hp
from kernel_classifier import NystromRBFClassifier,IsotonicCalibrator,CalibratedClassifier

def score(y,p,threshold):
    m=hp.metrics('classification',y,p);a=np.asarray(p)>=threshold;y=np.asarray(y)
    tp=int(np.sum(a&(y==1)));fp=int(np.sum(a&(y==0)));fn=int(np.sum(~a&(y==1)));tn=int(np.sum(~a&(y==0)))
    m.update(tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(1,2*tp+fp+fn),accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),specificity=tn/max(1,tn+fp),brier_score=float(np.mean((p-y)**2)))
    return m

def roles(train,seed):
    held,fit=hp.split_stratified(train.index,train.is_canceled,.2,seed+1000)
    h=train.loc[held];threshold,cal=hp.split_stratified(h.index,h.is_canceled,.5,seed+2000)
    return train.loc[fit],train.loc[cal],train.loc[threshold]

def fit_pipeline(train,columns,name,seed):
    fit,cal,threshold_data=roles(train,seed)
    pre=hp.Preprocessor().fit(fit,columns)
    base=(NystromRBFClassifier(seed=seed) if name=='rbf_krr' else hp.LogisticRegressionScratch(seed=seed,lam=.0001)).fit(pre.transform(fit),fit.is_canceled.to_numpy(float))
    calibrator=IsotonicCalibrator().fit(base.predict(pre.transform(cal)),cal.is_canceled.to_numpy(float))
    model=CalibratedClassifier(base,calibrator);p=model.predict(pre.transform(threshold_data))
    grid=np.arange(.1,.601,.025);threshold=float(grid[np.argmax([score(threshold_data.is_canceled,p,t)['f1'] for t in grid])])
    return pre,model,threshold,(fit,cal,threshold_data)

def run_classification(raw,test_mask,out):
    out=Path(out);dev=raw.loc[~test_mask];test=raw.loc[test_mask];rows=[];manifest=[]
    protocol={'model':'Nyström RBF Kernel Ridge + isotonic calibration','primary_metric':'validation F1','kernel':{'landmarks':512,'bandwidth_multiplier':.25,'alpha':.1},'logistic':{'lam':.0001,'epochs':30},'outer_seeds':[11,29,47],'inner_roles':{'base_fit':.8,'calibration':.1,'threshold':.1},'threshold_grid':np.arange(.1,.601,.025).tolist(),'risk_cuts':[.2,.4,.6,.8],'calibration_method':'NumPy PAVA isotonic, linear interpolation','selection':'max mean outer validation F1 over two models and five feature sets','test_note':'Previously examined historical test; excluded from all fitting and selection; results are descriptive reevaluation, not a pristine external test','config_origin':'Fixed from prior development-only exploratory comparison; no additional hyperparameter search on test'}
    (out/'classification_protocol.json').write_text(json.dumps(protocol,indent=2))
    for seed in [11,29,47]:
        vi,ti=hp.split_stratified(dev.index,dev.is_canceled,.25,seed);train=dev.loc[ti];valid=dev.loc[vi]
        fit,cal,th=roles(train,seed)
        for role,data in [('fit',fit),('calibration',cal),('threshold',th),('validation',valid)]:manifest.extend({'seed':seed,'row_id':int(i),'role':role} for i in data.index)
        rank=hp.ranking(fit,fit.is_canceled,hp.CANDIDATES);rank.assign(task='classification',seed=seed).to_csv(out/f'ranking_classification_{seed}.csv',index=False)
        for group,cols in hp.feature_sets(rank).items():
            for name in ['logistic','rbf_krr']:
                start=time.time();pre,model,t,_=fit_pipeline(train,cols,name,seed);p=model.predict(pre.transform(valid))
                rows.append(dict(task='classification',seed=seed,model=name,feature_set=group,n_raw=len(cols),n_encoded=len(pre.names),seconds=time.time()-start,threshold=t,**score(valid.is_canceled,p,t)))
                print('classification',seed,name,group,rows[-1]['f1'],flush=True)
    result=pd.DataFrame(rows);avg=result.groupby(['model','feature_set']).f1.mean().sort_values(ascending=False);best_name,best_group=avg.index[0]
    # Model promotion is determined only from development validation.
    if best_name!='rbf_krr':raise RuntimeError('New model failed development promotion criterion; do not silently deploy')
    fit,cal,th=roles(dev,101);rank=hp.ranking(fit,fit.is_canceled,hp.CANDIDATES);cols=hp.feature_sets(rank)[best_group]
    rank.assign(selected=rank.feature.isin(cols)).to_csv(out/'features_classification.csv',index=False)
    pre,model,t,parts=fit_pipeline(dev,cols,best_name,101)
    for role,data in zip(['fit','calibration','threshold'],parts):manifest.extend({'seed':101,'row_id':int(i),'role':role} for i in data.index)
    mf=pd.DataFrame(manifest);assert not set(mf.row_id)&set(test.index)
    for _,g in mf.groupby('seed'):assert g.row_id.is_unique and len(g)==len(dev)
    mf.to_csv(out/'classification_split_roles.csv',index=False)
    T=pre.transform(test);p=model.predict(T);rawscore=model.base.predict(T)
    bundle=dict(task='classification',target='is_canceled',model_name=best_name,model=model,preprocessor=pre,columns=cols,threshold=t,calibration='isotonic',risk_cuts=[.2,.4,.6,.8],protocol=protocol)
    path=out/'classification_model.pkl';path.write_bytes(pickle.dumps(bundle));loaded=pickle.loads(path.read_bytes());assert np.allclose(p,loaded['model'].predict(loaded['preprocessor'].transform(test)),rtol=0,atol=1e-12)
    baseline=np.full(len(test),dev.is_canceled.mean());final=dict(model=best_name,feature_set=best_group,features=cols,development_n=len(dev),test_n=len(test),base_fit_n=len(parts[0]),calibration_n=len(parts[1]),threshold_n=len(parts[2]),threshold=t,validation_mean=float(avg.iloc[0]),test=score(test.is_canceled,p,t),baseline_test=hp.metrics('classification',test.is_canceled,baseline),calibration='isotonic',test_status=protocol['test_note'])
    pd.DataFrame({'row_id':test.row_id,'actual':test.is_canceled,'raw_score':rawscore,'prediction':p,'predicted_label':(p>=t).astype(int)}).to_csv(out/'predictions_classification.csv',index=False)
    pd.DataFrame({'row_id':parts[1].row_id,'actual':parts[1].is_canceled,'raw_score':model.base.predict(pre.transform(parts[1]))}).to_csv(out/'calibration_training_scores.csv',index=False)
    imp=[];rng=np.random.default_rng(99)
    for c in cols:
        values=[]
        for _ in range(3):
            d=test.copy();d[c]=rng.permutation(d[c].to_numpy());values.append(final['test']['f1']-score(test.is_canceled,model.predict(pre.transform(d)),t)['f1'])
        imp.append(dict(feature=c,importance_mean=float(np.mean(values)),importance_std=float(np.std(values))))
    importance=pd.DataFrame(imp).sort_values('importance_mean',ascending=False);importance.to_csv(out/'importance_classification.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5));z=importance.head(12).iloc[::-1];ax.barh(z.feature,z.importance_mean,xerr=z.importance_std);ax.set(xlabel='F1 decrease',title='Test permutation importance: calibrated RBF KRR');fig.tight_layout();fig.savefig(out/'importance_classification.png',dpi=160);plt.close(fig)
    fpr,tpr=hp.roc(test.is_canceled,p);m=final['test'];fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].plot(fpr,tpr,label=f"AUC={m['auc']:.3f}");axs[0].plot([0,1],[0,1],'--',color='gray');axs[0].legend();axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Historical test ROC')
    cm=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]]);axs[1].imshow(cm,cmap='Blues');axs[1].set(xlabel='Predicted',ylabel='Actual',xticks=[0,1],yticks=[0,1],title=f'Confusion matrix (threshold={t:.3f})')
    for (i,j),v in np.ndenumerate(cm):axs[1].text(j,i,str(v),ha='center')
    fig.tight_layout();fig.savefig(out/'classification_evaluation.png',dpi=160);plt.close(fig)
    (out/'training_loss.png').unlink(missing_ok=True)
    print('FINAL classification',final,flush=True);return final,rows
