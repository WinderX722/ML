from pathlib import Path
import json, sys, platform, shutil, zipfile
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import hotel_project as hp
root=Path(__file__).resolve().parent; out=root/'results'
r=json.loads((out/'final_results.json').read_text()); audit=json.loads((out/'audit.json').read_text())
v=pd.read_csv(out/'validation_runs.csv')
raw=pd.read_csv((root/'hotel_bookings_updated_2024.csv' if (root/'hotel_bookings_updated_2024.csv').exists() else root.parent/'upload/hotel_bookings_updated_2024.csv')); raw['hotel_type']=raw.hotel.str.split(' - ',n=1).str[0]
manifest=pd.read_csv(out/'split_manifest.csv'); dev=raw.loc[manifest.split=='development']
curves=[]
for task in r:
    d=dev if task=='classification' else dev.loc[dev.adr>=0]
    vi,ti=hp.split_stratified(d.index,d.is_canceled,.25,11); train=d.loc[ti]; valid=d.loc[vi]
    target='is_canceled' if task=='classification' else 'adr'
    for fraction in [.1,.3,.6,1.]:
        subset=train.sample(frac=fraction,random_state=42)
        # Repeat selected selection rule within this subset; never use test-fitted feature list.
        ranking_data=subset
        if task=='classification':
            from classification_pipeline import roles
            ranking_data=roles(subset,101)[0]
        rank=hp.ranking(ranking_data,ranking_data[target],hp.CANDIDATES)
        cols=hp.feature_sets(rank)[r[task]['feature_set']]
        metric='f1' if task=='classification' else 'rmse'
        if task=='classification':
            from classification_pipeline import fit_pipeline,score
            pre,model,threshold,_=fit_pipeline(subset,cols,r[task]['model'],101)
            train_score=score(subset[target],model.predict(pre.transform(subset)),threshold)[metric]
            validation_score=score(valid[target],model.predict(pre.transform(valid)),threshold)[metric]
        else:
            pre=hp.Preprocessor().fit(subset,cols); X=pre.transform(subset)
            model=hp.model_for(r[task]['model'],101).fit(X,subset[target].to_numpy(float))
            train_score=hp.metrics(task,subset[target],model.predict(X))[metric]
            validation_score=hp.metrics(task,valid[target],model.predict(pre.transform(valid)))[metric]
        curves.append({'task':task,'n_train':len(subset),'train_score':train_score,'validation_score':validation_score})
    z=pd.DataFrame([c for c in curves if c['task']==task]); fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(z.n_train,z.train_score,'o-',label='Train'); ax.plot(z.n_train,z.validation_score,'o-',label='Validation')
    ax.set(xlabel='Training rows',ylabel='F1' if task=='classification' else 'RMSE',title=f'Development learning curve: {task}'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'learning_curve_{task}.png',dpi=150); plt.close(fig)
pd.DataFrame(curves).to_csv(out/'learning_curves.csv',index=False)
summary=[]
for task,metric in [('classification','f1'),('regression','rmse')]:
    z=v.loc[v.task==task].groupby(['model','feature_set'])[metric].agg(['mean','std']).reset_index()
    z['task']=task; z['metric']=metric; summary.append(z)
    z['label']=z.model+' / '+z.feature_set
    fig,ax=plt.subplots(figsize=(9,5)); ax.barh(z.label,z['mean'],xerr=z['std']); ax.set(xlabel=metric.upper()+' (mean ± SD, 3 repeated holdouts)',title='Development comparison: '+task); fig.tight_layout(); fig.savefig(out/f'comparison_{task}.png',dpi=150); plt.close(fig)
summ=pd.concat(summary); summ.to_csv(out/'validation_summary.csv',index=False)
