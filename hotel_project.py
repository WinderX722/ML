"""Reproducible hotel ML experiment. All predictive models implemented in NumPy.
Sklearn is used ONLY in verify_models.py to check mathematical implementations.
Run: OPENBLAS_NUM_THREADS=1 python hotel_project.py --data ../upload/hotel_bookings_updated_2024.csv
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, json, pickle, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CANDIDATES = ['hotel_type','lead_time','arrival_date_month','arrival_date_week_number',
 'arrival_date_day_of_month','stays_in_weekend_nights','stays_in_week_nights','adults',
 'children','babies','meal','country','market_segment','distribution_channel',
 'is_repeated_guest','previous_cancellations','previous_bookings_not_canceled',
 'reserved_room_type','deposit_type','agent','company','customer_type']
ORIGINAL = ['lead_time','arrival_date_month','arrival_date_week_number','is_repeated_guest',
 'previous_cancellations','customer_type','stays_in_weekend_nights','stays_in_week_nights',
 'adults','children','babies','market_segment','distribution_channel','deposit_type','hotel_type',
 'meal','reserved_room_type']
CATEGORICAL = {'hotel_type','arrival_date_month','meal','country','market_segment',
 'distribution_channel','reserved_room_type','deposit_type','agent','company','customer_type'}


def category_values(series, column):
    """Canonical numeric IDs preserve the legacy float-string vocabulary.
    Thus 9, 9.0 and '9' all become '9.0'; missing remains a separate category.
    """
    if column in {'agent', 'company'}:
        cleaned = series.replace(r'^\s*$', np.nan, regex=True)
        numeric = pd.to_numeric(cleaned, errors='raise').astype(float)
        present = numeric.dropna().to_numpy()
        if not np.isfinite(present).all() or (present < 0).any() or (present != np.floor(present)).any():
            raise ValueError(f'{column} must contain nonnegative integer IDs or missing values')
        return numeric.map(lambda x: '__MISSING__' if pd.isna(x) else str(float(x)))
    return series.fillna('__MISSING__').astype(str)

def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-35,35)))

class Preprocessor:
    """Train-only median imputation, numeric standardization, rare grouping and one-hot.
    Each raw feature remains a group; selection happens BEFORE one-hot encoding.
    Unknown categories map to OTHER; missing category has its own level when frequent.
    """
    def fit(self, df, columns):
        self.columns=list(columns); self.spec={}; self.names=[]
        for c in columns:
            if c in CATEGORICAL:
                v=category_values(df[c], c)
                levels=sorted(v.value_counts().loc[lambda s:s>=50].index.tolist())
                levels=sorted(set(levels+['__OTHER__']))
                self.spec[c]=('cat',levels)
                self.names += [c+'='+v for v in levels]
            else:
                v=pd.to_numeric(df[c],errors='coerce'); med=float(v.median())
                if not np.isfinite(med): med=0.
                a=v.fillna(med).to_numpy(float)
                self.spec[c]=('num',med,float(a.mean()),max(float(a.std()),1e-8))
                self.names.append(c)
        return self
    def transform(self,df):
        blocks=[]
        for c in self.columns:
            s=self.spec[c]
            if s[0]=='cat':
                a=category_values(df[c], c)
                a=a.where(a.isin(s[1]),'__OTHER__').to_numpy()
                blocks.append(np.column_stack([a==k for k in s[1]]))
            else:
                a=pd.to_numeric(df[c],errors='coerce').fillna(s[1]).to_numpy(float)
                blocks.append(((a-s[2])/s[3])[:,None])
        return np.ascontiguousarray(np.column_stack(blocks),dtype=float)

class LinearRegressionScratch:
    def fit(self,X,y):
        A=np.column_stack([np.ones(len(X)),X]); self.w=np.linalg.lstsq(A,y,rcond=1e-10)[0]; return self
    def predict(self,X): return self.w[0]+X@self.w[1:]

class LogisticRegressionScratch:
    """Binary logistic regression, mean cross entropy + L2, mini-batch Adam."""
    def __init__(self,seed=42,epochs=30,lam=.001): self.seed=seed; self.epochs=epochs; self.lam=lam
    def fit(self,X,y):
        r=np.random.default_rng(self.seed); self.w=np.zeros(X.shape[1]); self.b=0.
        m=np.zeros(X.shape[1]+1); v=m.copy(); t=0; self.history=[]
        for epoch in range(self.epochs):
            for ix in np.array_split(r.permutation(len(y)),max(1,int(np.ceil(len(y)/1024)))):
                a=X[ix]; e=sigmoid(a@self.w+self.b)-y[ix]
                g=np.r_[a.T@e/len(ix)+self.lam*self.w,e.mean()]
                t+=1; m=.9*m+.1*g; v=.999*v+.001*g*g
                step=.015*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
                self.w-=step[:-1]; self.b-=step[-1]
            z=X@self.w+self.b
            self.history.append(float(np.mean(np.logaddexp(0,z)-y*z)+self.lam/2*(self.w@self.w)))
        return self
    def predict(self,X): return sigmoid(X@self.w+self.b)

class ELMScratch:
    """Regularized ELM: fixed random tanh hidden units, closed-form output ridge.
    No input skip connection. Random hidden weights are not trained by backprop.
    """
    def __init__(self,seed=42,hidden=256,alpha=1.): self.seed=seed; self.hidden=hidden; self.alpha=alpha
    def features(self,X): return np.column_stack([np.ones(len(X)),np.tanh(X@self.W+self.b)])
    def fit(self,X,y):
        r=np.random.default_rng(self.seed)
        self.W=r.normal(size=(X.shape[1],self.hidden))/np.sqrt(X.shape[1]); self.b=r.uniform(-1,1,self.hidden)
        H=self.features(X); P=self.alpha*np.eye(H.shape[1]); P[0,0]=0
        self.beta=np.linalg.solve(H.T@H+P,H.T@y); return self
    def predict(self,X): return self.features(X)@self.beta

def ranking(df,y,cols):
    """Univariate filter: squared Pearson r for numeric; eta-squared for categorical.
    Descriptive association only; not causal and can miss interactions/nonlinearity.
    """
    rows=[]; y=np.asarray(y,float); total=np.sum((y-y.mean())**2)
    for c in cols:
        if c in CATEGORICAL:
            v=category_values(df[c], c)
            counts=v.value_counts(); v=v.where(v.map(counts)>=50,'__OTHER__')
            g=pd.DataFrame({'x':v.to_numpy(),'y':y}).groupby('x').y.agg(['size','mean'])
            score=float(np.sum(g['size']*(g['mean']-y.mean())**2)/total)
        else:
            v=pd.to_numeric(df[c],errors='coerce'); a=v.fillna(v.median()).to_numpy(float)
            score=float(np.corrcoef(a,y)[0,1]**2) if a.std()>0 else 0.
        rows.append((c,score))
    return pd.DataFrame(rows,columns=['feature','association_score']).sort_values('association_score',ascending=False)

def split_stratified(indices,y,fraction,seed):
    r=np.random.default_rng(seed); left=[]; right=[]
    for k in np.unique(y):
        a=np.array(indices)[np.asarray(y)==k]; r.shuffle(a); n=int(round(len(a)*fraction))
        left.extend(a[:n]); right.extend(a[n:])
    return np.array(left),np.array(right)

def roc(y,p):
    order=np.argsort(-p,kind='stable'); yy=np.asarray(y)[order]; pp=np.asarray(p)[order]
    ends=np.r_[np.where(np.diff(pp)!=0)[0],len(pp)-1]
    tp=np.r_[0,np.cumsum(yy)[ends]]; fp=np.r_[0,np.cumsum(1-yy)[ends]]
    return fp/max(1,(1-yy).sum()),tp/max(1,yy.sum())

def metrics(task,y,p):
    y=np.asarray(y)
    if task=='classification':
        a=p>=.5; tp=int(np.sum(a&(y==1))); tn=int(np.sum(~a&(y==0)))
        fp=int(np.sum(a&(y==0))); fn=int(np.sum(~a&(y==1)))
        fpr,tpr=roc(y,p); q=np.clip(p,1e-12,1-1e-12)
        return dict(accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
          specificity=tn/max(1,tn+fp),f1=2*tp/max(1,2*tp+fp+fn),auc=float(np.trapezoid(tpr,fpr)),
          log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log(1-q))),tn=tn,fp=fp,fn=fn,tp=tp)
    e=y-p
    return dict(mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e))),r2=float(1-np.sum(e*e)/np.sum((y-y.mean())**2)))

def model_for(name,seed):
    return {'logistic':lambda:LogisticRegressionScratch(seed),'rbf_krr':lambda:__import__('kernel_classifier').NystromRBFClassifier(seed=seed),
            'linear':LinearRegressionScratch,'elm':lambda:ELMScratch(seed)}[name]()

def feature_sets(rank):
    ordered=rank.feature.to_list()
    return {'original':ORIGINAL,'all':CANDIDATES,**{f'top{k}':ordered[:k] for k in (8,12,16)}}

def run(data,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(data); raw['row_id']=np.arange(len(raw)); raw['hotel_type']=raw.hotel.str.split(' - ',n=1).str[0]
    audit={'sha256':hashlib.sha256(Path(data).read_bytes()).hexdigest(),'rows':len(raw),
      'missing':raw.isna().sum().to_dict(),'negative_adr':int((raw.adr<0).sum()),
      'zero_adr':int((raw.adr==0).sum()),'extreme_adr_gt1000':int((raw.adr>1000).sum()),
      'zero_guests':int((raw[['adults','children','babies']].fillna(0).sum(axis=1)==0).sum()),
      'zero_nights':int(((raw.stays_in_weekend_nights+raw.stays_in_week_nights)==0).sum()),
      'hotel_values':int(raw.hotel.nunique()),'year_values':raw.arrival_date_year.unique().tolist()}
    # Keep zero-rate, zero-guests and extreme rows; only negative regression targets excluded.
    # No outlier cutoff learned from the full dataset. No deduplication without booking identifiers.
    test_ids,dev_ids=split_stratified(raw.index,raw.is_canceled,.2,2026)
    test_mask=np.zeros(len(raw),bool); test_mask[test_ids]=True
    manifest_path = out/'split_manifest.csv'
    manifest_tmp = out/'split_manifest.csv.tmp'
    raw[['row_id']].assign(split=np.where(test_mask,'test','development')).to_csv(manifest_tmp,index=False)
    manifest_tmp.replace(manifest_path)
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    all_results=[]; final={}; selection_rows=[]
    for task,target,names in [('regression','adr',['linear','elm'])]:
        eligible=np.ones(len(raw),bool) if task=='classification' else (raw.adr>=0).to_numpy()
        dev=raw.loc[(~test_mask)&eligible].copy(); test=raw.loc[test_mask&eligible].copy()
        for seed in [11,29,47]:
            valid_idx,train_idx=split_stratified(dev.index,dev.is_canceled,.25,seed)
            train=dev.loc[train_idx]; valid=dev.loc[valid_idx]; y=train[target].to_numpy(float)
            rank=ranking(train,y,CANDIDATES); rank.assign(task=task,seed=seed).to_csv(out/f'ranking_{task}_{seed}.csv',index=False)
            for group,cols in feature_sets(rank).items():
                prep=Preprocessor().fit(train,cols); X=prep.transform(train); V=prep.transform(valid)
                for name in names:
                    t=time.time(); model=model_for(name,seed).fit(X,y)
                    row=dict(task=task,seed=seed,model=name,feature_set=group,n_raw=len(cols),n_encoded=X.shape[1],
                      seconds=time.time()-t,**metrics(task,valid[target].to_numpy(float),model.predict(V)))
                    all_results.append(row)
                    print(task,seed,name,group,round(row.get('f1',row.get('rmse')),4),flush=True)
        res=pd.DataFrame([r for r in all_results if r['task']==task])
        metric='f1' if task=='classification' else 'rmse'
        avg=res.groupby(['model','feature_set'])[metric].mean().sort_values(ascending=(task=='regression'))
        best_name,best_group=avg.index[0]; rank=ranking(dev,dev[target],CANDIDATES)
        cols=feature_sets(rank)[best_group]; rank.assign(selected=rank.feature.isin(cols)).to_csv(out/f'features_{task}.csv',index=False)
        prep=Preprocessor().fit(dev,cols); X=prep.transform(dev); T=prep.transform(test)
        model=model_for(best_name,101).fit(X,dev[target].to_numpy(float)); p=model.predict(T)
        bundle={'task':task,'target':target,'preprocessor':prep,'model':model,'columns':cols}
        path=out/f'{task}_model.pkl'; path.write_bytes(pickle.dumps(bundle))
        loaded=pickle.loads(path.read_bytes()); assert np.allclose(p,loaded['model'].predict(loaded['preprocessor'].transform(test)))
        baseline=np.full(len(test),dev[target].mean())
        final[task]={'model':best_name,'feature_set':best_group,'features':cols,'development_n':len(dev),'test_n':len(test),
          'validation_mean':float(avg.iloc[0]),'test':metrics(task,test[target],p),'baseline_test':metrics(task,test[target],baseline)}
        pd.DataFrame({'row_id':test.row_id,'actual':test[target],'prediction':p}).to_csv(out/f'predictions_{task}.csv',index=False)
        # Held-out permutation importance is interpretation only; never changes model selection.
        rng=np.random.default_rng(99); base=final[task]['test'][metric]; imp=[]
        for c in cols:
            values=[]
            for rep in range(3):
                shuffled=test.copy(); shuffled[c]=rng.permutation(shuffled[c].to_numpy())
                score=metrics(task,test[target],model.predict(prep.transform(shuffled)))[metric]
                values.append(base-score if task=='classification' else score-base)
            imp.append({'feature':c,'importance_mean':float(np.mean(values)),'importance_std':float(np.std(values))})
        importance=pd.DataFrame(imp).sort_values('importance_mean',ascending=False)
        importance.to_csv(out/f'importance_{task}.csv',index=False)
        fig,ax=plt.subplots(figsize=(8,5)); z=importance.head(12).iloc[::-1]
        ax.barh(z.feature,z.importance_mean,xerr=z.importance_std); ax.set_xlabel('F1 decrease' if task=='classification' else 'RMSE increase'); ax.set_title(f'Test permutation importance: {task}'); fig.tight_layout(); fig.savefig(out/f'importance_{task}.png',dpi=160); plt.close(fig)
        if task=='classification':
            fpr,tpr=roc(test[target],p); fig,axs=plt.subplots(1,2,figsize=(10,4))
            axs[0].plot(fpr,tpr,label=f"AUC={final[task]['test']['auc']:.3f}"); axs[0].plot([0,1],[0,1],'--',color='gray'); axs[0].legend(); axs[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out ROC')
            m=final[task]['test']; cm=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]])
            axs[1].imshow(cm,cmap='Blues'); axs[1].set(xlabel='Predicted',ylabel='Actual',xticks=[0,1],yticks=[0,1],title='Confusion matrix (threshold=0.5)')
            for (i,j),v in np.ndenumerate(cm): axs[1].text(j,i,str(v),ha='center')
            fig.tight_layout(); fig.savefig(out/'classification_evaluation.png',dpi=160); plt.close(fig)
            if hasattr(model,'history'):
                fig,ax=plt.subplots(); ax.plot(range(1,len(model.history)+1),model.history); ax.set(xlabel='Epoch',ylabel='Regularized training loss',title='Final logistic optimization'); fig.tight_layout(); fig.savefig(out/'training_loss.png',dpi=160); plt.close(fig)
        else:
            fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(test[target],p,s=4,alpha=.2); ax.set(xlabel='Actual ADR',ylabel='Predicted ADR',title='Held-out predictions (full range)'); fig.tight_layout(); fig.savefig(out/'regression_evaluation.png',dpi=160); plt.close(fig)
            # Secondary diagnostics only; all eligible rows remain in primary evaluation.
            mask=test[target]<=1000
            final[task]['diagnostic_test_adr_le1000']=metrics(task,test.loc[mask,target],p[mask])
            final[task]['negative_predictions']=int((p<0).sum())
        print('FINAL',task,final[task],flush=True)
    from classification_pipeline import run_classification
    final['classification'], classification_rows = run_classification(raw,test_mask,out)
    all_results.extend(classification_rows)
    pd.DataFrame(all_results).to_csv(out/'validation_runs.csv',index=False)
    (out/'final_results.json').write_text(json.dumps(final,indent=2))
    return final

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data',default='hotel_bookings_updated_2024.csv'); parser.add_argument('--out',default='results'); args=parser.parse_args()
    run(args.data,args.out)
