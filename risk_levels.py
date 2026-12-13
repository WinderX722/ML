"""Five display bands for a frozen binary classifier. No multiclass training.
From hotel_ml folder:
 python risk_levels.py --audit
 python risk_levels.py --input new_bookings.csv --output booking_risk.csv
"""
from pathlib import Path
import argparse,json,pickle
import numpy as np
import pandas as pd
import hotel_project
LABELS_TH=np.array(['ต่ำมาก','ต่ำ','ปานกลาง','สูง','สูงมาก'])
LABELS_EN=np.array(['Very low','Low','Moderate','High','Very high'])
CUTS=np.array([.2,.4,.6,.8])
RANGES=['[0%,20%)','[20%,40%)','[40%,60%)','[60%,80%)','[80%,100%]']

def assign_risk(probabilities):
    p=np.asarray(probabilities,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Probabilities must be a finite 1D array within [0,1].')
    # Right-sided insertion sends exactly .2 to Low, .4 to Moderate, etc.
    level=np.searchsorted(CUTS,p,side='right')
    return pd.DataFrame({'probability_cancellation':p,'risk_level':level+1,
                         'risk_label':LABELS_TH[level],'risk_label_en':LABELS_EN[level]})

class ModelUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        # Legacy script models were saved with __main__ as module.
        if module=='__main__' and name in ['Preprocessor','LogisticRegressionScratch','LinearRegressionScratch','ELMScratch']:
            return getattr(hotel_project,name)
        return super().find_class(module,name)

def predict_bookings(df,model_path):
    with open(model_path,'rb') as f:bundle=ModelUnpickler(f).load()
    from predict import prepare_input
    if bundle['task'] != 'classification':
        raise ValueError('Expected a classification bundle')
    x=prepare_input(df, bundle['columns'])
    p=bundle['model'].predict(bundle['preprocessor'].transform(x))
    result=assign_risk(p)
    result['predicted_cancellation']=(p>=bundle['threshold']).astype(int)
    result['decision_threshold']=bundle['threshold']
    if 'row_id' in df: result.insert(0,'row_id',df.row_id.to_numpy())
    return result

def grouped_table(y,p,edges,labels):
    ids=np.searchsorted(edges,p,side='right'); rows=[]
    for i,label in enumerate(labels):
        m=ids==i;n=int(m.sum());k=int(y[m].sum());mean=float(p[m].mean()) if n else np.nan
        rate=k/n if n else np.nan
        if n:
            z=1.96;den=1+z*z/n;center=(rate+z*z/(2*n))/den
            half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
            lo,hi=center-half,center+half
        else:lo=hi=np.nan
        rows.append({'group':label,'n':n,'cancellations':k,'mean_probability':mean,
          'observed_cancellation_rate':rate,'wilson_lower_95':lo,'wilson_upper_95':hi})
    return pd.DataFrame(rows)

def audit(base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=Path(base);out=base/'risk_results';out.mkdir(exist_ok=True)
    pred=pd.read_csv(base/'results/predictions_classification.csv');y=pred.actual.to_numpy();p=pred.prediction.to_numpy()
    assert np.isin(y,[0,1]).all()
    result=pd.concat([pred[['row_id','actual']].reset_index(drop=True),assign_risk(p)],axis=1)
    result.to_csv(out/'test_booking_risk.csv',index=False)
    bands=grouped_table(y,p,CUTS,LABELS_EN);bands.insert(1,'label_th',LABELS_TH);bands.insert(2,'interval',RANGES)
    bands.to_csv(out/'risk_level_summary.csv',index=False)
    reliability=grouped_table(y,p,np.arange(1,10)/10,[f'Bin {i+1}' for i in range(10)])
    reliability.to_csv(out/'calibration_bins.csv',index=False)
    prior=json.loads((base/'results/final_results.json').read_text())['classification']
    baseline_rate=(prior['baseline_test']['tp']+prior['baseline_test']['fn'])/prior['test_n']
    # Use the saved development prior for the baseline, not the test prevalence.
    # Recompute dev prior from the known immutable split and source CSV.
    raw=pd.read_csv(base/'hotel_bookings_updated_2024.csv')
    split=pd.read_csv(base/'results/split_manifest.csv');assert len(split)==len(raw)
    dev_prior=float(raw.loc[split.split.eq('development').to_numpy(),'is_canceled'].mean())
    nonempty=reliability.n>0
    stats={'method':'Frozen binary model + fixed five equal-width probability bands',
     'calibration_fitted':True,'test_n':len(pred),'brier_score':float(np.mean((p-y)**2)),
     'baseline_brier_score':float(np.mean((dev_prior-y)**2)),
     'ece_10_equal_width':float(np.sum(reliability.loc[nonempty,'n']/len(y)*abs(reliability.loc[nonempty,'mean_probability']-reliability.loc[nonempty,'observed_cancellation_rate']))),
     'observed_rates_monotonic':bool((np.diff(bands.loc[bands.n>0,'observed_cancellation_rate'])>=0).all()),
     'note':'Descriptive audit on previously examined test set. No threshold/model/calibrator selected from these outcomes. Wilson intervals assume independent records; no booking/customer ID is available.'}
    (out/'risk_audit.json').write_text(json.dumps(stats,indent=2))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.7))
    xx=np.arange(5);rates=bands.observed_cancellation_rate.to_numpy()*100
    ax.bar(xx,rates,color=['#167d9a','#439a86','#caa235','#cf7945','#ad4550'])
    ax.plot(xx,bands.mean_probability*100,'ko--',label='Mean predicted probability')
    ax.set(xticks=xx,xticklabels=LABELS_EN,ylabel='Cancellation (%)',ylim=(0,115),title='Five risk bands: previously held-out test')
    for i,(v,n) in enumerate(zip(rates,bands.n)):ax.text(i,v+2,f'{v:.1f}%\nn={n:,}',ha='center',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1))
    ax.legend(loc='upper left',fontsize=8)
    bx.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    bx.plot(reliability.mean_probability,reliability.observed_cancellation_rate,'o-',label='Calibrated RBF KRR')
    bx.set(xlabel='Mean predicted probability',ylabel='Observed cancellation fraction',xlim=(0,1),ylim=(0,1),title='Reliability diagram (10 equal-width bins)');bx.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'risk_and_calibration.png',dpi=180);plt.close(fig)
    expected=[1,1,2,2,3,3,4,4,5,5]
    assert assign_risk([0,.1999,.2,.3999,.4,.5999,.6,.7999,.8,1]).risk_level.tolist()==expected
    for bad in [[np.nan],[-.1],[1.1]]:
        try:assign_risk(bad)
        except ValueError:pass
        else:raise AssertionError('Invalid probability accepted')
    check=predict_bookings(raw.iloc[pred.row_id.to_numpy()].assign(row_id=pred.row_id.to_numpy()),base/'results/classification_model.pkl')
    assert np.allclose(check.probability_cancellation,p)
    assert np.array_equal(check.risk_level,result.risk_level)
    assert bands.n.sum()==len(pred) and bands.cancellations.sum()==y.sum()
    print(bands.to_string(index=False));print(json.dumps(stats,indent=2))
    return bands,stats

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');parser.add_argument('--input');parser.add_argument('--output',default='booking_risk.csv');args=parser.parse_args()
    base=Path(__file__).resolve().parent
    if args.audit:audit(base)
    if args.input:predict_bookings(pd.read_csv(args.input),base/'results/classification_model.pkl').to_csv(args.output,index=False)
    if not args.audit and not args.input:parser.error('Use --audit or --input CSV')
