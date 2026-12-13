"""Regression checks for ID normalization, frozen predictions and validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from predict import predict_all, load_bundle
from risk_levels import assign_risk
from hotel_project import Preprocessor, CANDIDATES

BASE = Path(__file__).resolve().parent

def run():
    raw = pd.read_csv(BASE/'hotel_bookings_updated_2024.csv')
    expected = pd.read_csv(BASE/'results/predictions_classification.csv')
    frame = raw.iloc[expected.row_id].copy()
    result = predict_all(frame)
    assert np.allclose(result.probability_cancellation, expected.prediction, atol=1e-12)
    bundle=load_bundle(BASE/'results/classification_model.pkl')
    assert np.array_equal(result.predicted_cancellation,(expected.prediction>=bundle['threshold']).astype(int))
    assert np.all(result.decision_threshold==bundle['threshold'])
    assert bundle['calibration']=='isotonic'
    adr = pd.read_csv(BASE/'results/predictions_regression.csv')
    assert np.array_equal(expected.row_id, adr.row_id)
    assert np.allclose(result.predicted_adr, adr.prediction, atol=1e-9)
    sample = pd.read_csv(BASE/'new_bookings_example.csv').iloc[[0]].copy()
    variants = []
    for agent, company in [(9,40),(9.,40.),('9','40'),('9.0','40.0')]:
        x = sample.copy(); x['agent']=agent; x['company']=company
        variants.append(predict_all(x)[['probability_cancellation','predicted_adr']].to_numpy())
    assert all(np.allclose(variants[0], x) for x in variants[1:])
    # Fitting also canonicalizes IDs, rather than only correcting inference.
    train = pd.concat([sample]*60, ignore_index=True)
    train['agent'] = ['9',9.,9]*20
    prep = Preprocessor().fit(train, CANDIDATES)
    assert '9.0' in prep.spec['agent'][1] and '9' not in prep.spec['agent'][1]
    assert np.array_equal(assign_risk([0,.2,.4,.6,.8,1]).risk_level,[1,2,3,4,5,5])
    for bad in [sample.drop(columns='adults'), sample.assign(adults=-1),
                sample.assign(adults=np.inf), sample.assign(agent='oops'), sample.iloc[:0]]:
        try: predict_all(bad)
        except (ValueError, TypeError): pass
        else: raise AssertionError('Invalid input accepted')
    missing = sample.copy(); missing['company']=np.nan; missing['children']=np.nan
    assert np.isfinite(predict_all(missing).predicted_adr).all()
    reordered = sample.copy(); reordered.index=[987]
    assert predict_all(reordered).row_id.tolist()==sample.row_id.tolist()
    assert np.array_equal(result.adr_needs_review, result.predicted_adr<0)
    stats = dict(frozen_predictions_match=True, id_int_float_string_invariant=True,
                 fit_uses_canonical_ids=True, invalid_inputs_rejected=True,
                 risk_boundaries_correct=True, missing_values_supported=True,
                 adr_flags_correct=True, checked_test_rows=len(result))
    (BASE/'results/inference_verification.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
    return stats

if __name__=='__main__':
    run()
