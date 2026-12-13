"""Predict cancellation and ADR using the frozen, trusted project bundles."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from risk_levels import ModelUnpickler, assign_risk
from hotel_project import CATEGORICAL, category_values

BASE = Path(__file__).resolve().parent

def prepare_input(frame, columns):
    x = frame.copy()
    if x.empty:
        raise ValueError('Input must contain at least one booking')
    if 'hotel_type' not in x and 'hotel' in x:
        x['hotel_type'] = x['hotel'].str.split(' - ', n=1).str[0]
    missing = sorted(set(columns) - set(x.columns))
    if missing:
        raise ValueError('Missing feature columns: ' + ', '.join(missing))
    for c in columns:
        if c in {'agent', 'company'}:
            category_values(x[c], c)  # Validate; preprocessor performs canonical encoding.
        elif c not in CATEGORICAL:
            values = pd.to_numeric(x[c].replace(r'^\s*$', np.nan, regex=True), errors='raise')
            a = values.dropna().to_numpy(float)
            if not np.isfinite(a).all() or (a < 0).any() or (a != np.floor(a)).any():
                raise ValueError(f'{c} must contain nonnegative integers or missing values')
            x[c] = values
    for c, lo, hi in [('is_repeated_guest', 0, 1), ('arrival_date_week_number', 1, 53), ('arrival_date_day_of_month', 1, 31)]:
        if c in columns and not x[c].dropna().between(lo, hi).all():
            raise ValueError(f'{c} must be within [{lo}, {hi}]')
    return x

def load_bundle(path):
    with open(path, 'rb') as stream:
        return ModelUnpickler(stream).load()

def predict_adr(frame, model_path=None):
    bundle = load_bundle(model_path or BASE/'results/regression_model.pkl')
    if bundle['task'] != 'regression':
        raise ValueError('Expected a regression bundle')
    x = prepare_input(frame, bundle['columns'])
    prediction = bundle['model'].predict(bundle['preprocessor'].transform(x))
    if not np.isfinite(prediction).all():
        raise ValueError('Non-finite ADR prediction')
    result = pd.DataFrame({'predicted_adr': prediction, 'adr_needs_review': prediction < 0})
    if 'row_id' in frame:
        result.insert(0, 'row_id', frame.row_id.to_numpy())
    return result

def predict_all(frame, model_dir=None):
    from risk_levels import predict_bookings
    directory = Path(model_dir) if model_dir else BASE/'results'
    risk = predict_bookings(frame, directory/'classification_model.pkl')
    adr = predict_adr(frame, directory/'regression_model.pkl')
    return pd.concat([risk.reset_index(drop=True), adr.drop(columns='row_id', errors='ignore')], axis=1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='booking_predictions.csv')
    parser.add_argument('--task', choices=['both', 'adr', 'risk'], default='both')
    args = parser.parse_args()
    bookings = pd.read_csv(args.input)
    if args.task == 'adr':
        result = predict_adr(bookings)
    elif args.task == 'risk':
        from risk_levels import predict_bookings
        result = predict_bookings(bookings, BASE/'results/classification_model.pkl')
    else:
        result = predict_all(bookings)
    result.to_csv(args.output, index=False, encoding='utf-8-sig')
    print(result.to_string(index=False))
