#!/usr/bin/env python3
"""Generate three association matrices for the Hotel ML project.

ติดตั้ง: pip install numpy pandas matplotlib
รัน: python generate_correlation_matrices.py
หรือ python generate_correlation_matrices.py --data hotel_bookings_updated_2024.csv \
        --manifest results/split_manifest.csv --output correlation_matrices

ใช้ Development จาก manifest เดิมเท่านั้น ไม่สุ่มแบ่งใหม่ ไม่ฝึก/แก้โมเดล
สร้าง PNG และ CSV อย่างละ 3 ไฟล์ พร้อม metadata.json
Pearson: 11 numeric candidates + 2 targets, signed r.
Eta squared: 11 categorical candidates x 13 numeric/target columns.
Cramer's V: 11 categorical candidates, finite-sample bias corrected.
Missing numeric observations omitted pairwise; negative ADR treated as missing.
Categorical IDs normalized; categories with <50 Development rows pooled as OTHER.
Matrices are descriptive EDA, not a replacement for fold-local feature ranking.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CATEGORICAL = [
    'hotel_type', 'arrival_date_month', 'meal', 'country', 'market_segment',
    'distribution_channel', 'reserved_room_type', 'deposit_type', 'agent',
    'company', 'customer_type',
]
NUMERIC = [
    'lead_time', 'arrival_date_week_number', 'arrival_date_day_of_month',
    'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children',
    'babies', 'is_repeated_guest', 'previous_cancellations',
    'previous_bookings_not_canceled',
]
TARGETS = ['is_canceled', 'adr']


def resolve_input(path):
    """Prefer working directory; otherwise resolve beside this script."""
    path = Path(path).expanduser()
    if path.is_file():
        return path.resolve()
    alternate = Path(__file__).resolve().parent / path
    if alternate.is_file():
        return alternate
    raise FileNotFoundError(f'File not found: {path}. Supply --data / --manifest.')


def load_development(data_path, manifest_path):
    raw = pd.read_csv(data_path)
    manifest = pd.read_csv(manifest_path)
    if not {'row_id', 'split'}.issubset(manifest.columns):
        raise ValueError('Manifest requires row_id and split columns.')
    ids = pd.to_numeric(manifest.row_id, errors='raise')
    if ids.isna().any() or not np.isfinite(ids).all() or (ids != np.floor(ids)).any():
        raise ValueError('row_id must contain finite integer row positions.')
    ids = ids.astype(int)
    if len(manifest) != len(raw) or ids.duplicated().any() or set(ids) != set(range(len(raw))):
        raise ValueError('Manifest must cover every dataset row exactly once.')
    if not manifest['split'].isin(['development', 'test']).all():
        raise ValueError('Unknown split label in manifest.')
    development_ids = ids[manifest['split'].eq('development')]
    if len(development_ids) < 2:
        raise ValueError('Development requires at least two observations.')
    data = raw.iloc[development_ids.to_numpy()].copy()
    if 'hotel_type' not in data:
        if 'hotel' not in data:
            raise ValueError('Dataset requires hotel or hotel_type.')
        data['hotel_type'] = data.hotel.str.split(' - ', n=1).str[0]
    missing = sorted(set(CATEGORICAL + NUMERIC + TARGETS) - set(data.columns))
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    for column in NUMERIC + TARGETS:
        data[column] = pd.to_numeric(data[column], errors='raise')
        if np.isinf(data[column].to_numpy(dtype=float)).any():
            raise ValueError(f'Infinite values in {column}')
    negative_adr = int(data.adr.lt(0).sum())
    data.loc[data.adr.lt(0), 'adr'] = np.nan
    return data, negative_adr


def category_values(series, name, min_count):
    """Match project's canonical agent/company IDs and rare-group handling."""
    if name in {'agent', 'company'}:
        values = pd.to_numeric(series.replace(r'^\s*$', np.nan, regex=True), errors='raise')
        present = values.dropna().to_numpy(float)
        if not np.isfinite(present).all() or (present < 0).any() or (present != np.floor(present)).any():
            raise ValueError(f'{name}: expected nonnegative integer IDs or missing values')
        values = values.map(lambda x: '__MISSING__' if pd.isna(x) else str(float(x)))
    else:
        values = series.fillna('__MISSING__').astype(str)
    counts = values.value_counts()
    return values.where(values.map(counts) >= min_count, '__OTHER__')


def eta_squared(groups, numeric):
    frame = pd.DataFrame({'group': groups, 'y': numeric}).dropna(subset=['y'])
    if len(frame) < 2:
        return np.nan
    mean = frame.y.mean()
    total = ((frame.y - mean) ** 2).sum()
    if total <= 0:
        return np.nan  # Undefined for a constant target.
    stats = frame.groupby('group').y.agg(['size', 'mean'])
    between = (stats['size'] * (stats['mean'] - mean) ** 2).sum()
    return float(np.clip(between / total, 0, 1))


def cramers_v_corrected(first, second):
    observed = pd.crosstab(first, second).to_numpy(dtype=float)
    rows, columns = observed.shape
    n = observed.sum()
    if n <= 1 or min(rows, columns) <= 1:
        return np.nan
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    chi_squared = ((observed - expected) ** 2 / expected).sum()  # No Yates correction.
    phi_squared_corrected = max(0.0, chi_squared / n - (rows - 1) * (columns - 1) / (n - 1))
    rows_corrected = rows - (rows - 1) ** 2 / (n - 1)
    columns_corrected = columns - (columns - 1) ** 2 / (n - 1)
    denominator = min(rows_corrected - 1, columns_corrected - 1)
    return float(np.sqrt(phi_squared_corrected / denominator)) if denominator > 0 else np.nan


def plot_matrix(matrix, path, title, subtitle, color_label, note, signed=False):
    fig, ax = plt.subplots(figsize=(17, 13))
    image = ax.imshow(matrix.to_numpy(float), vmin=-1 if signed else 0, vmax=1,
                      cmap='RdBu_r' if signed else 'YlGnBu', aspect='auto')
    ax.set_xticks(range(len(matrix.columns)),
                  [name.replace('_', ' ') for name in matrix.columns],
                  rotation=55, ha='right', fontsize=10)
    ax.set_yticks(range(len(matrix.index)),
                  [name.replace('_', ' ') for name in matrix.index], fontsize=11)
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value = matrix.iat[i, j]
            label = 'N/A' if pd.isna(value) else f'{0.0 if abs(value) < 0.005 else value:.2f}'
            ax.text(j, i, label, ha='center', va='center', fontsize=10,
                    color='white' if np.isfinite(value) and abs(value) > 0.60 else '#172128')
    fig.suptitle(title + '\n' + subtitle, fontsize=19, y=0.97)
    fig.colorbar(image, ax=ax, shrink=0.85, label=color_label)
    fig.text(0.04, 0.025, note, fontsize=10, linespacing=1.5)
    fig.subplots_adjust(left=0.23, right=0.94, bottom=0.30, top=0.87)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default='hotel_bookings_updated_2024.csv')
    parser.add_argument('--manifest', default='results/split_manifest.csv')
    parser.add_argument('--output', default='correlation_matrices')
    parser.add_argument('--min-category-count', type=int, default=50)
    args = parser.parse_args()
    if args.min_category_count < 1:
        parser.error('--min-category-count must be positive')
    data_path, manifest_path = resolve_input(args.data), resolve_input(args.manifest)
    data, negative_adr = load_development(data_path, manifest_path)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    columns = NUMERIC + TARGETS
    groups = {name: category_values(data[name], name, args.min_category_count) for name in CATEGORICAL}
    pearson = data[columns].corr(method='pearson', min_periods=2)
    eta = pd.DataFrame([[eta_squared(groups[name], data[target]) for target in columns]
                        for name in CATEGORICAL], index=CATEGORICAL, columns=columns)
    cramers = pd.DataFrame(np.nan, index=CATEGORICAL, columns=CATEGORICAL)
    for i, first in enumerate(CATEGORICAL):
        for j in range(i, len(CATEGORICAL)):
            second = CATEGORICAL[j]
            value = (1.0 if groups[first].nunique() > 1 else np.nan) if i == j else cramers_v_corrected(groups[first], groups[second])
            cramers.iat[i, j] = cramers.iat[j, i] = value
    subtitle = f'Development set only (n = {len(data):,})'
    common = 'Descriptive EDA only; not causal or a replacement for fold-local feature selection. No Historical Test rows.'
    pooling = f'Missing categories encoded; groups with fewer than {args.min_category_count} rows pooled as OTHER.'
    specs = [
        (pearson, 'Pearson_Correlation_Matrix', 'Pearson correlation: numeric candidates and targets',
         'Pearson r (-1 to +1)', 'Pairwise complete observations; negative ADR omitted. agent/company IDs excluded.\nTargets are displayed for analysis, not used as predictors of each other.\n' + common, True),
        (eta, 'Eta_Squared_Matrix', 'Categorical-to-numeric association: eta squared',
         'Eta squared (0 to 1)', pooling + '\nNumeric missing values omitted per pair; negative ADR omitted. High-cardinality categories can inflate eta squared.\n' + common, False),
        (cramers, 'Cramers_V_Matrix', "Categorical association: bias-corrected Cramer's V",
         "Bias-corrected Cramer's V (0 to 1)", pooling + '\nChi-square without continuity correction; finite-sample bias correction. Diagonal = 1 for nonconstant variables.\n' + common, False),
    ]
    for matrix, name, title, label, note, signed in specs:
        matrix.to_csv(output / f'{name}.csv', encoding='utf-8-sig', index_label='feature')
        plot_matrix(matrix, output / f'{name}.png', title, subtitle, label, note, signed)
        print(f'Saved: {name}.png and {name}.csv')
    metadata = {'dataset': str(data_path), 'manifest': str(manifest_path),
                'development_rows': len(data), 'negative_adr_treated_as_missing': negative_adr,
                'min_category_count': args.min_category_count,
                'category_counts_after_pooling': {name: int(v.nunique()) for name, v in groups.items()},
                'numeric_missing_policy': 'pairwise deletion; no numeric imputation',
                'note': 'EDA scores may differ from feature ranking: different training subset and numeric missing handling.'}
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Output directory: {output}')


if __name__ == '__main__':
    main()
