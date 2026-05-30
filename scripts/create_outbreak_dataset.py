"""Aggregate dengue cases into weekly outbreak dataset with negatives.

Produces `data/outbreak_weeks.csv` with columns:
  - department, year, week, cases, dengue (0/1)
  - lag_1, lag_2, lag_3, lag_4 (previous weeks' case counts)

Usage: python scripts/create_outbreak_dataset.py --input data/peru_dengue_clean.csv --out data
"""
import argparse
import os
import pandas as pd
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', default='data')
    p.add_argument('--threshold', type=int, default=1,
                   help='cases >= threshold => label 1')
    args = p.parse_args()

    df = pd.read_csv(args.input)
    # Expect columns: department, year, week, ...; case-level rows
    if not set(['department', 'year', 'week']).issubset(df.columns):
        raise SystemExit('Input must contain department, year, week columns')

    # normalize week, year
    df['year'] = df['year'].astype(int)
    df['week'] = df['week'].astype(int)
    df['department'] = df['department'].astype(str)

    # Aggregate counts per department-year-week
    agg = df.groupby(['department', 'year', 'week']).size().reset_index(name='cases')

    # Build full grid for departments x year range x weeks 1..53
    depts = sorted(agg['department'].unique())
    years = range(int(df['year'].min()), int(df['year'].max()) + 1)
    weeks = range(1, 54)

    grid = pd.MultiIndex.from_product([depts, years, weeks], names=['department', 'year', 'week']).to_frame(index=False)
    merged = grid.merge(agg, on=['department', 'year', 'week'], how='left')
    merged['cases'] = merged['cases'].fillna(0).astype(int)

    # sort and compute lags per department
    merged = merged.sort_values(['department', 'year', 'week']).reset_index(drop=True)

    # compute a continuous week index to allow lags across year boundaries
    def make_week_index(dfg):
        # create a monotonically increasing counter per row
        return np.arange(len(dfg))

    out_rows = []
    for dept, grp in merged.groupby('department'):
        grp = grp.reset_index(drop=True)
        # create lags
        for lag in range(1, 5):
            grp[f'lag_{lag}'] = grp['cases'].shift(lag).fillna(0).astype(int)

        grp['dengue'] = (grp['cases'] >= args.threshold).astype(int)
        out_rows.append(grp)

    out_df = pd.concat(out_rows, axis=0).reset_index(drop=True)

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, 'outbreak_weeks.csv')
    out_df.to_csv(out_path, index=False)
    print('Wrote', out_path, 'rows:', len(out_df))


if __name__ == '__main__':
    main()
