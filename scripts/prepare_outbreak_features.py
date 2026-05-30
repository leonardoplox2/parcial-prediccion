"""Prepare outbreak features file for training (drops 'cases' to avoid leakage).

Reads `data/outbreak_weeks.csv` and writes `data/outbreak_weeks_features.csv` with same columns
except removes 'cases' (keeps lag features, department, year, week, and target 'dengue').
"""
import os
import pandas as pd


def main():
    in_path = os.path.join('data', 'outbreak_weeks.csv')
    out_path = os.path.join('data', 'outbreak_weeks_features.csv')
    if not os.path.exists(in_path):
        print('input missing:', in_path)
        return
    df = pd.read_csv(in_path)
    if 'cases' in df.columns:
        df = df.drop(columns=['cases'])
    df.to_csv(out_path, index=False)
    print('Wrote', out_path, 'rows:', len(df))


if __name__ == '__main__':
    main()
