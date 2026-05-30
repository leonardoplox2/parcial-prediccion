"""
Prep data script for Peru dengue dataset.
Usage: python scripts/prep_data.py --input data/peru_dengue.csv --output data/peru_dengue_clean.csv --sample 50000
"""
import argparse
import pandas as pd
import numpy as np
import re


def find_col(cols, keywords):
    # Match keywords as whole words to avoid partial matches (e.g. 'edad' in 'enfermedad')
    for k in keywords:
        for c in cols:
            if re.search(r"\b" + re.escape(k) + r"\b", c):
                return c
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--sample", type=int, default=100000)
    args = p.parse_args()

    # Try to infer delimiter (file from datos abiertos often uses ';')
    try:
        df = pd.read_csv(args.input, low_memory=False, sep=';')
    except Exception:
        df = pd.read_csv(args.input, low_memory=False, sep=None, engine='python')
    cols = [c.strip().lower() for c in df.columns]
    col_map = {c.strip().lower(): c for c in df.columns}

    # Find likely target/diagnosis column
    target_col = None
    for cand in ["diagnostico","diagnóstico","tipo_diagnostico","resultado","clasificacion","descripcion","enfermedad"]:
        if cand in cols:
            target_col = col_map[cand]
            break

    if target_col is None:
        # fallback: look for any column containing 'dengue' in header
        for c in cols:
            if "dengue" in c:
                target_col = col_map[c]
                break

    if target_col is None:
        raise SystemExit("No pude identificar la columna de diagnóstico. Revisa los encabezados del CSV.")

    # Candidate features
    lc = find_col(cols, ["edad","age"])
    age_col = col_map[lc] if lc else None
    lc = find_col(cols, ["sexo","sex"])
    sex_col = col_map[lc] if lc else None
    lc = find_col(cols, ["departamento","department","region"])
    dept_col = col_map[lc] if lc else None
    lc = find_col(cols, ["semana","week","sem_epi","semana_epi"])
    week_col = col_map[lc] if lc else None
    lc = find_col(cols, ["ano","año","year"])
    year_col = col_map[lc] if lc else None

    use_cols = [c for c in [age_col, sex_col, dept_col, week_col, year_col, target_col] if c is not None]

    df = df[use_cols].copy()

    # Standardize target to binary: 1 if contains 'dengue'
    df = df.dropna(subset=[target_col])
    val = df[target_col]
    if isinstance(val, pd.DataFrame):
        val = val.iloc[:, 0]
    df['target_raw'] = val.astype(str).str.lower()
    df['dengue'] = df['target_raw'].apply(lambda x: 1 if 'dengue' in x else 0)

    # Clean age (defensive)
    if age_col:
        try:
            series = df.get(age_col)
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            df['age'] = pd.to_numeric(series, errors='coerce')
        except Exception:
            df['age'] = np.nan
    else:
        df['age'] = np.nan

    # Sex
    if sex_col:
        try:
            s = df.get(sex_col)
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            df['sex'] = s.astype(str).str.lower().map(lambda x: 'male' if x.startswith('m') else ('female' if x.startswith('f') else 'other'))
        except Exception:
            df['sex'] = 'unknown'
    else:
        df['sex'] = 'unknown'

    # Department
    if dept_col:
        try:
            d = df.get(dept_col)
            if isinstance(d, pd.DataFrame):
                d = d.iloc[:, 0]
            df['department'] = d.astype(str)
        except Exception:
            df['department'] = 'unknown'
    else:
        df['department'] = 'unknown'

    # Year/Week
    if year_col:
        try:
            y = df.get(year_col)
            if isinstance(y, pd.DataFrame):
                y = y.iloc[:, 0]
            df['year'] = pd.to_numeric(y, errors='coerce')
        except Exception:
            df['year'] = pd.NA
    else:
        df['year'] = pd.NA
    if week_col:
        try:
            w = df.get(week_col)
            if isinstance(w, pd.DataFrame):
                w = w.iloc[:, 0]
            df['week'] = pd.to_numeric(w, errors='coerce')
        except Exception:
            df['week'] = pd.NA
    else:
        df['week'] = pd.NA

    # Keep relevant columns
    out = df[['age','sex','department','year','week','dengue']]
    out = out.dropna(subset=['dengue'])

    # Optionally sample to limit size
    if args.sample and len(out) > args.sample:
        out = out.sample(args.sample, random_state=42)

    out.to_csv(args.output, index=False)
    print(f"Guardado: {args.output} ({len(out)} filas)")


if __name__ == '__main__':
    main()
