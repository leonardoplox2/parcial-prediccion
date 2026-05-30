"""
Train tree and neural models from dengue outbreak feature CSV.
Usage: python scripts/train_models.py --input data/outbreak_weeks_features.csv
"""
import argparse
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from tensorflow import keras


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--outdir', default='data')
    args = p.parse_args()

    df = pd.read_csv(args.input)
    if 'dengue' not in df.columns:
        raise SystemExit('Archivo limpio debe contener columna `dengue`')

    X = df.drop(columns=['dengue'])
    y = df['dengue'].astype(int)

    # Identify numeric/categorical
    numeric_cols = [c for c in X.columns if X[c].dtype.kind in 'biufc']
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    # scikit-learn >=1.2 uses `sparse_output` instead of `sparse`
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

    preprocess = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', ohe, categorical_cols),
    ], remainder='drop')

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train tree pipeline
    tree_pipe = Pipeline([
        ('pre', preprocess),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    print('Entrenando RandomForest...')
    tree_pipe.fit(X_train, y_train)

    os.makedirs(args.outdir, exist_ok=True)
    tree_path = os.path.join(args.outdir, 'model_tree.pkl')
    joblib.dump(tree_pipe, tree_path)
    print('Guardado árbol:', tree_path)

    # Save preprocess separately for neural network use
    preproc_only = Pipeline([('pre', preprocess)])
    preproc_path = os.path.join(args.outdir, 'preprocess.pkl')
    joblib.dump(preproc_only, preproc_path)
    print('Guardado preprocesador:', preproc_path)

    # Prepare data for neural net
    X_train_trans = preproc_only.transform(X_train)
    X_test_trans = preproc_only.transform(X_test)

    input_dim = X_train_trans.shape[1]
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print('Entrenando red neuronal (pocas épocas para ejemplo)...')
    model.fit(X_train_trans, y_train, validation_data=(X_test_trans, y_test), epochs=5, batch_size=256)

    nn_h5 = os.path.join(args.outdir, 'model_nn.h5')
    model.save(nn_h5)
    print('Guardado modelo neural:', nn_h5)

    # Save model architecture json
    nn_json = os.path.join(args.outdir, 'model_nn.json')
    with open(nn_json, 'w', encoding='utf-8') as f:
        f.write(model.to_json())
    print('Guardado arquitectura JSON:', nn_json)

    # Save a small metrics summary
    score = tree_pipe.score(X_test, y_test)
    print('Accuracy (tree pipeline) on test set:', score)


if __name__ == '__main__':
    main()
