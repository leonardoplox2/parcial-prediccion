"""
Predict disease using saved models.
Usage examples:
  python scripts/predict_disease.py --model_dir data --input_json '{"department":"LIMA","year":2020,"week":10,"lag_1":1,"lag_2":0,"lag_3":0,"lag_4":0}'
"""
import argparse
import json
import pandas as pd
import joblib
import numpy as np
from tensorflow import keras
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', default='data')
    p.add_argument('--input_json')
    args = p.parse_args()

    preproc_path = os.path.join(args.model_dir, 'preprocess.pkl')
    tree_path = os.path.join(args.model_dir, 'model_tree.pkl')
    nn_path = os.path.join(args.model_dir, 'model_nn.h5')

    if not os.path.exists(preproc_path) or not os.path.exists(tree_path) or not os.path.exists(nn_path):
        raise SystemExit('Modelos no encontrados. Ejecuta scripts/train_models.py primero.')

    pre = joblib.load(preproc_path)
    tree = joblib.load(tree_path)
    nn = keras.models.load_model(nn_path)

    if args.input_json is None:
        raise SystemExit('Proporciona --input_json con un JSON de atributos o la ruta a un archivo JSON.')

    raw_input = args.input_json
    if os.path.exists(raw_input):
        with open(raw_input, 'r', encoding='utf-8') as f:
            raw_input = f.read()

    data = json.loads(raw_input)
    df = pd.DataFrame([data])

    X = pre.transform(df)
    proba = tree.predict_proba(df)[0]
    if proba.shape[0] == 1:
        # Single-class training: if the only class is positive, probability is 1.0
        prob_tree = float(proba[0]) if tree.classes_[0] == 1 else 0.0
    else:
        prob_tree = float(proba[1])

    prob_nn = float(nn.predict(X)[0][0])

    out = {
        'prob_tree': prob_tree,
        'prob_nn': prob_nn
    }
    print(json.dumps(out))


if __name__ == '__main__':
    main()
