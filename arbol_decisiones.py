# -*- coding: utf-8 -*-

"""
Entrenamiento de árbol de decisiones y comparación con la red neuronal.
Usa el mismo dataset (train.csv) y la misma partición train/test.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.2
DATA_PATH = "train.csv"
MODEL_PATH = "modelo_arbol_decision.joblib"

CATEGORICAL = ["sex", "class", "deck", "embark_town", "alone"]
NUMERIC = ["age", "n_siblings_spouses", "parch", "fare"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    x = df.drop(columns=["survived"])
    y = df["survived"]
    return x, y


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_neural_network(x_test, y_test):
    keras_path = "modelo_accidente.keras"
    if not os.path.exists(keras_path):
        print("\n[Red neuronal] No se encontró modelo_accidente.keras")
        print("  Ejecuta primero: python caso_accidente_aereo.py")
        return None

    import tensorflow as tf

    model = tf.keras.models.load_model(keras_path)
    features_dict = {
        column: x_test[column].to_numpy()
        for column in x_test.columns
    }

    logits = model(features_dict)
    probabilities = tf.sigmoid(logits).numpy().flatten()
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    print("\n[Red neuronal] Métricas en conjunto de prueba (20%):")
    print(f"  Precisión (accuracy): {accuracy:.4f}")
    print(classification_report(y_test, predictions, target_names=["No", "Sí"]))

    return accuracy


def main():
    print("=" * 60)
    print("ÁRBOL DE DECISIONES — entrenamiento y comparación")
    print("=" * 60)

    x, y = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    tree_predictions = pipeline.predict(x_test)
    tree_accuracy = accuracy_score(y_test, tree_predictions)

    print("\n[Árbol de decisiones] Métricas en conjunto de prueba (20%):")
    print(f"  Precisión (accuracy): {tree_accuracy:.4f}")
    print(classification_report(y_test, tree_predictions, target_names=["No", "Sí"]))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH}")

    neural_accuracy = evaluate_neural_network(x_test, y_test)

    print("\n" + "=" * 60)
    print("RESUMEN COMPARATIVO (mismo conjunto de prueba)")
    print("=" * 60)
    print(f"  Árbol de decisiones : {tree_accuracy:.4f}")
    if neural_accuracy is not None:
        print(f"  Red neuronal        : {neural_accuracy:.4f}")
        diff = neural_accuracy - tree_accuracy
        mejor = "red neuronal" if diff > 0 else "árbol de decisiones"
        if abs(diff) < 1e-6:
            print("  Ambos modelos obtienen la misma precisión en este split.")
        else:
            print(f"  Mejor en este split: {mejor} (diferencia {abs(diff):.4f})")
    print("\nPara usar el árbol en la web: reinicia runserver si estaba activo.")


if __name__ == "__main__":
    main()
