from django.shortcuts import render
import joblib
import numpy as np
import os
import pandas as pd
import tensorflow as tf

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

NEURAL_MODEL_PATH = os.path.join(PROJECT_ROOT, "modelo_accidente.keras")
TREE_MODEL_PATH = os.path.join(PROJECT_ROOT, "modelo_arbol_decision.joblib")

DENGUE_MODEL_DIR = os.path.join(PROJECT_ROOT, "data")
DENGUE_TREE_PATH = os.path.join(DENGUE_MODEL_DIR, "model_tree.pkl")
DENGUE_PREPROCESS_PATH = os.path.join(DENGUE_MODEL_DIR, "preprocess.pkl")
DENGUE_NEURAL_PATH = os.path.join(DENGUE_MODEL_DIR, "model_nn.h5")
DENGUE_AGG_CSV = os.path.join(DENGUE_MODEL_DIR, "outbreak_weeks.csv")

_neural_model = None
_tree_pipeline = None
_dengue_tree = None
_dengue_preprocess = None
_dengue_neural = None
_dengue_agg = None


def get_neural_model():
    global _neural_model
    if _neural_model is None:
        _neural_model = tf.keras.models.load_model(NEURAL_MODEL_PATH)
    return _neural_model


def get_tree_pipeline():
    global _tree_pipeline
    if _tree_pipeline is None and os.path.exists(TREE_MODEL_PATH):
        _tree_pipeline = joblib.load(TREE_MODEL_PATH)
    return _tree_pipeline


def get_dengue_preprocess():
    global _dengue_preprocess
    if _dengue_preprocess is None and os.path.exists(DENGUE_PREPROCESS_PATH):
        _dengue_preprocess = joblib.load(DENGUE_PREPROCESS_PATH)
    return _dengue_preprocess


def get_dengue_tree():
    global _dengue_tree
    if _dengue_tree is None and os.path.exists(DENGUE_TREE_PATH):
        _dengue_tree = joblib.load(DENGUE_TREE_PATH)
    return _dengue_tree


def get_dengue_neural():
    global _dengue_neural
    if _dengue_neural is None and os.path.exists(DENGUE_NEURAL_PATH):
        _dengue_neural = tf.keras.models.load_model(DENGUE_NEURAL_PATH)
    return _dengue_neural


def get_dengue_agg():
    global _dengue_agg
    if _dengue_agg is None and os.path.exists(DENGUE_AGG_CSV):
        _dengue_agg = pd.read_csv(DENGUE_AGG_CSV)
    return _dengue_agg


def predict_neural(passenger):
    data = {
        "sex": np.array([passenger["sex"]]),
        "age": np.array([passenger["age"]], dtype=np.float32),
        "n_siblings_spouses": np.array(
            [passenger["siblings"]], dtype=np.float32
        ),
        "parch": np.array([passenger["parch"]], dtype=np.float32),
        "fare": np.array([passenger["fare"]], dtype=np.float32),
        "class": np.array([passenger["travel_class"]]),
        "deck": np.array([passenger["deck"]]),
        "embark_town": np.array([passenger["embark_town"]]),
        "alone": np.array([passenger["alone"]]),
    }

    model = get_neural_model()
    result = model(data)
    probability = float(tf.sigmoid(result)[0][0])
    return probability


def predict_tree(passenger):
    pipeline = get_tree_pipeline()
    if pipeline is None:
        raise FileNotFoundError(
            "No existe modelo_arbol_decision.joblib. "
            "Ejecuta: python arbol_decisiones.py"
        )

    row = pd.DataFrame(
        [
            {
                "sex": passenger["sex"],
                "age": passenger["age"],
                "n_siblings_spouses": passenger["siblings"],
                "parch": passenger["parch"],
                "fare": passenger["fare"],
                "class": passenger["travel_class"],
                "deck": passenger["deck"],
                "embark_town": passenger["embark_town"],
                "alone": passenger["alone"],
            }
        ]
    )

    probability = float(pipeline.predict_proba(row)[0][1])
    return probability


def predict_dengue_tree(sample):
    pipeline = get_dengue_tree()
    if pipeline is None:
        raise FileNotFoundError(
            "No existe model_tree.pkl. Ejecuta scripts/train_models.py"
        )

    row = pd.DataFrame([sample])
    proba = pipeline.predict_proba(row)[0]
    if len(proba) > 1:
        return float(proba[1])
    return float(proba[0]) if pipeline.classes_[0] == 1 else 0.0


def predict_dengue_neural(sample):
    model = get_dengue_neural()
    preprocess = get_dengue_preprocess()
    if model is None or preprocess is None:
        raise FileNotFoundError(
            "No existe el modelo neural o el preprocesador. Ejecuta scripts/train_models.py"
        )

    row = pd.DataFrame([sample])
    X = preprocess.transform(row)
    return float(model.predict(X)[0][0])


def dengue(request):
    prediction = None
    percentage_tree = None
    percentage_nn = None
    error = None
    high_risk = False
    model_type = "both"
    models_available = (
        os.path.exists(DENGUE_TREE_PATH)
        and os.path.exists(DENGUE_PREPROCESS_PATH)
        and os.path.exists(DENGUE_NEURAL_PATH)
    )

    # quick check: if tree pipeline exists but was trained on a single class,
    # mark models as degenerate so the UI can warn the user
    model_degenerate = False
    try:
        pipeline = get_dengue_tree()
        if pipeline is not None:
            classes = getattr(pipeline, "classes_", None)
            if classes is not None and len(classes) <= 1:
                model_degenerate = True
    except Exception:
        model_degenerate = False

    if request.method == "POST":
        try:
            model_type = request.POST.get("model_type", "both")
            department = request.POST.get("department", "unknown")
            year = int(request.POST.get("year"))
            week = int(request.POST.get("week"))

            # Build features expected by the outbreak models: lag_1..lag_4
            agg = get_dengue_agg()
            dept = str(department).upper().strip()
            lag_vals = {f"lag_{i}": 0 for i in range(1, 5)}
            if agg is not None:
                row = agg.loc[(agg['department'] == dept) & (agg['year'] == year) & (agg['week'] == week)]
                if len(row) == 1:
                    for i in range(1, 5):
                        col = f"lag_{i}"
                        if col in row.columns:
                            lag_vals[col] = int(row.iloc[0].get(col, 0))
                else:
                    raise ValueError(
                        "No se encontraron datos históricos para ese departamento/año/semana. "
                        "Usa un año entre 2000 y 2024 y un departamento válido."
                    )

            # final sample for model: department, year, week, lag_1..lag_4
            model_sample = {
                'department': dept,
                'year': year,
                'week': week,
            }
            model_sample.update(lag_vals)

            if not models_available:
                raise FileNotFoundError(
                    "Modelos de dengue no disponibles. Ejecuta scripts/train_models.py"
                )

            # compute both probabilities so we can compare, but choose
            # the final decision depending on user's selection
            prob_tree = predict_dengue_tree(model_sample)
            prob_nn = predict_dengue_neural(model_sample)
            percentage_tree = round(prob_tree * 100, 2)
            percentage_nn = round(prob_nn * 100, 2)

            if model_type == "tree":
                high_risk = prob_tree >= 0.5
                prediction = "Posible dengue" if high_risk else "Poco probable dengue"
            elif model_type == "neural":
                high_risk = prob_nn >= 0.5
                prediction = "Posible dengue" if high_risk else "Poco probable dengue"
            else:
                # combined/compare: mark high risk if any model is >= 0.5
                high_risk = prob_tree >= 0.5 or prob_nn >= 0.5
                prediction = "Posible dengue" if high_risk else "Poco probable dengue"

        except Exception as e:
            error = str(e)
            high_risk = False

    return render(
        request,
        "predictor/dengue.html",
        {
            "prediction": prediction,
            "percentage_tree": percentage_tree,
            "percentage_nn": percentage_nn,
            "error": error,
            "models_available": models_available,
            "high_risk": high_risk,
            "model_type": model_type,
            "model_degenerate": model_degenerate,
        },
    )


def other_disease(request):
    return render(request, "predictor/other_disease.html")


def index(request):

    prediction = None
    percentage = None
    error = None
    model_type = request.POST.get("model_type", "neural")
    model_label = "Red neuronal (TensorFlow)"
    tree_available = os.path.exists(TREE_MODEL_PATH)

    if request.method == "POST":

        try:
            passenger = {
                "sex": request.POST.get("sex"),
                "age": float(request.POST.get("age")),
                "siblings": float(request.POST.get("siblings")),
                "parch": float(request.POST.get("parch")),
                "fare": float(request.POST.get("fare")),
                "travel_class": request.POST.get("travel_class"),
                "deck": request.POST.get("deck"),
                "embark_town": request.POST.get("embark_town"),
                "alone": request.POST.get("alone"),
            }

            if model_type == "tree":
                if not tree_available:
                    raise FileNotFoundError(
                        "El modelo de árbol no está entrenado. "
                        "Ejecuta: python arbol_decisiones.py"
                    )
                probability = predict_tree(passenger)
                model_label = "Árbol de decisiones (scikit-learn)"
            else:
                probability = predict_neural(passenger)
                model_label = "Red neuronal (TensorFlow)"

            percentage = round(probability * 100, 2)

            if probability >= 0.5:
                prediction = "Sobrevive"
            else:
                prediction = "No sobrevive"

        except Exception as e:
            error = str(e)

    return render(
        request,
        "predictor/index.html",
        {
            "prediction": prediction,
            "percentage": percentage,
            "error": error,
            "model_type": model_type,
            "model_label": model_label,
            "tree_available": tree_available,
        },
    )
