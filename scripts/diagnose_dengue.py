import sys
import os
import pandas as pd

# ensure project root is on sys.path
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from airweb.predictor import views


def show_row_info(row):
    print("--- SAMPLE ROW ---")
    print(row.to_dict())


def main():
    data_path = os.path.join(HERE, "data", "peru_dengue_clean.csv")
    if not os.path.exists(data_path):
        print("data file not found:", data_path)
        return

    df = pd.read_csv(data_path)
    print("Loaded", len(df), "rows from", data_path)

    samples = df.head(6)

    # load artefacts
    pipeline = views.get_dengue_tree()
    preprocess = views.get_dengue_preprocess()
    nn = views.get_dengue_neural()

    print("tree pipeline:", "FOUND" if pipeline is not None else "MISSING")
    if pipeline is not None:
        try:
            print("pipeline.classes_:", getattr(pipeline, "classes_", None))
        except Exception as e:
            print("error reading pipeline.classes_:", e)

    print("preprocess:", "FOUND" if preprocess is not None else "MISSING")
    print("neural model:", "FOUND" if nn is not None else "MISSING")

    for i, row in samples.iterrows():
        print("\n=== ROW #{} ===".format(i))
        try:
            show_row_info(row)

            if pipeline is not None:
                try:
                    proba = pipeline.predict_proba(pd.DataFrame([row]))[0]
                    print("pipeline.predict_proba =>", proba)
                except Exception as e:
                    print("pipeline.predict_proba error:", e)

            if preprocess is not None:
                try:
                    X = preprocess.transform(pd.DataFrame([row]))
                    print("preprocess.transform shape:", getattr(X, 'shape', None))
                    # print small slice of transformed vector
                    if hasattr(X, 'toarray'):
                        arr = X.toarray()
                    else:
                        arr = X
                    print("transformed (first 20):", arr.ravel()[:20])
                except Exception as e:
                    print("preprocess.transform error:", e)

            if nn is not None and preprocess is not None:
                try:
                    X = preprocess.transform(pd.DataFrame([row]))
                    preds = nn.predict(X)
                    print("neural raw preds =>", preds)
                except Exception as e:
                    print("neural predict error:", e)

        except Exception as e:
            print("Error processing row:", e)


if __name__ == '__main__':
    main()
