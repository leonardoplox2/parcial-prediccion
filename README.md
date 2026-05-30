Proyecto dengue (Perú)

Instrucciones rápidas:

1. Descargar dataset oficial (ya guardado en `data/peru_dengue.csv`).
2. Preprocesar (muestreo y limpieza):

```bash
python scripts/prep_data.py --input data/peru_dengue.csv --output data/peru_dengue_clean.csv --sample 50000
```

3. Crear el dataset semanal de brotes y entrenar modelos:

```bash
python scripts/create_outbreak_dataset.py --input data/peru_dengue_clean.csv --out data
python scripts/prepare_outbreak_features.py
python scripts/train_models.py --input data/outbreak_weeks_features.csv --outdir data
```

4. Ejecutar el servidor Django y usar la pestaña de Dengue:

```bash
python airweb/manage.py runserver
```

Abrir en el navegador:
- `http://127.0.0.1:8000/` para Titanic
- `http://127.0.0.1:8000/dengue/` para Dengue Perú

5. Predecir con JSON de entrada:

```bash
python scripts/predict_disease.py --model_dir data --input_json '{"age":25,"sex":"male","department":"Lima","year":2020,"week":10}'
```

Notes:
- Estos scripts están pensados para ejecutarse localmente. Ajusta `--sample` en `prep_data.py` para procesar más/menos filas según tu máquina.
- Revisa `requirements.txt` y crea un entorno virtual antes de ejecutar.
