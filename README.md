# Práctica 4: Árboles de decisión, Random Forest y explicación de predicciones

**Aprendizaje Automático · Universidad Politécnica Salesiana** · Docente: Ing. Remigio Hurtado

## Contenido

| Archivo | Contenido |
| --- | --- |
| `practica4_random_forest.ipynb` | Cuaderno de la práctica |
| `practica4_random_forest.html` | Cuaderno ejecutado, para verlo sin Python |
| `crear_cuaderno.py` | Script que genera el cuaderno (las celdas se editan aquí) |
| `figuras/` | Figuras generadas por el cuaderno |
| `data/` | Datos de Kaggle (no se suben al repositorio, ver abajo) |

## Qué contiene el cuaderno

1. **Ejercicio de árboles de decisión**: ganancia de información con entropía, Gini y error de clasificación para dos divisiones de un nodo (Raschka, 2017, pp. 93-94), con figuras y la elección del mejor escenario.
2. **Random Forest** para clasificar si una familia de productos tendrá **demanda alta** (venta mayor que el percentil 75 de su serie) en una tienda y un día dados.
   - Modelo base, curvas de número de árboles y profundidad, búsqueda de hiperparámetros con validación cruzada temporal (incluye el criterio Gini o entropía).
   - **Importancia de variables de mayor a menor con su score** (MDI y permutación).
   - **Un árbol del bosque** dibujado, para ver que las variables más importantes están en sus primeras divisiones.
   - SHAP: resumen global y explicación de cada predicción.
   - Función `predecir_demanda` aplicada a **dos casos de clases distintas** y a un día nuevo.
   - Explicación en lenguaje natural con un modelo fundacional (opcional).
3. Conclusiones y referencias APA.

## Datos

Competencia de Kaggle [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) (Corporación Favorita, Ecuador). Hay que iniciar sesión en Kaggle y aceptar las reglas de la competencia. Después, descargar el zip y copiar en `data/`:

- `train.csv`
- `stores.csv`
- `oil.csv`
- `holidays_events.csv`

Con la CLI de Kaggle:

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data
unzip data/store-sales-time-series-forecasting.zip -d data
```

## Ejecución

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace practica4_random_forest.ipynb
.venv/bin/jupyter nbconvert --to html practica4_random_forest.ipynb
```

La sección 2.6 llama a Claude solo si hay credenciales de Anthropic (`ant auth login` o `ANTHROPIC_API_KEY`). Sin ellas usa una plantilla de texto y el resto del cuaderno funciona igual.
