# Práctica 4 · Random Forest y explicación de predicciones

**Integrantes:** Daniel Guanga, Alex Guamán y Cinthya Ramón · **Docente:** Ing. Remigio Hurtado

## Entregables
| Archivo | Contenido |
|---|---|
| `parte1_ganancia_informacion.ipynb` | IG por métrica (Gini, entropía, error), tabla consolidada y conclusión |
| `parte2_finetuning_comparacion.ipynb` | Fine-tuning (árboles × profundidad, heatmap, MLflow) y comparación RF / SVM / MLP |
| `parte3_interpretabilidad.ipynb` | 20 variables, importancia, árbol del bosque y dos predicciones explicadas |
| `informe_practica4.pdf` | Documento final (las tres partes, sin código) |
| `parteN_*.pdf` | PDF de cada parte |
| `comun.py` | Carga de datos, variables y validación cruzada temporal (partes 2 y 3) |

## Reproducir
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name practica4
for n in parte1_ganancia_informacion parte2_finetuning_comparacion parte3_interpretabilidad; do
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace $n.ipynb
  .venv/bin/jupyter nbconvert --to webpdf --no-input $n.ipynb
done
```
Ejecutar la parte 2 antes que la 3: guarda en `resultados/rf_optimizado.json` el modelo elegido.
La prueba (jul–sep 2026) no se usa durante el ajuste; los umbrales y medias se recalculan en cada pliegue.
