# Práctica 4 · Random Forest y explicación de predicciones

**Integrantes:** Daniel Guanga, Alex Guamán y Cinthya Ramón.
**Docente:** Ing. Remigio Hurtado · Aprendizaje Automático.

## Abrir y presentar
- **practica4_random_forest.html:** informe ejecutado con figuras incrustadas; abrir en un navegador, sin ejecutar Python.
- **practica4_random_forest.ipynb:** código, explicación y resultados para Jupyter.
- Para AVAC se entregan ambos archivos. Descargar el HTML si GitHub no lo muestra como página.

## Contenido
1. Ganancia de información de los escenarios del PDF: A gana con Gini y entropía.
2. Ventas diarias de diez productos y creación de siete variables.
3. Random Forest de 100 árboles; cuatro combinaciones de criterio y profundidad.
4. Ranking MDI con scores y visualización del árbol cero.
5. Dos predicciones de clases distintas con SHAP: un acierto normal y un falso positivo alto.
6. Conclusiones, limitaciones y referencias.

La explicación no garantiza el acierto: el segundo caso conserva su error y lo identifica.
El modelo final usa entropía y profundidad 6. En prueba: F1 de clase alta ≈ 0,706.
La selección usa validación abril–junio; julio–septiembre queda para prueba.
Las métricas corresponden a los datos suministrados, no a una evaluación externa.

## Archivos
| Ruta | Uso |
|---|---|
| `figuras/` | Siete figuras del análisis vigente |
| `docs/Random-Forest.pdf` | Apuntes del ejercicio |
| `data/sales_history.csv` | Ventas diarias originales (local, excluido de Git) |
| `data/inventory.csv` | Inventario original (local, excluido de Git) |
| `requirements.txt` | Versiones del entorno verificado |
| `.venv/` | Entorno local excluido de Git |

## Reproducir
Se necesitan los dos CSV originales en `data/`. El HTML y los resultados guardados
sí se pueden consultar sin ellos. Los CSV no se publican automáticamente.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 practica4_random_forest.ipynb
.venv/bin/jupyter nbconvert --to html practica4_random_forest.ipynb
```

Ejecutar desde la raíz del repositorio. Entorno verificado con Python 3.13.
Editar directamente el cuaderno: no se necesita un script generador.

## Límites y privacidad
Se predice un día usando historial observado, no varios meses recursivamente.
El inventario actual no se utiliza como predictor; las características y los umbrales
se construyen sin ventas futuras de validación/prueba. No se llama a servicios de IA externos.
Los entregables contienen resultados agregados y ejemplos de productos; no contienen los CSV completos.
No se ha verificado la procedencia empresarial de los datos.

Antes de publicar, revisar los cambios y excluir el entorno y los CSV. El proyecto
queda preparado localmente; esta revisión no implica commit, push ni publicación.

## Defensa oral
La guía de exposición y preguntas está en [docs/EXPLICACION.md](docs/EXPLICACION.md), separada del cuaderno.
