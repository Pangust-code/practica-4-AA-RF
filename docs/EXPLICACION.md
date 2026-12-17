# Práctica 4 · Explicación del trabajo, parte por parte

**Integrantes:** Daniel Guanga, Alex Guamán y Cinthya Ramón · **Docente:** Ing. Remigio Hurtado

Guía de apoyo para entender y exponer la práctica. Todos los números provienen de los cuadernos ejecutados.

---

## 0. Datos y problema

- **Datos:** ventas diarias de 10 productos de supermercado (pan, leche, arroz, pollo…), de octubre de 2025 a septiembre de 2026: 3650 filas, una por producto y día.
  - `data/sales_history.csv`: producto, fecha, cantidad vendida, stock en ese momento.
  - `data/inventory.csv`: categoría, unidad (kg o unidad), stock actual, fecha de expiración.
- **Pregunta:** con lo que sé hasta ayer, ¿la venta de hoy de este producto será **Alta** o **Normal**?
  - **Alta (1):** la venta supera el percentil 75 de ese producto (está en su 25 % de días de mayor venta).
  - **Normal (0):** el resto.
  - El umbral se calcula por producto porque no se pueden comparar kilos de pollo con unidades de pan.

---

## 1. Parte 1 · Ganancia de información (`parte1_ganancia_informacion.ipynb`)

**Ejercicio.** Un nodo padre con (30, 100) ejemplos de cada clase se puede dividir de dos formas:

| Nodo | Escenario A | Escenario B |
|---|---|---|
| Hijo izquierdo | (10, 50) | (15, 40) |
| Hijo derecho | (20, 50) | (15, 60) |

**Idea.** La impureza mide el "desorden" de un nodo. La ganancia de información (IG) es la impureza del padre menos la impureza media de los hijos, ponderada por su tamaño:

IG = I(padre) − (N_izq/N)·I(izq) − (N_der/N)·I(der)

A mayor IG, mejor separa la división.

**Organización.** El cuaderno está ordenado por métrica, como pidió la docente, con un color para cada una. Cada sección muestra la tabla de cálculo, la fórmula con números y una interpretación.

| Métrica | Qué mide | IG A | IG B | Mejor |
|---|---|---|---|---|
| Gini | Probabilidad de equivocarse al etiquetar al azar | 0,007044 | 0,002582 | **A** |
| Entropía | Incertidumbre en bits | 0,014582 | 0,005204 | **A** |
| Error de clasificación | Proporción fuera de la clase mayoritaria | 0 | 0 | Empate |

- **Por qué empata el error de clasificación.** La clase mayoritaria es la misma en todos los nodos, así que el número de errores no cambia: 30 en el padre, 10 + 20 en A y 15 + 15 en B. La medida no detecta que los nodos se vuelven más puros.
- **Conclusión: gana A**, porque su hijo izquierdo (10, 50) es más puro que cualquiera de los de B. El código comprueba que los resultados coinciden con los cálculos a mano de `docs/Random-Forest.pdf`.

---

## 2. `comun.py` · Código compartido por las partes 2 y 3

Carga los datos, construye las variables y hace la validación. Está en un archivo aparte para que ambas partes usen exactamente lo mismo.

| Función | Qué hace |
|---|---|
| `cargar_datos()` | Lee y une los CSV; comprueba que no haya duplicados ni vacíos. |
| `preparar(ventas, corte)` | Crea las 20 variables y la clase. La media y el umbral se calculan solo con fechas anteriores al corte. |
| `division_final(ventas)` | Entrenamiento: oct-2025 a jun-2026 (2450 filas). Prueba: jul–sep 2026 (920 filas). |
| `pliegues_temporales(ventas)` | 5 pliegues de validación en orden de fecha; en cada uno se recalculan media y umbral. |
| `evaluar_cv(modelo, pliegues)` | Entrena en cada pliegue y devuelve el F1 de la clase Alta. |

### Las 20 variables predictoras

Todas usan solo información anterior al día predicho. El sufijo `_rel` significa "dividido por la venta media del producto": 1 es una venta normal y 1,3 es un 30 % más.

| Grupo | Variables |
|---|---|
| Calendario (5) | día de la semana, fin de semana, feriado de Ecuador, día del mes, días para fin de mes |
| Ventas pasadas (5) | venta de ayer, de hace 2, 3, 7 y 14 días |
| Ventanas (8) | medias de 3, 7, 14 y 28 días; desviación y máximo de 7 días; tendencia (media 7 / media 28); media del mismo día de la semana en las 4 semanas previas |
| Otras (2) | stock de ayer; si el producto se vende por kg |

### Columnas excluidas

- **`product_id` y `nombre`:** son identificadores, no aportan información numérica.
- **`stock_actual` y `fecha_expiracion`:** son una foto posterior al periodo; usarlas sería usar información del futuro.
- **Mes:** el entrenamiento llega a junio y la prueba es julio–septiembre, así que el modelo nunca vería esos meses. Este era un error del cuaderno anterior.

### Cómo se evita la fuga de información

- La prueba (jul–sep) se usa **una sola vez**, al final.
- La validación cruzada es temporal: cada pliegue entrena con el pasado y valida con el bloque siguiente.
- En cada pliegue, la media y el umbral de Alta se recalculan solo con sus fechas de entrenamiento.

---

## 3. Parte 2 · Fine-tuning y comparación (`parte2_finetuning_comparacion.ipynb`)

### Experimento 1 · Criterio y balanceo

Se probó Gini frente a entropía y pesos iguales frente a `class_weight='balanced'`. El balanceo da más peso a la clase Alta, que es solo ≈ 25 % de los días. **Ganó entropía con balanceo**, y esa combinación se fijó para el experimento 2.

### Experimento 2 · Número de árboles × profundidad

- **Combinaciones:** árboles 3, 5, 10, 20, 50, 100, 150 y 200 × profundidades 2, 3, 4, 6, 8, 10, 12 y sin límite = 64 combinaciones.
- **Entrenamientos:** cada combinación se evalúa en los 5 pliegues, en total 320 entrenamientos.
- **Métrica:** F1 de la clase Alta, que equilibra no dar falsas alarmas (precision) y no perder días altos (recall).

**Heatmap** (eje X: árboles; eje Y: profundidad; celdas: F1):
- Más árboles mejoran hasta unos 20–50; después el F1 ya no cambia.
- Los árboles muy profundos empeoran porque memorizan el entrenamiento (sobreajuste).

### Regla de selección

- **Mejor F1:** 100 árboles con profundidad 2 (F1 = 0,6995).
- **Problema:** con solo 5 pliegues, diferencias pequeñas son ruido.
- **Equivalencia:** una configuración es equivalente si su diferencia con la mejor, comparada pliegue a pliegue, no supera el error estándar.
- **Desempate:** entre las equivalentes se elige la de **menos árboles**, porque es la más barata.
- **Elegida: 10 árboles, profundidad 6** (F1 de validación = 0,683; F1 de prueba = 0,747). Un segundo gráfico muestra F1 y tiempo frente al número de árboles para justificarlo.

### MLflow

Cada configuración se registra como un *run* con sus parámetros, el F1 de cada pliegue, el F1 medio, la desviación y el tiempo. El cuaderno muestra la tabla de registros como evidencia. Los datos se guardan en `mlruns/`, que no se sube a GitHub.

### Comparación de modelos

SVM y red neuronal (MLP) se ajustan con la misma validación y la misma métrica; los tres modelos se evalúan en el mismo conjunto de prueba.

| Modelo | F1 en prueba |
|---|---|
| **SVM** | **0,752** |
| Random Forest | 0,747 |
| Red neuronal | 0,701 |

La tabla del cuaderno incluye Accuracy, Precision y Recall, con el mejor valor de cada columna resaltado, además de matrices de confusión. Los parámetros del Random Forest se guardan en `resultados/rf_optimizado.json` para la parte 3.

**Conclusión:** el SVM gana por muy poco; el Random Forest queda prácticamente igual usando solo 10 árboles.

---

## 4. Parte 3 · Interpretabilidad (`parte3_interpretabilidad.ipynb`)

1. **Reconstrucción del modelo.** Lee el JSON de la parte 2, reentrena el Random Forest con la misma semilla y comprueba que el F1 sea idéntico (0,747). Esto demuestra que es reproducible.
2. **Variables.** Una tabla indica qué columna original se usa, cuál se excluye y por qué. Otra describe las 20 variables predictoras.
3. **Importancia.** Barras horizontales con las 20 variables ordenadas de mayor a menor, con su score y un color por grupo.
   - **Score MDI:** cuánto reduce la impureza cada variable dentro del bosque; los scores suman 1.
   - **Top 3:** `dia_semana` (0,2260), `media_mismo_dia_rel` (0,2078) y `fin_de_semana` (0,1174).
   - **Contraste:** la importancia por permutación (cuánto cae el F1 al desordenar la variable) confirma que `dia_semana` es la primera.
4. **Un árbol del bosque.** Se dibuja el árbol 0. Cada nodo muestra la condición (p. ej. `fin_de_semana ≤ 0.5`), la impureza, las muestras y la clase predicha. La raíz separa días entre semana de fines de semana.
5. **Dos predicciones.** Son el primer día de prueba predicho como Alta y el primero predicho como Normal; la regla es fija, no se eligen casos favorables. Para cada uno se muestran los datos de entrada, la clase real, la clase predicha y la probabilidad.
   - **Caso 1 (sábado):** se predijo Alta y fue Normal, un falso positivo.
   - **Caso 2 (miércoles):** se predijo Normal y fue Normal, un acierto.
   - **SHAP:** muestra qué variables empujaron cada decisión. En el sábado, `dia_semana` y `fin_de_semana` subieron la probabilidad de Alta; en el miércoles la bajaron.

**Conclusión:** el modelo decide sobre todo por el **día de la semana** y por **cuánto se vendió ese mismo día en semanas anteriores**.

---

## 5. Archivos del proyecto

| Archivo | Para qué |
|---|---|
| `parte1_ganancia_informacion.ipynb` | Parte 1 ejecutada |
| `parte2_finetuning_comparacion.ipynb` | Parte 2 ejecutada |
| `parte3_interpretabilidad.ipynb` | Parte 3 ejecutada |
| `informe_practica4.pdf` | Documento final: las tres partes, sin código |
| `parteN_*.pdf` | PDF de cada parte |
| `comun.py` | Datos, variables y validación compartidos |
| `figuras/` | 9 figuras (prefijos p1_, p2_, p3_) |
| `resultados/` | Modelo elegido (JSON) y comparación de modelos (CSV) |

**Orden de ejecución:** la parte 1 es independiente; la parte 2 debe ejecutarse antes que la 3.

---

## 6. Preguntas probables en la exposición

- **¿Por qué validación temporal y no aleatoria?** Mezclar fechas permitiría entrenar con el futuro para predecir el pasado, y el resultado saldría optimista.
- **¿Por qué F1 y no accuracy?** La clase Alta es solo el 25 %. Un modelo que siempre dijera "Normal" tendría 75 % de accuracy sin servir para nada.
- **¿Por qué 10 árboles y no 200?** Con 200 el F1 no mejora más allá del ruido entre pliegues, y el entrenamiento cuesta más.
- **¿Por qué gana el SVM si la práctica es de Random Forest?** La diferencia es de 0,005 de F1, prácticamente igual. Se reporta tal cual porque no se deben maquillar los resultados.
- **¿La importancia indica causalidad?** No. Indica qué variables usa el modelo, no qué provoca las ventas.
- **¿Por qué el caso 1 es un error?** Los casos se eligen con una regla fija. Explicar una predicción no garantiza que sea correcta, y mostrar el error es más honesto.
