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

## 2. Parte 2 · Fine-tuning y comparación (`parte2_finetuning_comparacion.ipynb`)

El cuaderno sigue la misma estructura por fases que el cuaderno de referencia del docente (Random Forest para aprobación de créditos).

### Fase 1 · Preparación de datos

1. **Carga:** lee los dos CSV y une a cada venta la unidad del producto.
2. **Variable de salida `DEMANDA_ALTA`:** vale 1 si la venta supera el percentil 75 del producto y 0 si no. El umbral se calcula solo con los meses de entrenamiento (antes de julio de 2026).
3. **20 variables predictoras:** todas usan solo días anteriores. `shift(1)` significa "el valor de ayer". El sufijo `_rel` indica que el valor está dividido por la venta media del producto: 1 es una venta normal y 1,3 es un 30 % más.

| Grupo | Variables |
|---|---|
| Calendario (5) | día de la semana, fin de semana, feriado de Ecuador, día del mes, días para fin de mes |
| Ventas pasadas (5) | venta de ayer, de hace 2, 3, 7 y 14 días |
| Promedios (8) | medias de 3, 7, 14 y 28 días; variabilidad y máximo de 7 días; tendencia; media del mismo día de la semana en las 4 semanas previas |
| Otras (2) | stock de ayer; si el producto se vende por kg |

**Columnas excluidas:**
- `product_id` y `nombre`: son identificadores.
- `stock_actual` y `fecha_expiracion`: son datos posteriores al periodo y causarían fuga de información.
- **Mes:** el modelo nunca vería julio, agosto ni septiembre durante el entrenamiento.

4. **Partición por fecha:** a diferencia del cuaderno de referencia, no se usa `train_test_split` aleatorio, porque metería días futuros en el entrenamiento.
   - **Entrenamiento:** octubre–junio, 2450 filas.
   - **Prueba:** julio–septiembre, 920 filas.

### Fase 2 · Modelo base

Random Forest con 10 árboles y profundidad 5. En prueba: accuracy 0,849 y F1 0,704.

**Por qué F1 y no accuracy:** la clase Alta es solo ≈ 25 % de los días. Un modelo que siempre dijera "Normal" ya tendría 75 % de accuracy.

### Fase 3 · Fine-tuning

- **Validación cruzada:** `TimeSeriesSplit` con 5 pliegues. Cada pliegue entrena con fechas pasadas y valida con las siguientes, siempre dentro de octubre–junio.
- **Balanceo:** `class_weight="balanced"` sube el F1 de validación de 0,643 a 0,687, por eso se mantiene.
- **GridSearchCV:**
  - árboles: 3, 5, 10, 20, 50, 100, 150 y 200;
  - profundidad: 2, 3, 4, 6, 8, 10, 12 y sin límite;
  - criterio: Gini o entropía;
  - en total, 128 combinaciones.
- **Heatmap:** uno por criterio. El eje X es el número de árboles, el eje Y la profundidad y cada celda el F1.
  - El recuadro negro marca el mejor resultado: 150 árboles, profundidad 12, entropía, F1 = 0,702.
  - El recuadro rojo marca la configuración elegida.
- **Regla de selección:** si una configuración con menos árboles queda a menos de 0,01 del mejor F1, se elige la de menos árboles.
  - **Elegida:** 10 árboles, profundidad 8, Gini, F1 = 0,701.
  - **Costo:** entrena en 0,13 s, frente a 2,0 s del mejor; es unas 16 veces más rápida con el mismo F1.
- **MLflow:** las 128 combinaciones quedan registradas con sus parámetros y su F1. Se guardan en `mlruns/`, que no se sube a GitHub.
- **Modelo final:** se entrena con todo octubre–junio y se guarda en `resultados/modeloRandomForest.pickle`.

### Fase 4 · Comparación de modelos

SVM y red neuronal usan un `Pipeline` con `StandardScaler`, porque necesitan las variables en la misma escala. Se optimizan con la misma validación y se evalúan con el mismo conjunto de prueba.

| Modelo | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0,855 | 0,736 | 0,773 | 0,754 |
| **SVM** | **0,858** | 0,740 | **0,777** | **0,758** |
| Red neuronal | 0,833 | **0,743** | 0,636 | 0,686 |

**Conclusión:** el SVM gana por muy poco (0,004 de F1); el Random Forest queda prácticamente igual usando solo 10 árboles.

---

## 3. Parte 3 · Interpretabilidad (`parte3_interpretabilidad.ipynb`)

- **Fase 1 · Carga:** carga el modelo guardado (pickle) y el dataset que generó la parte 2, y comprueba el F1 en prueba (0,754).
- **Fase 2 · Variables:** son 20 predictoras, cada una con su descripción.
- **Fase 3 · Importancia:** barras horizontales con el score de cada variable, ordenadas de mayor a menor. El score indica cuánto reduce la impureza la variable en el bosque; todos suman 1.
  - **Top 3:** `dia_semana` (0,2965), `fin_de_semana` (0,1480) y `media_mismo_dia_rel` (0,0717).
- **Fase 4 · Árbol:** se dibuja el primer árbol del bosque, con sus 3 primeros niveles. Cada nodo muestra la condición de división, la impureza, las muestras y la clase predicha.
- **Fase 5 · Predicciones:** la función `predecirDemanda(producto, fecha)` imprime los datos de entrada, la clase predicha, la probabilidad y la clase real. Es la misma idea que `predecirNuevoCliente` del cuaderno de referencia.
  - **Caso 1 · Pan de Molde, sábado 04-07-2026:** predicción ALTA con probabilidad 0,801; la venta real fue NORMAL (44). Es un falso positivo.
  - **Caso 2 · Pan de Molde, miércoles 01-07-2026:** predicción NORMAL con probabilidad de Alta 0,013; la venta real fue NORMAL (42). Es un acierto.
  - **SHAP:** muestra qué variables subieron (rojo) o bajaron (azul) la probabilidad en cada caso. En el sábado pesan `dia_semana` y `fin_de_semana`.

**Conclusión:** el modelo decide sobre todo por el **día de la semana** y por las **ventas de ese mismo día en semanas anteriores**.

---

## 4. Archivos del proyecto

| Archivo | Para qué |
|---|---|
| `parte1_ganancia_informacion.ipynb` | Parte 1 ejecutada |
| `parte2_finetuning_comparacion.ipynb` | Parte 2 ejecutada |
| `parte3_interpretabilidad.ipynb` | Parte 3 ejecutada |
| `informe_practica4.pdf` | Documento final: las tres partes, sin código |
| `parteN_*.pdf` | PDF de cada parte |
| `figuras/` | 7 figuras (prefijos p1_, p2_, p3_) |
| `resultados/` | Modelo optimizado (pickle) y comparación de modelos (CSV) |

**Orden de ejecución:** la parte 1 es independiente; la parte 2 debe ejecutarse antes que la 3.

---

## 5. Preguntas probables en la exposición

- **¿Por qué validación temporal y no aleatoria?** Mezclar fechas permitiría entrenar con el futuro para predecir el pasado, y el resultado saldría optimista.
- **¿Por qué F1 y no accuracy?** La clase Alta es solo el 25 %. Un modelo que siempre dijera "Normal" tendría 75 % de accuracy sin servir para nada.
- **¿Por qué 10 árboles y no 200?** Con 10 árboles el F1 (0,701) queda a menos de 0,01 del mejor (0,702, con 150 árboles), y entrenar es unas 16 veces más rápido.
- **¿Por qué gana el SVM si la práctica es de Random Forest?** La diferencia es de 0,004 de F1, prácticamente igual. Se reporta tal cual porque no se deben maquillar los resultados.
- **¿La importancia indica causalidad?** No. Indica qué variables usa el modelo, no qué provoca las ventas.
- **¿Por qué el caso 1 es un error?** Los casos se eligen con una regla fija. Explicar una predicción no garantiza que sea correcta, y mostrar el error es más honesto.
