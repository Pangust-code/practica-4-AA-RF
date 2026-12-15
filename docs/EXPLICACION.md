# Guía para defender la práctica

**Integrantes:** Daniel Guanga, Alex Guamán y Cinthya Ramón.
Esta guía es apoyo para la exposición; no forma parte del código del notebook.

## Orden sugerido
1. Problema y datos.
2. Modelo, validación y resultados.
3. Importancia de variables y árbol.
4. Dos predicciones con SHAP.
5. Conclusiones y limitaciones.

## 1. ¿Qué problema resolvimos?
> Clasificamos si la venta diaria de un producto será normal o alta usando calendario y ventas anteriores. Después explicamos qué variables influyeron en la decisión.

Hay 3650 registros de diez productos, de octubre de 2025 a septiembre de 2026.
No afirmar que los datos están auditados o que se comprobó su origen empresarial.
Demanda alta significa venta **mayor** al percentil 75 del producto calculado en entrenamiento;
el valor igual al umbral sigue siendo normal. No significa necesariamente falta de stock.

## 2. ¿Por qué Random Forest?
> Combina 100 árboles y promedia sus probabilidades. La aleatoriedad de las muestras y de las variables ayuda a que los árboles no aprendan exactamente lo mismo.

No decir que un solo árbol representa todas las decisiones del bosque.
No se necesita GPU ni un modelo fundacional para cumplir esta parte.

## 3. ¿Cómo evitamos usar información futura?
- Entrenamiento interno: antes de abril de 2026.
- Validación para seleccionar parámetros: abril–junio.
- Entrenamiento final: octubre–junio, descontando filas sin 28 días de historial.
- Prueba final: julio–septiembre, 920 observaciones.
- Los umbrales y medias se recalculan con el entrenamiento de cada etapa.
- Los rezagos usan únicamente ventas anteriores a la fecha predicha.
- No se utilizan stock_actual, fecha_expiracion ni stock_en_momento como predictores.

La evaluación es un día adelante con ventas anteriores conocidas; no un pronóstico recursivo de tres meses.
Cada producto tiene un registro diario: por eso siete filas anteriores equivalen a siete días.

## 4. ¿Qué variables utilizamos?
Día de la semana, mes, día del mes, venta de ayer, venta de hace siete días,
media de siete días y media de 28 días. Las cuatro variables de ventas se dividen
por la media del producto en entrenamiento: 1 significa el promedio y 1,2 un 20 % más.
Así no mezclamos directamente kg y unidades. Lunes=0 y domingo=6.

## 5. ¿Cómo optimizamos?
> Probamos cuatro combinaciones: Gini/entropía y profundidad 3/6. Elegimos por F1 en validación, no por los resultados de prueba.

El modelo seleccionado tiene 100 árboles, **entropía y profundidad 6**.
F1 en prueba: base ≈ **0,693**; seleccionado ≈ **0,706**.
Estos son los resultados finales simplificados: no usar métricas de versiones anteriores.

- Accuracy: fracción total de aciertos, aproximadamente 0,85.
- Precision de clase alta: proporción de alertas altas que fueron correctas, aproximadamente 0,80.
- Recall de clase alta: proporción de días altos detectados, aproximadamente 0,63.
- F1 combina precision y recall: no es una probabilidad ni equivale a accuracy.
- El modelo todavía deja sin detectar parte de los días altos.

## 6. ¿Cómo explicar la importancia?
> La variable más importante globalmente es el día de la semana, con score MDI aproximado de 0,415.

MDI mide la reducción media ponderada de impureza en el bosque. Los scores suman 1.
Un score de 0,415 no significa 41,5 % de exactitud ni que el día cause la demanda.
Variables correlacionadas pueden repartirse importancia y MDI puede favorecer variables con más puntos de corte.
El gráfico muestra las variables de mayor a menor, con su score al lado.

## 7. ¿Cómo leer el árbol?
Empezar arriba. Si se cumple la condición, ir a la izquierda; si no, a la derecha.
El primer corte es venta_hace_7_rel ≤ 1,194. Es una cantidad relativa, no 1,194 unidades vendidas.
Cada nodo muestra condición, entropía, muestras, distribución por clase y clase mayoritaria.
El color identifica la clase mayoritaria. Entropía próxima a cero significa mayor pureza.

Se dibuja el árbol cero, fijado sin elegirlo por sus aciertos en prueba.
Solo se muestran los primeros niveles: los puntos suspensivos indican continuación.
En bootstrap una observación puede repetirse: samples y la suma de value no tienen por qué coincidir.
El ranking es del bosque completo; no todas sus variables deben aparecer primero en este árbol.

## 8. ¿Cómo explicar los dos casos?
### Caso normal
Pan de Molde Blanco, 1 de julio de 2026.
P(alta) ≈ **0,065**, frente a una base ≈ **0,243**; predice normal y acierta.
El día de la semana, la venta de hace siete días y la venta de ayer reducen esa probabilidad.

### Caso alto
Pan de Molde Blanco, 4 de julio de 2026.
P(alta) ≈ **0,552**; predice alta, pero la clase observada es normal: **falso positivo**.
El día de la semana aumenta la probabilidad; otras variables compensan parcialmente ese aumento.

> SHAP explica por qué el modelo produjo su respuesta; no demuestra que la respuesta sea correcta.

En la cascada, rojo aumenta P(alta) y azul la reduce.
La base más todas las contribuciones es la probabilidad final.
Un aporte +0,10 significa diez puntos porcentuales, no 10 % más ventas.
Los dos casos se eligieron por su clase predicha, no para presumir exactitud.

## 9. ¿Qué hace la función de predicción?
Recibe producto conocido, fecha y al menos 28 ventas previas ordenadas.
Devuelve clase, probabilidad, variables y explicación SHAP.
No está preparada para productos nuevos sin estadísticas de entrenamiento.

## 10. ¿Qué concluye el ejercicio de ganancia de información?
El padre tiene (30,100). A divide en (10,50)/(20,50); B en (15,40)/(15,60).
La ganancia es impureza del padre menos impureza ponderada de los hijos.
A gana con Gini (0,007044 frente a 0,002582) y entropía (0,014582 frente a 0,005204).
El error de clasificación empata en cero porque la clase mayoritaria no cambia.
No comparar directamente escalas de Gini y entropía: comparar escenarios con la misma medida.

## Cierre sugerido
> Cumplimos el ranking de importancia con scores, mostramos un árbol del bosque y explicamos dos predicciones distintas. El modelo mejora modestamente respecto al base, pero aún comete errores. La interpretación ayuda a comprenderlos; antes de usarlo para decisiones de inventario necesitamos nuevos periodos y datos de precios, promociones y disponibilidad.

## Antes de presentar
- Abrir el HTML descargado, no confiar en la vista previa de GitHub.
- Tener visibles el ranking, el árbol y los dos casos.
- Usar las métricas del notebook actual.
- Reconocer el falso positivo sin ocultarlo.
- Entregar HTML e IPYNB; el modelo fundacional es opcional.
