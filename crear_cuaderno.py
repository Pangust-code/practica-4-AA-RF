"""Genera practica4_random_forest.ipynb a partir de las celdas definidas abajo.

Uso: python crear_cuaderno.py  (luego ejecutar el cuaderno con nbconvert)
"""
import json
from pathlib import Path

celdas = []


def md(texto):
    celdas.append(("markdown", texto.strip("\n")))


def code(texto):
    celdas.append(("code", texto.strip("\n")))


# ---------------------------------------------------------------- portada
md(r"""
# Práctica 4: Árboles de decisión, Random Forest y explicación de predicciones

**Aprendizaje Automático · Universidad Politécnica Salesiana** · Docente: Ing. Remigio Hurtado

Contenido del cuaderno:

1. **Ejercicio de árboles de decisión**: ganancia de información (IG) con tres medidas de impureza (entropía, Gini y error de clasificación) y elección del mejor escenario.
2. **Random Forest (RF)** sobre los datos públicos de ventas de Corporación Favorita (Kaggle): clasificar si una familia de productos tendrá **demanda alta** en una tienda en un día dado.
   - Desarrollo y optimización del modelo.
   - Explicación de predicciones: importancia de variables de mayor a menor, un árbol del bosque, SHAP y la ruta de decisión.
   - Función de predicción aplicada a dos casos de clases distintas.
   - Explicación en lenguaje natural (opcional, con un modelo fundacional).
3. Conclusiones y referencias en formato APA.
""")

code(r"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.tree import export_text, plot_tree

warnings.filterwarnings("ignore", category=FutureWarning)
FIG = Path("figuras"); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
SEMILLA = 42
""")

# ---------------------------------------------------------------- parte 1
md(r"""
## 1. Ejercicio de árboles de decisión: maximizar la ganancia de información

Un árbol elige en cada nodo la división que **maximiza la ganancia de información**:

$$IG(D_p, f) = I(D_p) - \sum_{j=1}^{m} \frac{N_j}{N_p} I(D_j)$$

donde $I$ es una medida de impureza, $D_p$ el nodo padre y $D_j$ los nodos hijos. Para dos clases se usan:

| Medida | Fórmula | Máximo (clases 50/50) |
|---|---|---|
| Entropía | $I_H = -\sum_i p_i \log_2 p_i$ | 1 |
| Gini | $I_G = 1 - \sum_i p_i^2$ | 0,5 |
| Error de clasificación | $I_E = 1 - \max_i p_i$ | 0,5 |

**Enunciado** (Raschka, 2017, pp. 93-94): el nodo padre tiene 80 muestras, **40 de la clase 1 y 40 de la clase 2**. Se comparan dos divisiones posibles:

- **Escenario A**: hijo izquierdo (30, 10) y hijo derecho (10, 30).
- **Escenario B**: hijo izquierdo (20, 40) y hijo derecho (20, 0).

¿Qué escenario maximiza la ganancia de información según cada medida?
""")

code(r"""
def entropia(conteos):
    p = np.asarray(conteos, dtype=float) / np.sum(conteos)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def gini(conteos):
    p = np.asarray(conteos, dtype=float) / np.sum(conteos)
    return float(1 - (p ** 2).sum())

def error_clasificacion(conteos):
    p = np.asarray(conteos, dtype=float) / np.sum(conteos)
    return float(1 - p.max())

MEDIDAS = {"Entropía": entropia, "Gini": gini, "Error de clasificación": error_clasificacion}

def ganancia_informacion(padre, hijos, impureza):
    # IG = I(padre) - suma ponderada de I(hijos)
    n_padre = sum(padre)
    ponderada = sum(sum(h) / n_padre * impureza(h) for h in hijos)
    return impureza(padre) - ponderada

padre = (40, 40)
escenarios = {"A": [(30, 10), (10, 30)], "B": [(20, 40), (20, 0)]}

filas = []
for esc, hijos in escenarios.items():
    for nombre, f in MEDIDAS.items():
        filas.append({"Escenario": esc, "Medida": nombre,
                      "I(padre)": f(padre),
                      "I(hijo izq.)": f(hijos[0]), "I(hijo der.)": f(hijos[1]),
                      "IG": ganancia_informacion(padre, hijos, f)})
tabla_ig = pd.DataFrame(filas)
display(tabla_ig.round(4))
display(tabla_ig.pivot(index="Medida", columns="Escenario", values="IG").round(4))
""")

md(r"""
Desarrollo del cálculo con **entropía** para el escenario B (los demás se calculan igual en la tabla):

- $I_H(padre) = -(0{,}5\log_2 0{,}5 + 0{,}5\log_2 0{,}5) = 1$
- Hijo izquierdo (20, 40): $p = (1/3, 2/3)$ → $I_H = 0{,}918$
- Hijo derecho (20, 0): nodo puro → $I_H = 0$
- $IG_B = 1 - \frac{60}{80}(0{,}918) - \frac{20}{80}(0) = 0{,}311$

Para el escenario A: cada hijo (30, 10) tiene $I_H = 0{,}811$, por tanto $IG_A = 1 - 0{,}811 = 0{,}189$.
""")

code(r"""
# Figura 1: árboles de ambos escenarios con su impureza y la IG obtenida por medida
def dibujar_escenario(ax, nombre, hijos):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    caja = dict(boxstyle="round,pad=0.5", fc="#deebf7", ec="#1f77b4")
    hoja = dict(boxstyle="round,pad=0.5", fc="#fdebd0", ec="#e67e22")
    ax.text(5, 8.5, f"Padre\n{padre[0]} | {padre[1]}\nH=1,000  G=0,500  E=0,500",
            ha="center", va="center", bbox=caja, fontsize=9)
    for x, h, lado in [(2.3, hijos[0], "izq."), (7.7, hijos[1], "der.")]:
        ax.annotate("", xy=(x, 4.6), xytext=(5, 7.2), arrowprops=dict(arrowstyle="->"))
        ax.text(x, 3.6, f"Hijo {lado}\n{h[0]} | {h[1]}\nH={entropia(h):.3f}  G={gini(h):.3f}"
                f"  E={error_clasificacion(h):.3f}", ha="center", va="center", bbox=hoja, fontsize=8.5)
    ig = [ganancia_informacion(padre, hijos, f) for f in MEDIDAS.values()]
    ax.text(5, 0.7, f"IG: entropía={ig[0]:.3f} | Gini={ig[1]:.3f} | error={ig[2]:.3f}",
            ha="center", fontsize=9, weight="bold")
    ax.set_title(f"Escenario {nombre}", fontsize=12)

fig, ejes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, (nombre, hijos) in zip(ejes, escenarios.items()):
    dibujar_escenario(ax, nombre, hijos)
plt.tight_layout(); plt.savefig(FIG / "01_escenarios_ig.png", dpi=200); plt.show()
""")

code(r"""
# Figura 2: comparación de IG por medida y curvas de impureza en función de p(clase 1)
piv = tabla_ig.pivot(index="Medida", columns="Escenario", values="IG")
fig, ejes = plt.subplots(1, 2, figsize=(12, 3.8))
barras = piv.plot(kind="bar", ax=ejes[0], color=["#9ecae1", "#1f77b4"], rot=0)
for c in ejes[0].containers:
    ejes[0].bar_label(c, fmt="%.3f", fontsize=8)
ejes[0].set(title="Ganancia de información por escenario", ylabel="IG", xlabel="")

p = np.linspace(0.001, 0.999, 300)
ejes[1].plot(p, [entropia((x, 1 - x)) for x in p], label="Entropía")
ejes[1].plot(p, [entropia((x, 1 - x)) / 2 for x in p], "--", label="Entropía (escalada)")
ejes[1].plot(p, [gini((x, 1 - x)) for x in p], label="Gini")
ejes[1].plot(p, [error_clasificacion((x, 1 - x)) for x in p], label="Error de clasificación")
ejes[1].set(title="Medidas de impureza (2 clases)", xlabel="p(clase 1)", ylabel="Impureza")
ejes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "02_ig_e_impurezas.png", dpi=200); plt.show()
""")

md(r"""
### Conclusión del ejercicio

| Medida | IG escenario A | IG escenario B | Mejor |
|---|---|---|---|
| Error de clasificación | 0,250 | 0,250 | Empate |
| Gini | 0,125 | 0,167 | **B** |
| Entropía | 0,189 | 0,311 | **B** |

- El **error de clasificación no distingue** entre los dos escenarios: ambos dejan el mismo número de muestras mal clasificadas (20 de 80). Es poco sensible a cambios en las probabilidades de los nodos y por eso no se recomienda para hacer crecer un árbol.
- **Gini y entropía prefieren el escenario B**, porque crea un nodo **puro** (20, 0) que ya no necesita más divisiones. Estas medidas son cóncavas (figura 2) y premian los nodos con probabilidades extremas.
- La entropía produce la mayor diferencia (0,311 frente a 0,189), así que es la medida más sensible de las tres. Gini da la misma decisión con un cálculo algo más barato (no usa logaritmos).

**Mejor escenario: B**, con la máxima ganancia de información según entropía (IG = 0,311) y Gini (IG = 0,167). Estas dos medidas son las que se prueban como `criterion` del Random Forest en la sección siguiente.
""")

# ---------------------------------------------------------------- parte 2: datos
md(r"""
## 2. Random Forest: ¿un día tendrá demanda alta?

### 2.1 Datos y problema

Datos públicos de **Corporación Favorita** (Ecuador), competencia de Kaggle *Store Sales - Time Series Forecasting*: ventas diarias de 54 tiendas y 33 familias de productos, del 1 de enero de 2013 al 15 de agosto de 2017. Archivos usados:

| Archivo | Contenido |
|---|---|
| `train.csv` | Venta diaria por tienda y familia (`sales`) y número de artículos en promoción (`onpromotion`) |
| `stores.csv` | Ciudad, provincia, tipo (A-E) y clúster de cada tienda |
| `oil.csv` | Precio diario del petróleo (Ecuador depende de su exportación) |
| `holidays_events.csv` | Feriados nacionales, regionales y locales, y eventos (terremoto de 2016, Mundial, Black Friday...) |

Se usa el periodo **2016-01-01 a 2017-08-15** (unas 600 fechas por serie).

**Variable objetivo (clasificación binaria)**: `demanda_alta = 1` si la venta del día supera el **percentil 75** de esa misma serie (tienda + familia) en el periodo de entrenamiento; si no, `0` (demanda normal). El umbral es por serie porque una tienda grande vende cientos de veces más que una pequeña. Para el negocio, un día de demanda alta significa reforzar el abastecimiento de esa familia en esa tienda.

**Variables de entrada**: solo información conocida antes de que termine el día: calendario, feriados, promociones del día (se planifican con anticipación), precio del petróleo, características de la tienda y ventas de días anteriores **relativas a la media de la serie**.
""")

code(r"""
DATA = Path("data")
INICIO, FIN_TRAIN, FIN = pd.Timestamp("2016-01-01"), pd.Timestamp("2017-07-01"), pd.Timestamp("2017-08-15")
CARGA_DESDE = INICIO - pd.Timedelta(days=40)   # margen para calcular los rezagos de 28 días

ventas = pd.read_csv(DATA / "train.csv", parse_dates=["date"])
ventas = ventas[ventas["date"] >= CARGA_DESDE].drop(columns="id")
tiendas = pd.read_csv(DATA / "stores.csv")
petroleo = pd.read_csv(DATA / "oil.csv", parse_dates=["date"])
feriados = pd.read_csv(DATA / "holidays_events.csv", parse_dates=["date"])
print(ventas.shape, ventas["date"].min().date(), "->", ventas["date"].max().date())
print(f"{ventas['store_nbr'].nunique()} tiendas | {ventas['family'].nunique()} familias")
display(ventas.tail(3)); display(tiendas.head(3)); display(feriados.head(3))
""")

code(r"""
# Precio del petróleo para todas las fechas (fines de semana sin cotización -> último valor conocido)
fechas = pd.date_range(CARGA_DESDE, FIN + pd.Timedelta(days=30))
PETROLEO = petroleo.set_index("date")["dcoilwtico"].reindex(fechas).ffill().bfill()

# Feriados efectivos: un feriado "trasladado" no se descansa ese día; Transfer/Bridge/Additional sí
f = feriados[(~feriados["transferred"]) & feriados["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"])]
FER_NACIONAL = set(f.loc[f["locale"] == "National", "date"])
FER_REGIONAL = set(zip(f.loc[f["locale"] == "Regional", "date"], f.loc[f["locale"] == "Regional", "locale_name"]))
FER_LOCAL = set(zip(f.loc[f["locale"] == "Local", "date"], f.loc[f["locale"] == "Local", "locale_name"]))
EVENTOS = set(feriados.loc[feriados["type"] == "Event", "date"])
TIPOS_TIENDA = {t: i for i, t in enumerate(sorted(tiendas["type"].unique()))}
FAMILIAS = {fa: i for i, fa in enumerate(sorted(ventas["family"].unique()))}
INFO_TIENDA = tiendas.set_index("store_nbr")

def variables_contexto(df):
    # df: columnas date, store_nbr, family, onpromotion. Devuelve calendario, feriados, tienda, promo y petróleo
    d = df["date"]
    tienda = INFO_TIENDA.loc[df["store_nbr"]]
    X = pd.DataFrame(index=df.index)
    X["dia_semana"] = d.dt.day_of_week
    X["dia_mes"] = d.dt.day
    X["mes"] = d.dt.month
    X["fin_de_semana"] = (d.dt.day_of_week >= 5).astype(int)
    X["dia_pago"] = ((d.dt.day == 15) | (d.dt.day == d.dt.days_in_month)
                     | (d.dt.day == 1) | (d.dt.day == 16)).astype(int)
    X["feriado_nacional"] = d.isin(FER_NACIONAL).astype(int)
    X["vispera_feriado"] = (d + pd.Timedelta(days=1)).isin(FER_NACIONAL).astype(int)
    X["feriado_local"] = [int((a, c) in FER_LOCAL or (a, e) in FER_REGIONAL)
                          for a, c, e in zip(d, tienda["city"], tienda["state"])]
    X["evento"] = d.isin(EVENTOS).astype(int)
    X["en_promocion"] = df["onpromotion"].values
    X["precio_petroleo"] = PETROLEO.reindex(d).values
    X["tipo_tienda"] = tienda["type"].map(TIPOS_TIENDA).values
    X["cluster_tienda"] = tienda["cluster"].values
    X["familia"] = df["family"].map(FAMILIAS).values
    return X
""")

code(r"""
ventas = ventas.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
serie = ["store_nbr", "family"]
hist = ventas[(ventas["date"] >= INICIO) & (ventas["date"] < FIN_TRAIN)]
stats = hist.groupby(serie)["sales"].agg(media="mean", umbral=lambda s: s.quantile(0.75),
                                         ceros=lambda s: (s == 0).mean())
stats["media_promo"] = hist.groupby(serie)["onpromotion"].mean()
# Se descartan series casi sin ventas (tiendas cerradas o familias que no se venden en esa tienda)
stats = stats[(stats["umbral"] > 0) & (stats["ceros"] < 0.2)]
print(f"Series útiles: {len(stats)} de {ventas.groupby(serie).ngroups}")

ventas = ventas.merge(stats[["media", "umbral", "media_promo"]], left_on=serie, right_index=True)
g = ventas.groupby(serie)["sales"]
X_all = variables_contexto(ventas)
X_all["promo_rel"] = ventas["onpromotion"] / (ventas["media_promo"] + 1)
X_all["venta_ayer_rel"] = g.shift(1) / ventas["media"]
X_all["venta_hace_7_rel"] = g.shift(7) / ventas["media"]
media_7 = g.transform(lambda s: s.shift(1).rolling(7).mean())
X_all["media_7_rel"] = media_7 / ventas["media"]
X_all["tendencia_7_28"] = media_7 / (g.transform(lambda s: s.shift(1).rolling(28).mean()) + 1e-6)
y_all = (ventas["sales"] > ventas["umbral"]).astype(int)

dentro = (ventas["date"] >= INICIO) & X_all.notna().all(axis=1)
datos = ventas[dentro].sort_values(["date", "store_nbr", "family"])
X, y = X_all.loc[datos.index], y_all.loc[datos.index]
VARIABLES = list(X.columns)
tr = datos["date"] < FIN_TRAIN
X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[~tr], y[~tr]
print(f"Variables: {len(VARIABLES)} | filas train {len(X_tr):,} | filas test {len(X_te):,}")
print(f"% días de demanda alta: train {100*y_tr.mean():.1f}% | test {100*y_te.mean():.1f}%")
X.head(3)
""")

md(r"""
- La división es **temporal**: entrenamiento del 1 de enero de 2016 al 30 de junio de 2017 y prueba del 1 de julio al 15 de agosto de 2017. La media y el umbral de cada serie se calculan solo con el entrenamiento, así el periodo de prueba no filtra información al modelo.
- Los rezagos usan la fila anterior de cada serie; las tiendas cierran el 25 de diciembre y ese día no aparece en los datos.
- Por costo de cómputo, la búsqueda de hiperparámetros usa una **muestra** de 60 000 filas del entrenamiento (ordenada por fecha) y el modelo final se entrena con 300 000 filas. La evaluación usa **todas** las filas del periodo de prueba.
""")

code(r"""
muestra_busq = X_tr.sample(60_000, random_state=SEMILLA).sort_index()
muestra_busq = X_tr.loc[datos.loc[muestra_busq.index].sort_values("date").index]
Xb, yb = muestra_busq, y_tr.loc[muestra_busq.index]
idx_final = X_tr.sample(300_000, random_state=SEMILLA).index
Xf, yf = X_tr.loc[idx_final], y_tr.loc[idx_final]
print(Xb.shape, Xf.shape)
""")

# ---------------------------------------------------------------- 2.2 modelo base
md(r"""
### 2.2 Modelo base

Un Random Forest con los valores por defecto de scikit-learn (100 árboles sin límite de profundidad). `class_weight="balanced"` compensa que solo un 25 % de los días es de demanda alta. Como referencia mínima se compara con una regla simple: "demanda alta si ayer la venta superó el umbral".
""")

code(r"""
def evaluar(nombre, modelo, X_e=X_te, y_e=y_te):
    prob = modelo.predict_proba(X_e)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {"modelo": nombre, "accuracy": accuracy_score(y_e, pred),
            "F1 (demanda alta)": f1_score(y_e, pred), "ROC-AUC": roc_auc_score(y_e, prob)}

rf_base = RandomForestClassifier(class_weight="balanced", random_state=SEMILLA, n_jobs=-1).fit(Xf, yf)

regla = (X_te["venta_ayer_rel"] * datos.loc[X_te.index, "media"] > datos.loc[X_te.index, "umbral"]).astype(int)
resultados = [{"modelo": "Regla: ayer fue alta", "accuracy": accuracy_score(y_te, regla),
               "F1 (demanda alta)": f1_score(y_te, regla), "ROC-AUC": roc_auc_score(y_te, regla)},
              evaluar("RF base", rf_base)]
pd.DataFrame(resultados).set_index("modelo").round(3)
""")

# ---------------------------------------------------------------- 2.3 optimización
md(r"""
### 2.3 Optimización del modelo

Primero se observa el efecto de dos hiperparámetros por separado (número de árboles y profundidad). Después se hace una búsqueda aleatoria (`RandomizedSearchCV`, 24 combinaciones) con **validación cruzada temporal** (`TimeSeriesSplit`, 4 particiones), optimizando el F1 de la clase "demanda alta". Entre los hiperparámetros se prueba el **criterio de impureza**: Gini o entropía, las dos medidas que ganaron en el ejercicio 1.
""")

code(r"""
n_arboles = [25, 50, 100, 200, 300]
oob = []
for n in n_arboles:
    m = RandomForestClassifier(n_estimators=n, oob_score=True, class_weight="balanced",
                               min_samples_leaf=5, random_state=SEMILLA, n_jobs=-1).fit(Xb, yb)
    oob.append(1 - m.oob_score_)

profundidades = [2, 4, 6, 8, 10, 14, 20, None]
f1_tr, f1_cv = [], []
cv = TimeSeriesSplit(n_splits=4)
for d in profundidades:
    m = RandomForestClassifier(n_estimators=100, max_depth=d, class_weight="balanced",
                               random_state=SEMILLA, n_jobs=-1)
    s_tr, s_va = [], []
    for i_tr, i_va in cv.split(Xb):
        m.fit(Xb.iloc[i_tr], yb.iloc[i_tr])
        s_tr.append(f1_score(yb.iloc[i_tr], m.predict(Xb.iloc[i_tr])))
        s_va.append(f1_score(yb.iloc[i_va], m.predict(Xb.iloc[i_va])))
    f1_tr.append(np.mean(s_tr)); f1_cv.append(np.mean(s_va))

fig, ejes = plt.subplots(1, 2, figsize=(12, 3.6))
ejes[0].plot(n_arboles, oob, "o-")
ejes[0].set(title="Error OOB según el número de árboles", xlabel="n_estimators", ylabel="Error OOB")
etq = [str(d) for d in profundidades]
ejes[1].plot(etq, f1_tr, "o-", label="train")
ejes[1].plot(etq, f1_cv, "s-", label="validación cruzada temporal")
ejes[1].set(title="F1 (demanda alta) según max_depth", xlabel="max_depth", ylabel="F1")
ejes[1].legend()
plt.tight_layout(); plt.savefig(FIG / "03_curvas_rf.png", dpi=200); plt.show()
""")

code(r"""
espacio = {
    "n_estimators": [100, 200],
    "criterion": ["gini", "entropy"],
    "max_depth": [8, 12, 16, 20],
    "min_samples_leaf": [5, 20, 50],
    "max_features": ["sqrt", 0.5],
}
busqueda = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=SEMILLA, n_jobs=-1),
    espacio, n_iter=24, scoring="f1", cv=TimeSeriesSplit(n_splits=4), random_state=SEMILLA,
    n_jobs=2, return_train_score=True)
busqueda.fit(Xb, yb)
print("Mejores hiperparámetros:", busqueda.best_params_)
print(f"F1 en validación cruzada: {busqueda.best_score_:.3f}")

cv_res = pd.DataFrame(busqueda.cv_results_)
cv_res[["param_criterion", "param_max_depth", "param_min_samples_leaf", "param_max_features",
        "param_n_estimators", "mean_train_score", "mean_test_score"]].sort_values(
    "mean_test_score", ascending=False).head(8).round(3)
""")

code(r"""
# Figura: F1 de validación de cada combinación probada, por criterio y profundidad
fig, ax = plt.subplots(figsize=(8, 3.6))
for crit, color, marca in [("gini", "#1f77b4", "o"), ("entropy", "#ff7f0e", "s")]:
    sub = cv_res[cv_res["param_criterion"] == crit]
    ax.scatter(sub["param_max_depth"].astype(int) + (0.3 if crit == "entropy" else -0.3),
               sub["mean_test_score"], color=color, marker=marca, label=crit, s=40)
mejor = busqueda.best_params_
ax.scatter(mejor["max_depth"], busqueda.best_score_, s=250, facecolors="none", edgecolors="red",
           lw=2, label="mejor combinación")
ax.set(title="RandomizedSearchCV: F1 de validación por criterio y profundidad",
       xlabel="max_depth", ylabel="F1 (CV temporal)", xticks=espacio["max_depth"])
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "04_busqueda_hiperparametros.png", dpi=200); plt.show()
""")

code(r"""
rf = RandomForestClassifier(class_weight="balanced", random_state=SEMILLA, n_jobs=-1,
                            **busqueda.best_params_).fit(Xf, yf)
resultados.append(evaluar("RF optimizado", rf))
tabla_modelos = pd.DataFrame(resultados).set_index("modelo").round(3)
display(tabla_modelos)
print(classification_report(y_te, rf.predict(X_te), target_names=["normal", "demanda alta"]))

fig, ejes = plt.subplots(1, 3, figsize=(15, 3.8))
tabla_modelos.plot(kind="bar", ax=ejes[0], rot=0, color=["#c6dbef", "#6baed6", "#08519c"])
ejes[0].set(title="Comparación en test (jul-ago 2017)", xlabel="", ylim=(0, 1)); ejes[0].legend(fontsize=7)
ConfusionMatrixDisplay.from_estimator(rf, X_te, y_te, display_labels=["normal", "alta"],
                                      cmap="Blues", ax=ejes[1], colorbar=False, values_format=",")
ejes[1].set_title("Matriz de confusión (RF optimizado)"); ejes[1].grid(False)
RocCurveDisplay.from_estimator(rf_base, X_te, y_te, name="RF base", ax=ejes[2])
RocCurveDisplay.from_estimator(rf, X_te, y_te, name="RF optimizado", ax=ejes[2])
ejes[2].plot([0, 1], [0, 1], "k--", lw=0.8); ejes[2].set_title("Curva ROC en test")
plt.tight_layout(); plt.savefig(FIG / "05_evaluacion_test.png", dpi=200); plt.show()
""")

# ---------------------------------------------------------------- 2.4 explicabilidad
md(r"""
### 2.4 Explicación del modelo y de sus predicciones

Se usan cuatro herramientas complementarias:

1. **Importancia de variables por impureza (MDI)**: cuánto reduce cada variable la impureza (Gini o entropía, según el criterio elegido), sumado en todos los nodos de todos los árboles. Se muestra **ordenada de mayor a menor con su score**.
2. **Importancia por permutación**: cuánto empeora el F1 en test al desordenar cada variable. Confirma el ranking anterior con datos no vistos.
3. **Un árbol del bosque**: se dibuja uno de los árboles para comprobar que las variables más importantes aparecen en las primeras divisiones.
4. **SHAP (TreeExplainer)**: la contribución de cada variable a **una predicción concreta**.
""")

code(r"""
CRITERIO = rf.criterion
imp = pd.Series(rf.feature_importances_, index=VARIABLES).sort_values(ascending=False)
std = pd.Series(np.std([a.feature_importances_ for a in rf.estimators_], axis=0), index=VARIABLES)[imp.index]

fig, ax = plt.subplots(figsize=(9, 6))
colores = ["#08519c" if i < 5 else "#9ecae1" for i in range(len(imp))]
barras = ax.barh(imp.index[::-1], imp.values[::-1], xerr=std.values[::-1], color=colores[::-1],
                 error_kw=dict(ecolor="gray", lw=0.8))
ax.bar_label(barras, labels=[f"{v:.3f}" for v in imp.values[::-1]], padding=4, fontsize=8)
ax.set(title=f"Importancia de variables del Random Forest (MDI, criterio = {CRITERIO})",
       xlabel="Score de importancia (reducción media de impureza)")
ax.set_xlim(0, imp.max() * 1.25)
plt.tight_layout(); plt.savefig(FIG / "06_importancia_variables.png", dpi=200); plt.show()
imp.round(4).to_frame("score MDI")
""")

code(r"""
X_perm = X_te.sample(15_000, random_state=SEMILLA)
perm = permutation_importance(rf, X_perm, y_te.loc[X_perm.index], scoring="f1", n_repeats=5,
                              random_state=SEMILLA, n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=VARIABLES).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 6))
orden = imp_perm.index[::-1]
barras = ax.barh(orden, imp_perm[orden], xerr=pd.Series(perm.importances_std, index=VARIABLES)[orden],
                 color="#fd8d3c", error_kw=dict(ecolor="gray", lw=0.8))
ax.bar_label(barras, labels=[f"{v:.3f}" for v in imp_perm[orden]], padding=4, fontsize=8)
ax.set(title="Importancia por permutación en test (caída del F1)", xlabel="Disminución media del F1")
plt.tight_layout(); plt.savefig(FIG / "07_importancia_permutacion.png", dpi=200); plt.show()

pd.DataFrame({"rank MDI": imp.rank(ascending=False).astype(int),
              "rank permutación": imp_perm.rank(ascending=False).astype(int)}).sort_values("rank MDI").head(8)
""")

md(r"""
#### Un árbol del bosque

El bosque tiene muchos árboles; se elige el que mejor F1 obtiene en una muestra de test y se dibujan sus **primeros niveles**. Cada nodo muestra la condición de división, la impureza (según el criterio elegido), la proporción de muestras y la clase mayoritaria. La raíz y los primeros niveles deben usar las variables más importantes de la figura anterior.
""")

code(r"""
f1_arboles = [f1_score(y_te.loc[X_perm.index], a.predict(X_perm.values)) for a in rf.estimators_]
idx_arbol = int(np.argmax(f1_arboles))
arbol = rf.estimators_[idx_arbol]
print(f"Árbol #{idx_arbol}: profundidad {arbol.get_depth()}, {arbol.get_n_leaves()} hojas, "
      f"F1 {f1_arboles[idx_arbol]:.3f} (bosque completo: {f1_score(y_te.loc[X_perm.index], rf.predict(X_perm)):.3f})")

fig, ax = plt.subplots(figsize=(22, 9))
plot_tree(arbol, feature_names=VARIABLES, class_names=["normal", "alta"], filled=True, rounded=True,
          max_depth=3, fontsize=8, impurity=True, proportion=True, ax=ax)
ax.set_title(f"Árbol #{idx_arbol} del Random Forest (primeros 3 niveles, criterio = {CRITERIO})", fontsize=14)
plt.tight_layout(); plt.savefig(FIG / "08_arbol_del_bosque.png", dpi=150); plt.show()

t = arbol.tree_
def variables_hasta(nodo=0, nivel=0, maxn=2, salida=None):
    salida = [] if salida is None else salida
    if nivel > maxn or t.children_left[nodo] == -1:
        return salida
    salida.append((nivel, VARIABLES[t.feature[nodo]]))
    variables_hasta(t.children_left[nodo], nivel + 1, maxn, salida)
    variables_hasta(t.children_right[nodo], nivel + 1, maxn, salida)
    return salida
usadas = pd.DataFrame(variables_hasta(), columns=["nivel", "variable"])
print("Variables en los niveles 0-2 del árbol:", sorted(set(usadas["variable"])))
print("Top 5 de importancia MDI del bosque:  ", list(imp.index[:5]))

raices = pd.Series([VARIABLES[a.tree_.feature[0]] for a in rf.estimators_]).value_counts()
raices.to_frame("n.º de árboles en que es la raíz")
""")

code(r"""
print(export_text(arbol, feature_names=VARIABLES, max_depth=3, decimals=2))
""")

md(r"""
#### SHAP: contribución de cada variable

Los valores SHAP reparten la probabilidad predicha entre las variables: el valor base es la probabilidad media del modelo y cada variable la sube (rojo) o la baja (azul). El gráfico resume 500 predicciones del periodo de prueba.
""")

code(r"""
explicador = shap.TreeExplainer(rf)
X_shap = X_te.sample(500, random_state=SEMILLA)
shap_test = explicador(X_shap)[:, :, 1]      # contribuciones a la clase "demanda alta"
shap.plots.beeswarm(shap_test, max_display=12, show=False)
plt.title("SHAP en test: impacto de cada variable en P(demanda alta)")
plt.tight_layout(); plt.savefig(FIG / "09_shap_resumen.png", dpi=200, bbox_inches="tight"); plt.show()
""")

# ---------------------------------------------------------------- 2.5 función de predicción
md(r"""
### 2.5 Función de predicción para un nuevo sample

`predecir_demanda` recibe datos que la empresa conoce antes del día: la tienda, la familia, la fecha, cuántos artículos estarán en promoción y las ventas de los 28 días anteriores. Construye las mismas variables del entrenamiento y devuelve la clase, la probabilidad y **las variables que más pesaron en esa predicción** (SHAP).
""")

code(r"""
STATS = stats

def construir_sample(tienda, familia, fecha, ventas_previas, en_promocion):
    v = np.asarray(ventas_previas, dtype=float)
    if len(v) < 28:
        raise ValueError("Se necesitan al menos 28 días de ventas previas")
    if (tienda, familia) not in STATS.index:
        raise ValueError("Serie sin historial suficiente en el entrenamiento")
    s = STATS.loc[(tienda, familia)]
    df = pd.DataFrame({"date": [pd.Timestamp(fecha)], "store_nbr": [tienda], "family": [familia],
                       "onpromotion": [en_promocion]})
    X = variables_contexto(df)
    X["promo_rel"] = en_promocion / (s["media_promo"] + 1)
    X["venta_ayer_rel"] = v[-1] / s["media"]
    X["venta_hace_7_rel"] = v[-7] / s["media"]
    X["media_7_rel"] = v[-7:].mean() / s["media"]
    X["tendencia_7_28"] = v[-7:].mean() / (v[-28:].mean() + 1e-6)
    return X[VARIABLES]

def predecir_demanda(tienda, familia, fecha, ventas_previas, en_promocion, modelo=rf, top=6):
    X_nuevo = construir_sample(tienda, familia, fecha, ventas_previas, en_promocion)
    prob = float(modelo.predict_proba(X_nuevo)[0, 1])
    exp = explicador(X_nuevo)[0, :, 1]
    contrib = (pd.DataFrame({"variable": VARIABLES, "valor": X_nuevo.iloc[0].values, "aporte SHAP": exp.values})
               .assign(abs=lambda d: d["aporte SHAP"].abs())
               .sort_values("abs", ascending=False).drop(columns="abs").head(top).reset_index(drop=True))
    info = INFO_TIENDA.loc[tienda]
    return {"serie": f"{familia} - tienda {tienda} ({info['city']}, tipo {info['type']})",
            "fecha": pd.Timestamp(fecha).date(),
            "clase": "DEMANDA ALTA" if prob >= 0.5 else "demanda normal",
            "probabilidad_alta": prob, "umbral": float(STATS.loc[(tienda, familia), "umbral"]),
            "valor_base": float(exp.base_values), "contribuciones": contrib, "explicacion": exp, "X": X_nuevo}

def mostrar(r):
    print(f"{r['serie']} | {r['fecha']} -> {r['clase']} (P(alta) = {r['probabilidad_alta']:.2f}; "
          f"alta = venta mayor que {r['umbral']:.1f})")
    display(r["contribuciones"].round(3))
""")

md(r"""
Se toman **dos casos reales del periodo de prueba**, uno de cada clase y de la **misma serie** (tienda + familia), para ver qué cambia entre un día y otro. El sample se arma solo con las ventas anteriores a la fecha, igual que se haría con un día futuro:

- **Caso 1**: el día de demanda alta con mayor probabilidad predicha.
- **Caso 2**: el día de demanda normal de esa misma serie con la menor probabilidad predicha.
""")

code(r"""
prob_te = pd.Series(rf.predict_proba(X_te)[:, 1], index=X_te.index)
idx_alta = prob_te[y_te == 1].idxmax()
misma_serie = ((datos.loc[X_te.index, "store_nbr"] == ventas.loc[idx_alta, "store_nbr"])
               & (datos.loc[X_te.index, "family"] == ventas.loc[idx_alta, "family"]))
idx_normal = prob_te[(y_te == 0) & misma_serie].idxmin()

def sample_desde_historial(idx):
    fila = ventas.loc[idx]
    prev = ventas[(ventas["store_nbr"] == fila["store_nbr"]) & (ventas["family"] == fila["family"])
                  & (ventas["date"] < fila["date"])]
    return dict(tienda=int(fila["store_nbr"]), familia=fila["family"], fecha=fila["date"],
                ventas_previas=prev["sales"].tail(28).tolist(), en_promocion=int(fila["onpromotion"])), fila

casos = {}
for nombre, idx in [("Caso 1", idx_alta), ("Caso 2", idx_normal)]:
    entrada, fila = sample_desde_historial(idx)
    casos[nombre] = predecir_demanda(**entrada)
    print(f"--- {nombre} (venta real: {fila['sales']:.1f}, clase real: {'alta' if y_all[idx] else 'normal'})")
    mostrar(casos[nombre])
""")

code(r"""
for i, (nombre, r) in enumerate(casos.items(), start=1):
    shap.plots.waterfall(r["explicacion"], max_display=10, show=False)
    plt.title(f"{nombre}: {r['fecha']} -> {r['clase']}, P(alta)={r['probabilidad_alta']:.2f}", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / f"10_shap_caso{i}.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md(r"""
#### Ruta de decisión de los casos en el árbol dibujado

Además de SHAP, se puede seguir el camino que recorre cada caso en el árbol de la figura anterior: cada condición es una pregunta que el árbol hace sobre las variables.
""")

code(r"""
def ruta_en_arbol(arbol, X_caso, max_pasos=8):
    t = arbol.tree_
    pasos = []
    for n in arbol.decision_path(X_caso.values).indices:
        if t.children_left[n] == -1:
            p = t.value[n][0] / t.value[n][0].sum()
            pasos.append(f"HOJA -> P(alta) = {p[1]:.2f}")
        elif len(pasos) < max_pasos:
            var, umbral = VARIABLES[t.feature[n]], t.threshold[n]
            valor = X_caso.iloc[0][var]
            pasos.append(f"{var} = {valor:.2f} {'<=' if valor <= umbral else '>'} {umbral:.2f}")
        elif pasos[-1] != "...":
            pasos.append("...")
    return pasos

for nombre, r in casos.items():
    print(f"{nombre} ({r['clase']}):")
    for paso in ruta_en_arbol(arbol, r["X"]):
        print("   ", paso)
""")

md(r"""
#### Un caso nuevo: el día siguiente al final de los datos

La función también sirve para un día que aún no ocurrió: el **16 de agosto de 2017** para bebidas (`BEVERAGES`) en la tienda 44 de Quito, suponiendo que se pone en promoción el doble de artículos de lo habitual.
""")

code(r"""
prev = ventas[(ventas["store_nbr"] == 44) & (ventas["family"] == "BEVERAGES")]
promo_doble = int(2 * STATS.loc[(44, "BEVERAGES"), "media_promo"])
caso3 = predecir_demanda(44, "BEVERAGES", "2017-08-16", prev["sales"].tail(28).tolist(), promo_doble)
mostrar(caso3)
""")

# ---------------------------------------------------------------- 2.6 LLM
md(r"""
### 2.6 Explicación en lenguaje natural (opcional: modelo fundacional)

Para que una persona del negocio entienda el resultado, la predicción y sus contribuciones SHAP se convierten en un párrafo. Hay dos versiones:

- **Plantilla** (siempre disponible, sin conexión): arma el texto con reglas.
- **Modelo fundacional (Claude)**: recibe la predicción, las variables más influyentes y el contexto del negocio, y redacta la explicación. Solo se ejecuta si hay credenciales de la API de Anthropic (`ant auth login` o la variable `ANTHROPIC_API_KEY`); si no, se usa la plantilla.

El modelo de lenguaje **no hace la predicción**: solo redacta lo que el Random Forest ya calculó, así que la decisión sigue siendo trazable.
""")

code(r"""
DESCRIPCION = {
    "venta_ayer_rel": "venta de ayer respecto a la media de la serie",
    "venta_hace_7_rel": "venta del mismo día de la semana pasada respecto a la media",
    "media_7_rel": "promedio de los últimos 7 días respecto a la media",
    "tendencia_7_28": "promedio de 7 días frente al de 28 días",
    "en_promocion": "artículos de la familia en promoción", "promo_rel": "promoción respecto a lo habitual",
    "dia_semana": "día de la semana (0 = lunes)", "dia_mes": "día del mes", "mes": "mes",
    "fin_de_semana": "es fin de semana", "dia_pago": "es día de pago (quincena o fin de mes)",
    "feriado_nacional": "es feriado nacional", "vispera_feriado": "es víspera de feriado",
    "feriado_local": "es feriado local o regional", "evento": "hay un evento especial",
    "precio_petroleo": "precio del petróleo (USD)", "tipo_tienda": "tipo de tienda (A=0 ... E=4)",
    "cluster_tienda": "clúster de la tienda", "familia": "familia de productos (código)",
}

def explicacion_plantilla(r):
    texto = (f"Para {r['serie']} el {r['fecha']}, el modelo predice {r['clase'].lower()} con una "
             f"probabilidad de {100*r['probabilidad_alta']:.0f}% (la probabilidad media del modelo es "
             f"{100*r['valor_base']:.0f}%). ")
    c = r["contribuciones"]
    for etiqueta, sub in [("La suben", c[c["aporte SHAP"] > 0]), ("La bajan", c[c["aporte SHAP"] < 0])]:
        if len(sub):
            texto += f"{etiqueta}: " + "; ".join(f"{DESCRIPCION.get(v, v)} = {x:.2f}"
                                                for v, x in zip(sub["variable"], sub["valor"])) + ". "
    return texto

def explicacion_llm(r):
    import anthropic
    contrib = "\n".join(f"- {DESCRIPCION.get(v, v)}: valor {x:.2f}, aporte SHAP {s:+.3f}"
                        for v, x, s in r["contribuciones"].itertuples(index=False))
    prompt = (f"Eres analista de abastecimiento de una cadena de supermercados en Ecuador. Un Random Forest "
              f"predijo si una familia de productos tendrá demanda alta en una tienda (venta mayor que el "
              f"percentil 75 histórico de esa serie, {r['umbral']:.1f}).\n"
              f"Serie: {r['serie']}\nFecha: {r['fecha']}\nPredicción: {r['clase']} (probabilidad "
              f"{100*r['probabilidad_alta']:.0f}%, media del modelo {100*r['valor_base']:.0f}%)\n"
              f"Variables más influyentes (un aporte SHAP positivo sube la probabilidad de demanda alta):\n{contrib}\n\n"
              "Explica en español, en un párrafo de 3 a 4 oraciones y sin tecnicismos, por qué el modelo llegó "
              "a esta predicción y qué acción de abastecimiento sugiere. No inventes datos.")
    respuesta = anthropic.Anthropic().messages.create(
        model="claude-opus-5-5", max_tokens=1024, output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}])
    if respuesta.stop_reason == "refusal":
        raise RuntimeError("El modelo no generó la explicación")
    return "".join(b.text for b in respuesta.content if b.type == "text")

def explicar(r):
    try:
        return "[Claude] " + explicacion_llm(r)
    except Exception as error:      # sin librería, sin credenciales o sin conexión
        return f"[Plantilla; LLM no disponible: {type(error).__name__}] " + explicacion_plantilla(r)

for nombre, r in {**casos, "Caso 3 (nuevo)": caso3}.items():
    print(f"{nombre}:\n{explicar(r)}\n")
""")

# ---------------------------------------------------------------- conclusiones
md(r"""
## 3. Conclusiones
""")

code(r"""
# Resumen numérico que respalda las conclusiones
fila_rf = tabla_modelos.loc["RF optimizado"]
print(f"Criterio elegido: {CRITERIO} | hiperparámetros: {busqueda.best_params_}")
print(f"Test (sep-nov 2026): accuracy {fila_rf['accuracy']:.3f}, F1 demanda alta {fila_rf['F1 (demanda alta)']:.3f}, "
      f"ROC-AUC {fila_rf['ROC-AUC']:.3f}")
print("Top 5 variables (MDI):", ", ".join(f"{v} ({s:.3f})" for v, s in imp.head(5).items()))
print("Top 5 variables (permutación):", ", ".join(imp_perm.index[:5]))
for nombre, r in casos.items():
    print(f"{nombre}: {r['serie']} {r['fecha']} -> {r['clase']} (P={r['probabilidad_alta']:.2f}); "
          f"variable principal: {r['contribuciones'].iloc[0]['variable']}")
""")

md(r"""
CONCLUSIONES_AQUI
""")

md(r"""
## 4. Referencias

Alexis Cook, DanB, inversion, & Ryan Holbrook. (2021). *Store sales - Time series forecasting* [Conjunto de datos]. Kaggle. https://www.kaggle.com/competitions/store-sales-time-series-forecasting

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32. https://doi.org/10.1023/A:1010933404324

Hurtado, R. (s. f.). *Data Science & AI Portfolio: Experiments, predictions and analysis* [Repositorio de GitHub]. https://github.com/Remigiohurtadoins/Data-Science-AI-Portfolio-Experiments-Predictions-and-Analysis

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. En *Advances in Neural Information Processing Systems 30* (pp. 4765-4774). Curran Associates.

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9

Molnar, C. (2022). *Interpretable machine learning: A guide for making black box models explainable* (2.ª ed.). https://christophm.github.io/interpretable-ml-book/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.

Raschka, S., & Mirjalili, V. (2017). *Python machine learning* (2.ª ed.). Packt Publishing.
""")

# ---------------------------------------------------------------- escribir
nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in celdas
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
destino = Path(__file__).with_name("practica4_random_forest.ipynb")
destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Cuaderno escrito en", destino)
