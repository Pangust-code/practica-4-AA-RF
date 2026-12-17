"""Funciones compartidas por los cuadernos de las partes 2 y 3.

Carga los CSV, construye las 20 variables predictoras y la variable objetivo,
y ejecuta la validación cruzada temporal sin fuga de información.
"""
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

RAIZ = Path(__file__).resolve().parent
SEMILLA = 42
CORTE_PRUEBA = pd.Timestamp("2026-07-01")  # prueba: julio-septiembre de 2026
N_PLIEGUES = 5
CLASES = ["Normal", "Alta"]

VARIABLES = [
    # Calendario
    "dia_semana", "fin_de_semana", "feriado", "dia_mes", "dias_a_fin_mes",
    # Ventas anteriores, divididas por la venta media del producto
    "venta_ayer_rel", "venta_lag2_rel", "venta_lag3_rel", "venta_hace_7_rel", "venta_hace_14_rel",
    "media_3_rel", "media_7_rel", "media_14_rel", "media_28_rel",
    "std_7_rel", "max_7_rel", "tendencia_7_28", "media_mismo_dia_rel",
    # Stock del día anterior y tipo de producto
    "stock_ayer_rel", "vende_por_kg",
]


def cargar_datos():
    """Devuelve las ventas diarias ordenadas, con la unidad de cada producto."""
    ventas = pd.read_csv(RAIZ / "data/sales_history.csv", parse_dates=["fecha_venta"])
    inventario = pd.read_csv(RAIZ / "data/inventory.csv")
    assert not ventas.duplicated(["product_id", "fecha_venta"]).any()
    assert ventas[["cantidad_vendida", "stock_en_momento"]].notna().all().all()
    ventas = ventas.merge(inventario[["product_id", "categoria", "unidad"]], on="product_id")
    return ventas.sort_values(["product_id", "fecha_venta"]).reset_index(drop=True)


def _rezagos(ventas):
    """Variables que solo usan días anteriores; no dependen del corte."""
    g = ventas.groupby("product_id")
    v = g.cantidad_vendida
    previo = lambda f: v.transform(lambda s: f(s.shift(1)))
    r = pd.DataFrame(index=ventas.index)
    fecha = ventas.fecha_venta
    feriados = holidays.Ecuador(years=sorted(fecha.dt.year.unique()))
    r["dia_semana"] = fecha.dt.day_of_week
    r["fin_de_semana"] = (fecha.dt.day_of_week >= 5).astype(int)
    r["feriado"] = fecha.dt.date.map(lambda d: int(d in feriados))
    r["dia_mes"] = fecha.dt.day
    r["dias_a_fin_mes"] = fecha.dt.days_in_month - fecha.dt.day
    for k, nombre in [(1, "venta_ayer"), (2, "venta_lag2"), (3, "venta_lag3"),
                      (7, "venta_hace_7"), (14, "venta_hace_14")]:
        r[nombre] = v.shift(k)
    for w in (3, 7, 14, 28):
        r[f"media_{w}"] = previo(lambda s, w=w: s.rolling(w).mean())
    r["std_7"] = previo(lambda s: s.rolling(7).std())
    r["max_7"] = previo(lambda s: s.rolling(7).max())
    r["media_mismo_dia"] = sum(v.shift(k) for k in (7, 14, 21, 28)) / 4
    r["stock_ayer"] = g.stock_en_momento.shift(1)
    r["vende_por_kg"] = (ventas.unidad == "kg").astype(int)
    return r


def preparar(ventas, corte):
    """Construye X e y usando medias y umbrales calculados solo con fechas < corte.

    - Clase 1 (Alta): venta mayor al percentil 75 del producto antes del corte.
    - Las variables *_rel dividen por la venta media del producto antes del corte.
    Se descartan las filas sin 28 días de historial.
    """
    hist = ventas[ventas.fecha_venta < corte]
    st = hist.groupby("product_id").cantidad_vendida.agg(
        media="mean", umbral=lambda s: s.quantile(0.75))
    media = ventas.product_id.map(st["media"])
    r = _rezagos(ventas)
    X = pd.DataFrame(index=ventas.index)
    for c in VARIABLES:
        if c.endswith("_rel"):
            X[c] = r[c[:-4]] / media
        elif c == "tendencia_7_28":
            X[c] = r["media_7"] / r["media_28"]
        else:
            X[c] = r[c]
    y = (ventas.cantidad_vendida > ventas.product_id.map(st["umbral"])).astype(int)
    ok = X.notna().all(axis=1)
    return X[ok], y[ok], st


def division_final(ventas):
    """Entrenamiento (oct-2025 a jun-2026) y prueba (jul-sep 2026)."""
    X, y, st = preparar(ventas, CORTE_PRUEBA)
    tr = ventas.loc[X.index, "fecha_venta"] < CORTE_PRUEBA
    return X[tr], X[~tr], y[tr], y[~tr], st


def pliegues_temporales(ventas, n=N_PLIEGUES):
    """Validación cruzada de ventana creciente sobre las fechas de entrenamiento.

    En cada pliegue los umbrales y las medias se recalculan solo con las
    fechas de entrenamiento del pliegue: la validación nunca los influye.
    Devuelve una lista de (X_tr, y_tr, X_va, y_va).
    """
    X_all, _, _ = preparar(ventas, CORTE_PRUEBA)
    fechas = np.sort(ventas.loc[X_all.index, "fecha_venta"].unique())
    fechas = fechas[fechas < CORTE_PRUEBA]
    bloques = np.array_split(fechas, n + 1)
    salida = []
    for i in range(1, n + 1):
        inicio_va, fin_va = bloques[i][0], bloques[i][-1]
        X, y, _ = preparar(ventas, inicio_va)
        f = ventas.loc[X.index, "fecha_venta"]
        tr, va = f < inicio_va, (f >= inicio_va) & (f <= fin_va)
        salida.append((X[tr], y[tr], X[va], y[va]))
    return salida


def evaluar_cv(modelo, pliegues):
    """F1 de la clase Alta en cada pliegue de validación."""
    puntajes = []
    for Xtr, ytr, Xva, yva in pliegues:
        m = clone(modelo).fit(Xtr, ytr)
        puntajes.append(f1_score(yva, m.predict(Xva), zero_division=0))
    return np.array(puntajes)
