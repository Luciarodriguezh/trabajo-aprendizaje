"""Funciones compartidas por los notebooks de modelado (03 a 07).

Se guardan aquí para que todos los notebooks usen exactamente la misma
preparación de variables, las mismas métricas y la misma validación cruzada.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# Constantes del proyecto
RANDOM_STATE = 42
TARGET = "log_price"          # log(1 + precio); se deshace con expm1
GROUP = "host_id"             # los anuncios de un mismo anfitrión no se separan nunca
N_SPLITS = 5                  # pliegues de la validación cruzada agrupada

SCENARIOS = {"A": ["A"], "A+H": ["A", "H"], "A+H+B": ["A", "H", "B"]}

CATEGORICAL_ONEHOT = ["room_type", "property_type", "neighbourhood_group_cleansed"]
CATEGORICAL_TARGET = ["neighbourhood_cleansed"]   # 127 categorías: codificación por objetivo

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"


# Ingeniería de variables (transformaciones fila a fila: no aprenden nada de los datos)
# Para cada grupo: variables nuevas y variables originales a las que sustituyen.
REPLACE = {
    "A": {
        "add": ["huespedes_por_dormitorio", "huespedes_por_cama", "banos_por_huesped",
                "minimum_nights_avg_ntm_log", "maximum_nights_avg_ntm_log"],
        "remove": ["minimum_nights_avg_ntm", "maximum_nights_avg_ntm"],
    },
    "H": {
        "add": ["host_listings_count_log", "calculated_host_listings_count_log",
                "calculated_host_listings_count_entire_homes_log",
                "calculated_host_listings_count_private_rooms_log",
                "calculated_host_listings_count_shared_rooms_log",
                "pct_host_viviendas_completas", "host_antiguedad_meses", "usuario_antiguedad_meses"],
        "remove": ["host_listings_count", "calculated_host_listings_count",
                   "calculated_host_listings_count_entire_homes",
                   "calculated_host_listings_count_private_rooms",
                   "calculated_host_listings_count_shared_rooms",
                   "hosts_time_as_host_years", "hosts_time_as_host_months",
                   "hosts_time_as_user_years", "hosts_time_as_user_months"],
    },
    "B": {
        "add": ["number_of_reviews_log", "number_of_reviews_ltm_log", "number_of_reviews_l30d_log",
                "number_of_reviews_ly_log", "reviews_per_month_log"],
        "remove": ["number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d",
                   "number_of_reviews_ly", "reviews_per_month"],
    },
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea ratios, logaritmos y agregaciones. Solo usa columnas de la propia fila."""
    out = df.copy()
    # Ratios de capacidad
    out["huespedes_por_dormitorio"] = out["accommodates"] / out["bedrooms"].clip(lower=1)
    out["huespedes_por_cama"] = out["accommodates"] / out["beds"].clip(lower=1)
    out["banos_por_huesped"] = out["n_banos"] / out["accommodates"].clip(lower=1)
    # Logaritmos de variables muy asimétricas (log(1 + x))
    for col in ["minimum_nights_avg_ntm", "maximum_nights_avg_ntm",
                "host_listings_count", "calculated_host_listings_count",
                "calculated_host_listings_count_entire_homes",
                "calculated_host_listings_count_private_rooms",
                "calculated_host_listings_count_shared_rooms",
                "number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d",
                "number_of_reviews_ly", "reviews_per_month"]:
        out[col + "_log"] = np.log1p(out[col].clip(lower=0))
    # Agregaciones sobre el anfitrión
    total = out["calculated_host_listings_count"].replace(0, np.nan)
    out["pct_host_viviendas_completas"] = out["calculated_host_listings_count_entire_homes"] / total
    out["host_antiguedad_meses"] = out["hosts_time_as_host_years"] * 12 + out["hosts_time_as_host_months"]
    out["usuario_antiguedad_meses"] = out["hosts_time_as_user_years"] * 12 + out["hosts_time_as_user_months"]
    return out


def load_groups_raw(path=None) -> dict:
    """Lee feature_groups.json (generado en el notebook 02) como {'A': [...], 'H': [...], 'B': [...]}."""
    path = Path(path) if path else PROCESSED / "feature_groups.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {"A": raw["A_alojamiento"], "H": raw["H_anfitrion"], "B": raw["B_actividad"]}


def update_groups(groups: dict) -> dict:
    """Sustituye en cada grupo las variables originales por las transformadas."""
    new = {}
    for g, cols in groups.items():
        quitar = set(REPLACE[g]["remove"])
        new[g] = [c for c in cols if c not in quitar] + REPLACE[g]["add"]
    return new


# Carga de datos y escenarios
def load_train_test():
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    return train, test


def load_groups_modeling() -> dict:
    """Grupos de variables tras la ingeniería y la selección (notebook 03)."""
    return json.loads((PROCESSED / "feature_groups_modeling.json").read_text(encoding="utf-8"))


def scenario_features(groups: dict, scenario: str) -> list:
    """Lista de variables de un escenario: 'A', 'A+H' o 'A+H+B'."""
    return [c for g in SCENARIOS[scenario] for c in groups[g]]


# Preprocesado dentro del pipeline (se ajusta SOLO con los datos de entrenamiento de cada pliegue)
def _target_encoder() -> TargetEncoder:
    """TargetEncoder reproducible. A partir de scikit-learn 1.9 la semilla se pasa mediante `cv`."""
    version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if version >= (1, 9):
        return TargetEncoder(target_type="continuous",
                             cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE))
    return TargetEncoder(target_type="continuous", random_state=RANDOM_STATE)


def build_preprocessor(features: list, scale: bool = False) -> ColumnTransformer:
    """Imputación, codificación y (opcional) escalado.

    scale=True para modelos lineales; scale=False para árboles.
    """
    cat_oh = [c for c in CATEGORICAL_ONEHOT if c in features]
    cat_te = [c for c in CATEGORICAL_TARGET if c in features]
    num = [c for c in features if c not in cat_oh + cat_te]

    num_steps = [("imputar", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("escalar", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num)]

    if cat_oh:
        transformers.append(("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=30, sparse_output=False), cat_oh))
    if cat_te:
        te_steps = [("target", _target_encoder())]
        if scale:
            te_steps.append(("escalar", StandardScaler()))
        transformers.append(("barrio", Pipeline(te_steps), cat_te))

    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre


# Métricas y validación cruzada
def regression_metrics(y_true_log, y_pred_log) -> dict:
    """R², RMSE y MAE en escala log y RMSE y MAE en euros (tras deshacer log(1 + x))."""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)
    y_true, y_pred = np.expm1(y_true_log), np.expm1(y_pred_log)
    return {
        "r2_log": r2_score(y_true_log, y_pred_log),
        "rmse_log": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "mae_log": mean_absolute_error(y_true_log, y_pred_log),
        "rmse_eur": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae_eur": mean_absolute_error(y_true, y_pred),
    }


def cv_splitter(n_splits: int = N_SPLITS) -> GroupKFold:
    """Validación cruzada agrupada por anfitrión (determinista: mismos pliegues en todos los notebooks)."""
    return GroupKFold(n_splits=n_splits)


def cv_evaluate(model, X: pd.DataFrame, y, groups, n_splits: int = N_SPLITS) -> dict:
    """Validación cruzada agrupada. Devuelve media y desviación por métrica y las predicciones fuera de pliegue."""
    y = pd.Series(np.asarray(y, dtype=float))
    X = X.reset_index(drop=True)
    oof = np.zeros(len(y))
    folds = []
    for tr, va in cv_splitter(n_splits).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[va])
        oof[va] = pred
        folds.append(regression_metrics(y.iloc[va], pred))
    res = pd.DataFrame(folds)
    return {"mean": res.mean().to_dict(), "std": res.std().to_dict(), "oof": oof}


# Guardado de resultados (los lee el notebook final de comparación)
def save_results(name: str, results: dict, best_params: dict | None = None) -> Path:
    """Guarda en models/results_<name>.json las métricas de CV por escenario y los mejores hiperparámetros.

    results = {escenario: {'mean': {...}, 'std': {...}}}
    """
    MODELS.mkdir(parents=True, exist_ok=True)
    payload = {
        "modelo": name,
        "best_params": best_params or {},
        "cv": {esc: {"mean": r["mean"], "std": r["std"]} for esc, r in results.items()},
    }
    path = MODELS / f"results_{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return path


def load_all_results() -> pd.DataFrame:
    """Une todos los models/results_*.json en una tabla (modelo, escenario, métricas)."""
    filas = []
    for p in sorted(MODELS.glob("results_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for esc, r in d["cv"].items():
            filas.append({"modelo": d["modelo"], "escenario": esc,
                          **{k: v for k, v in r["mean"].items()},
                          **{k + "_std": v for k, v in r["std"].items()}})
    return pd.DataFrame(filas)
