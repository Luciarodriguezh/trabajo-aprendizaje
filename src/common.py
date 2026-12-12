"""Funciones compartidas por los notebooks 03-08.

Se guardan aquí para que todos los notebooks usen exactamente la misma
preparación de variables, las mismas métricas y la misma validación cruzada.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

RANDOM_STATE = 42
GROUP = "host_id"          # se separa y se valida por anfitrión
TARGET = "log_price"       # log(1 + precio)
PRICE = "price"
SCENARIOS = ["A", "A+H", "A+H+B"]
CV_FOLDS = 5

CATEGORICAL_ONEHOT = ["room_type", "property_type", "neighbourhood_group_cleansed"]
CATEGORICAL_TARGET = ["neighbourhood_cleansed"]     # 127 categorías -> target encoding
MIN_FREQ_ONEHOT = 30                                # categorías con < 30 anuncios -> "infrecuente"


# ----------------------------------------------------------------------------- carga de datos
def load_groups_raw():
    """Grupos A/H/B definidos en el preprocesado (data/processed/feature_groups.json)."""
    with open(DATA / "feature_groups.json", encoding="utf-8") as f:
        g = json.load(f)
    return {"A": list(g["A_alojamiento"]), "H": list(g["H_anfitrion"]), "B": list(g["B_actividad"])}


def load_groups_modeling():
    """Grupos finales tras la selección de variables del notebook 03."""
    with open(DATA / "feature_groups_modeling.json", encoding="utf-8") as f:
        return json.load(f)


def load_train_test():
    return pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")


def scenario_features(groups, scenario):
    """Variables de un escenario: A, A+H o A+H+B (cada escenario incluye al anterior)."""
    letras = {"A": "A", "A+H": "AH", "A+H+B": "AHB"}[scenario]
    return [c for g in letras for c in groups[g]]


# ----------------------------------------------------------------------------- ingeniería de variables
# Transformaciones fila a fila: no aprenden nada de los datos (versión de la compañera, notebook 03)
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


RATIO_VARS = ["huespedes_por_dormitorio", "huespedes_por_cama", "banos_por_huesped"]


def update_groups(groups: dict) -> dict:
    """Sustituye en cada grupo las variables originales por las transformadas."""
    new = {}
    for g, cols in groups.items():
        quitar = set(REPLACE[g]["remove"])
        new[g] = [c for c in cols if c not in quitar] + REPLACE[g]["add"]
    return new



# ----------------------------------------------------------------------------- preprocesado (dentro del pipeline)
def build_preprocessor(columns, scale=False):
    """Imputación + codificación (+ escalado) ajustadas solo con los datos que reciba `fit`.

    - numéricas y 0/1: mediana (y StandardScaler si scale=True, para los modelos lineales);
    - tipo de habitación, tipo de propiedad y distrito: one-hot, con categorías < 30 anuncios como "infrecuente";
    - barrio: target encoding (TargetEncoder aplica internamente validación cruzada al ajustar).
    """
    columns = list(columns)
    onehot = [c for c in CATEGORICAL_ONEHOT if c in columns]
    target = [c for c in CATEGORICAL_TARGET if c in columns]
    numeric = [c for c in columns if c not in onehot + target]

    num_steps = [("imputar", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("escalar", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), numeric)]
    if onehot:
        transformers.append(("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=MIN_FREQ_ONEHOT, sparse_output=False), onehot))
    if target:
        enc = [("te", TargetEncoder(target_type="continuous", smooth="auto",
                                  cv=KFold(5, shuffle=True, random_state=RANDOM_STATE)))]
        if scale:
            enc.append(("escalar", StandardScaler()))
        transformers.append(("target", Pipeline(enc), target))
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return pre.set_output(transform="pandas")


# ----------------------------------------------------------------------------- métricas
def to_euros(log_price):
    """Deshace log(1 + precio)."""
    return np.expm1(np.asarray(log_price))


def metrics(y_log_true, y_log_pred):
    """R² y RMSE/MAE en log y en euros. Las métricas en euros se calculan tras deshacer el logaritmo."""
    yt, yp = np.asarray(y_log_true), np.asarray(y_log_pred)
    et, ep = to_euros(yt), to_euros(yp)
    return {"R2_log": r2_score(yt, yp),
            "RMSE_log": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE_log": mean_absolute_error(yt, yp),
            "R2_eur": r2_score(et, ep),
            "RMSE_eur": float(np.sqrt(mean_squared_error(et, ep))),
            "MAE_eur": mean_absolute_error(et, ep)}


def group_cv(n_splits=CV_FOLDS):
    """Validación cruzada agrupada por anfitrión (ningún anfitrión en dos pliegues a la vez).

    GroupKFold no baraja: es determinista para unos datos dados. Se usa siempre `groups=train[GROUP]`.
    """
    from sklearn.model_selection import GroupKFold
    return GroupKFold(n_splits=n_splits)


def cv_predict(model, X, y, groups, n_jobs=1):
    """Predicciones fuera de pliegue (out-of-fold) con validación cruzada agrupada."""
    from sklearn.model_selection import cross_val_predict
    return cross_val_predict(model, X, y, groups=groups, cv=group_cv(), n_jobs=n_jobs)


def cv_table(oof_by_name, y, groups=None):
    """Métricas de predicciones out-of-fold; devuelve un DataFrame (una fila por modelo)."""
    return pd.DataFrame({k: metrics(y, p) for k, p in oof_by_name.items()}).T


# ----------------------------------------------------------------------------- modelos
from sklearn.base import BaseEstimator, RegressorMixin   # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor   # noqa: E402
from sklearn.linear_model import Lasso, Ridge   # noqa: E402

FAMILIES = ["Ridge", "Lasso", "Random Forest", "Gradient boosting"]


class MedianBaseline(BaseEstimator, RegressorMixin):
    """Línea base "sin aprendizaje": mediana de log_price por distrito y tipo de habitación.

    Es lo que haría una persona mirando anuncios parecidos. Si un modelo no la mejora, no aporta nada.
    """

    def __init__(self, keys=("neighbourhood_group_cleansed", "room_type")):
        self.keys = keys

    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.global_ = s.median()
        self.table_ = s.groupby([X[k] for k in self.keys]).median()
        return self

    def predict(self, X):
        idx = pd.MultiIndex.from_frame(X[list(self.keys)])
        return self.table_.reindex(idx).fillna(self.global_).to_numpy()


def make_model(family, columns, params=None, n_jobs=-1):
    """Pipeline completo (preprocesado + modelo) de una familia. `params` son los del estimador (sin prefijo)."""
    params = dict(params or {})
    if family == "Ridge":
        est, scale = Ridge(**params), True
    elif family == "Lasso":
        est, scale = Lasso(max_iter=20000, **params), True
    elif family == "Random Forest":
        params.setdefault("n_estimators", 400)
        est, scale = RandomForestRegressor(n_jobs=n_jobs, random_state=RANDOM_STATE, **params), False
    elif family == "Gradient boosting":
        params.setdefault("early_stopping", False)   # el "auto" de scikit-learn lo activaría con >10.000 filas
        est, scale = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **params), False
    else:
        raise ValueError(family)
    return Pipeline([("pre", build_preprocessor(columns, scale=scale)), ("modelo", est)])


def load_train():
    """Solo el entrenamiento: los notebooks 04-06 no cargan el conjunto de prueba."""
    return pd.read_csv(DATA / "train.csv")


def save_results(obj, name):
    """Guarda un DataFrame (csv) o un diccionario (json) en results/."""
    RESULTS.mkdir(exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RESULTS / name, index=False)
    else:
        with open(RESULTS / name, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


def savefig(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / name, dpi=150, bbox_inches="tight")


# ----------------------------------------------------------------------------- compatibilidad con common.py original
N_SPLITS = CV_FOLDS


def regression_metrics(y_true_log, y_pred_log):
    """Nombres originales (minúsculas) de las métricas; equivale a metrics()."""
    m = metrics(y_true_log, y_pred_log)
    return {"r2_log": m["R2_log"], "rmse_log": m["RMSE_log"], "mae_log": m["MAE_log"],
            "rmse_eur": m["RMSE_eur"], "mae_eur": m["MAE_eur"]}