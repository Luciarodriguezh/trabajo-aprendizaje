"""Versión compacta y parametrizada del preprocesado del notebook 02.

El notebook 02 explica y justifica cada decisión paso a paso; esta función aplica exactamente las mismas
transformaciones y permite cambiar tres parámetros para el análisis de sensibilidad (notebook 08):
rango de precio y umbral de frecuencia de los servicios. Con los valores por defecto reproduce
data/processed/listings_clean.csv (el notebook 08 lo comprueba).
"""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

PRECIO_MIN, PRECIO_MAX = 18, 1000
UMBRAL_SERVICIOS_MIN, UMBRAL_SERVICIOS_MAX = 0.05, 0.99
LAT0, LON0 = 40.4168, -3.7038   # Puerta del Sol

COLS_NOCHES = ["minimum_nights", "maximum_nights", "minimum_minimum_nights",
               "maximum_minimum_nights", "minimum_maximum_nights", "maximum_maximum_nights"]
TECNICAS = ["listing_url", "picture_url", "host_url", "host_picture_url", "host_profile_url", "host_profile_id",
            "last_scraped", "calendar_last_scraped", "scrape_id"]
TEXTO_LIBRE = ["name", "description", "host_name", "host_location", "host_about"]
SUSTITUIDAS = COLS_NOCHES + ["license", "host_is_superhost", "has_availability", "bathrooms_text",
                             "first_review", "last_review", "amenities"]


def clean_listings(raw, precio_min=PRECIO_MIN, precio_max=PRECIO_MAX,
                   umbral_servicios=UMBRAL_SERVICIOS_MIN):
    
    df = raw.copy()

    # 1. precio: número, sin ausentes, dentro del rango
    df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$€,\s]", "", regex=True), errors="coerce")
    df = df[df["price"].notna()].copy()
    df = df[df["price"].between(precio_min, precio_max)].copy()
    df["log_price"] = np.log1p(df["price"])

    # 2. estancia mínima irreal (salvaguarda)
    df["minimum_nights_avg_ntm"] = df["minimum_nights_avg_ntm"].clip(upper=365)

    # 3. reseñas
    df["sin_resenas"] = (df["number_of_reviews"] == 0).astype(int)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    captura = pd.to_datetime(df["last_scraped"])
    df["dias_desde_primera_resena"] = (captura - pd.to_datetime(df["first_review"])).dt.days
    df["dias_desde_ultima_resena"] = (captura - pd.to_datetime(df["last_review"])).dt.days

    # 4. licencia, booleanas, baños
    df["licencia_informada"] = df["license"].notna().astype(int)
    df["licencia_exenta"] = df["license"].str.contains("Exempt", na=False).astype(int)
    for c in ["host_has_profile_pic", "host_identity_verified"]:
        df[c] = df[c].map({"t": 1, "f": 0})
    df["es_superhost"] = df["host_is_superhost"].map({"t": 1, "f": 0})
    df["tiene_disponibilidad"] = df["has_availability"].map({"t": 1, "f": 0})
    txt_b = df["bathrooms_text"].fillna("").str.lower()
    df["n_banos"] = pd.to_numeric(txt_b.str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
    df.loc[txt_b.str.contains("half") & df["n_banos"].isna(), "n_banos"] = 0.5
    df["bano_compartido"] = txt_b.str.contains("shared").astype(int)

    # 5. distancia al centro
    df["dist_centro_km"] = np.sqrt(((df.latitude - LAT0) * 111) ** 2 +
                                   ((df.longitude - LON0) * 111 * np.cos(np.radians(LAT0))) ** 2)
    
    # 6. tipo de propiedad: las que tienen < 100 anuncios pasan a "Other"
    vc = df["property_type"].value_counts()
    df["property_type"] = df["property_type"].replace(dict.fromkeys(vc[vc < 100].index, "Other"))

    # 7. servicios
    lista = df["amenities"].apply(json.loads)
    df["n_amenities"] = lista.str.len()
    conteo = Counter(a for l in lista for a in set(l))
    frec = pd.Series(conteo) / len(df)
    elegidos = sorted(frec[(frec >= umbral_servicios) & (frec <= UMBRAL_SERVICIOS_MAX)].index)
    conjuntos = lista.apply(set)
    nuevas = {}
    for servicio in elegidos:
        nombre = "am_" + re.sub(r"[^a-z0-9]+", "_", servicio.lower()).strip("_")
        col = conjuntos.apply(lambda s: int(servicio in s))
        nuevas[nombre] = np.maximum(nuevas[nombre], col) if nombre in nuevas else col
    texto = lista.apply(lambda l: " | ".join(l).lower())
    for nombre, patron in {"any_pool": r"\bpool\b(?! table)", "any_hot_tub": r"hot tub|jacuzzi",
                           "any_parking": r"parking", "any_balcony": r"patio or balcony",
                           "any_gym": r"\bgym\b"}.items():
        nuevas[nombre] = texto.str.contains(patron, regex=True).astype(int)
    df = pd.concat([df, pd.DataFrame(nuevas, index=df.index)], axis=1)

    # 8. columnas sin valor analítico
    vacias = df.columns[df.isna().all()].tolist()
    constantes = [c for c in df.columns if c not in vacias and df[c].nunique(dropna=True) <= 1] + ["source"]
    fuga = [c for c in df.columns if c.startswith("price_quote")] + ["estimated_revenue_l365d"]
    a_eliminar = sorted(set(vacias + constantes + TECNICAS + TEXTO_LIBRE + fuga + SUSTITUIDAS) & set(df.columns))
    
    return df.drop(columns=a_eliminar)
