Trabajo de aprendizaje:

Predicción del precio por noche de alojamientos de Airbnb en Madrid.

1. Problema de negocio

Fijar el precio por noche de un alojamiento turístico es difícil: depende de la ubicación, la capacidad, los servicios y la competencia cercana. Un precio demasiado bajo hace perder ingresos y uno demasiado alto hace perder reservas. Un anfitrión que publica por primera vez, además, no tiene reseñas ni histórico en los que apoyarse.

Las herramientas de precios dinámicos existentes suelen ser de pago o estar pensadas para anuncios con historial, y tienen carencias para este caso. Smart Pricing, la herramienta gratuita de Airbnb, estaba pensada para anfitriones que rara vez ajustaban sus precios, pero su adopción fue baja justamente entre ellos [1]. Además, el algoritmo de la plataforma maximiza los ingresos, mientras que los anfitriones buscan maximizar su beneficio [2]. Las herramientas de pago, como PriceLabs, sugieren el precio base a partir del rendimiento histórico del propio anuncio y de datos del mercado local [3]; una parte de esa señal no existe para un anuncio nuevo, y además tienen un coste mensual por anuncio (unos 20 $ al mes en Europa) [4]. Este proyecto propone un modelo entrenado con datos públicos que ofrezca una referencia de precio explicable a partir de las características del alojamiento, útil para:

Anfitriones nuevos, que necesitan un precio de partida sin historial.
Anfitriones con experiencia, para comprobar si su precio está por encima o por debajo de anuncios comparables.

Referencias:
[1] The Challenges of Deploying an Algorithmic Pricing Tool: Evidence from Airbnb. Marketing Science. https://pubsonline.informs.org/doi/10.1287/mksc.2024.0964
[2] Huang, Y. (2021). Pricing Frictions and Platform Remedies: The Case of Airbnb. https://chicagobooth.edu/-/media/Research/Kilts/docs/qme2021-paper54---Pricing-Frictions-and-Platform-Remedies-The-Case-of-Airbnb ; y Simon Business School (Universidad de Rochester), Tweaking the pricing algorithm. https://simon.rochester.edu/blog/deans-corner/tweaking-pricing-algorithm
[3] PriceLabs. Base Price Help. https://hello.pricelabs.co/?p=137329
[4] BnbCalc. PriceLabs vs Wheelhouse in 2026. https://bnbcalc.com/reviews/pricelabs-vs-wheelhouse-review

2. Datos

- **Fuente:** Inside Airbnb – Madrid. https://insideairbnb.com/get-the-data/
- **Archivo:** `listings.csv` (capturas del 19 al 22 de septiembre de 2026).
- **Tamaño:** 23.109 anuncios × 90 columnas.
- **Unidad:** un anuncio (alojamiento publicado en Airbnb).

Ventajas
- Datos públicos y gratuitos, de toda la ciudad.
- Incluye ubicación, capacidad, tipo de alojamiento y servicios.
- Gran variedad de alojamientos y barrios.
- Variables de reseñas y actividad.
- Campo `amenities` muy rico.

Desventajas
- Son precios de anuncio, no de reservas efectivamente pagadas.
- Es una foto de un solo momento: no recoge estacionalidad.
- 13 columnas llegan vacías y el 18,7 % de los anuncios no tiene precio.
- `estimated_revenue_l365d` y `price_quote_*` contienen el precio (fuga de información).
- `amenities` es texto libre con 3.138 variantes: requiere trabajo previo.
- Mercado concentrado: el 41 % de los anuncios es de anfitriones con 10 o más.

Nota sobre la moneda: la columna `price` muestra el símbolo $, pero el precio está en euros (el campo `price_quote_raw` declara EUR en todos los casos).

3. Planteamiento del problema de aprendizaje automático
- Tipo de aprendizaje: supervisado, regresión.
- Variable objetivo: price (€ por noche). Se modelará log_price = log(1 + price), porque el precio es muy asimétrico (asimetría de 31,5 que baja a 0,24 con el logaritmo). Los errores se reportarán también en euros.
- Vector de atributos, en tres grupos (definidos en data/processed/feature_groups.json):
    A. Alojamiento (104 variables): capacidad, habitaciones, camas, baños, tipo de habitación y de propiedad, distrito, barrio, coordenadas, distancia al centro, servicios, estancia mínima y licencia. Disponible para un anuncio nuevo: sí.
    H. Anfitrión (11 variables): perfil del anfitrión y número de anuncios que gestiona. Disponible para un anuncio nuevo: sí, en parte.
    B. Actividad y reputación (23 variables): reseñas, puntuaciones, ocupación estimada, disponibilidad y superhost. Disponible para un anuncio nuevo: no.
- Escenarios a comparar: A (anuncio nuevo, el más útil para el negocio), A + H y A + H + B (techo de rendimiento). La diferencia entre ellos mide cuánto aportan el anfitrión y las reseñas.
- Evaluación prevista: R², RMSE y MAE (en log y en €), con división y validación cruzada agrupadas por anfitrión (host_id). Los anfitriones grandes publican muchos anuncios casi idénticos y, de lo contrario, el modelo vería en entrenamiento el "gemelo" de cada anuncio de prueba.

4. Análisis exploratorio 
Principales hallazgos y qué se hace con cada uno:

- 13 columnas 100 % vacías; URLs, identificadores y texto libre sin uso. Eliminarlas.
- El precio falta en el 18,7 % de los anuncios, y el 76 % de ellos no tiene disponibilidad anual (anuncios inactivos). Eliminar esos anuncios; el modelo es válido para anuncios activos.
- Los nulos de reseñas coinciden exactamente con los anuncios sin reseñas. Crear el indicador sin_resenas e imputar dentro del pipeline.
- Las seis columnas de noches mínimas/máximas fallan a la vez, siempre en anuncios sin calendario. Usar minimum_nights_avg_ntm y descartar las seis.
- Precios por debajo de 18 € (viviendas completas a ~9 € por persona) y por encima de 1.000 € (ocupación estimada mediana de 0, muchos sin reseñas). Conservar solo 18–1.000 € (≈ 1 % de los anuncios).
- Precio muy asimétrico. Modelar log_price.
- Latitud y longitud no se relacionan linealmente con el precio, pero la distancia al centro sí (Spearman −0,31). Crear la variable dist_centro_km.
- La capacidad es lo más relacionado con el precio (accommodates 0,60; beds 0,51; bedrooms 0,40). - Usarlas como variables principales.
price_quote_* repite el precio y estimated_revenue_l365d es precio × ocupación. Eliminarlas (fuga de información).
- Anuncios casi idénticos del mismo anfitrión. No eliminarlos; dividir por anfitrión al evaluar.
amenities es texto con 3.138 servicios distintos. Crear n_amenities y variables binarias para los servicios más frecuentes.

5. Preprocesado
Aplica las acciones anteriores y guarda el resultado en data/processed/listings_clean.csv.

- **Dataset original:** 23.109 filas × 90 columnas.
- **Tras eliminar anuncios sin precio:** 18.785 filas × 90 columnas.
- **Tras filtrar precios fuera de 18–1.000 €:** 18.590 filas × 91 columnas.
- **Tras eliminar columnas sin valor y crear las derivadas:** 18.590 filas × 142 columnas.

Solo se hacen aquí las transformaciones que no dependen de la división entrenamiento/prueba. La imputación de los nulos restantes (beds, bedrooms, baños, puntuaciones de reseñas), la codificación y el escalado se harán dentro de un pipeline de modelado, ajustadas solo con los datos de entrenamiento.

Comprobación inicial. Para verificar que el dataset es utilizable de principio a fin se entrenó una regresión Ridge muy simple (no es el modelo definitivo), con división por anfitrión (80/20):

- A: alojamiento. R² (log) 0,56; RMSE 106 €; MAE 58 €.
- A + H: + anfitrión. R² (log) 0,60; RMSE 106 €; MAE 57 €.
- A + H + B: + actividad. R² (log) 0,64; RMSE 102 €; MAE 55 €.

6. Decisiones pendientes
Rango de precio (18–1.000 € propuesto): repetir el modelado sin filtrar para medir su influencia.
Umbral de frecuencia de servicios (5 % actual): valorar bajarlo al 1 %.
Codificación del barrio (127 categorías, 31 con menos de 30 anuncios): agrupación de categorías raras o target encoding dentro de la validación cruzada.
Variables redundantes (number_of_reviews_ltm, reviews_per_month, estimated_occupancy_l365d; availability_30 y availability_90): regularización, selección con datos de entrenamiento o modelos de árboles.

7. Estructura del repositorio
```
trabajo-aprendizaje/
├── README.md
├── .gitignore
├── data/
│   ├── listings.csv                 # datos originales (Inside Airbnb)
│   └── processed/
│       ├── listings_clean.csv       # resultado del preprocesado
│       └── feature_groups.json      # grupos de variables A, H y B
├── docs/                            # documentación del proyecto
├── images/                          # figuras
├── models/                          # modelos entrenados
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_preprocessing_data.ipynb
└── reports/                         # memoria en PDF
```

8. Cómo reproducirlo
Descargar listings.csv de Inside Airbnb – Madrid y guardarlo en data/.
Instalar las dependencias: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn y jupyter.
Ejecutar en orden notebooks/01_data_exploration.ipynb y notebooks/02_preprocessing_data.ipynb (este genera data/processed/).

9. Próximos pasos
Modelos base y comparación (regresión lineal regularizada, árboles, gradient boosting) en los tres escenarios.
Ajuste de hiperparámetros con validación cruzada agrupada por anfitrión.
Análisis de errores por distrito, tipo de alojamiento y rango de precio.
Interpretabilidad: importancia de variables y de servicios.

Integrantes:
Alba Barriopedro - @albarriopedro2
Alejandra Mosquera - @alemos00
Lucía Rodríguez - @Luciarodriguezh
Sabrina Torino - @sabrinatorinoblanco

Ruta al repositorio: https://github.com/Luciarodriguezh/trabajo-aprendizaje