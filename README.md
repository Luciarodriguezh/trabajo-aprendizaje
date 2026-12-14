Trabajo de aprendizaje:

Predicción del precio por noche de alojamientos de Airbnb en Madrid.

1. Problema de negocio

Fijar el precio por noche de un alojamiento turístico es difícil: depende de la ubicación, la capacidad, los servicios y la competencia cercana. Un precio demasiado bajo hace perder ingresos y uno demasiado alto hace perder reservas. Un anfitrión que publica por primera vez, además, no tiene reseñas ni histórico en los que apoyarse.

Las herramientas de precios dinámicos existentes suelen ser de pago o estar pensadas para anuncios con historial, y tienen carencias para este caso. Smart Pricing, la herramienta gratuita de Airbnb, estaba pensada para anfitriones que rara vez ajustaban sus precios, pero su adopción fue baja justamente entre ellos [1]. Además, el algoritmo de la plataforma maximiza los ingresos, mientras que los anfitriones buscan maximizar su beneficio [2]. Las herramientas de pago, como PriceLabs, sugieren el precio base a partir del rendimiento histórico del propio anuncio y de datos del mercado local [3]; una parte de esa señal no existe para un anuncio nuevo, y además tienen un coste mensual por anuncio (unos 20 $ al mes en Europa) [4]. Este proyecto propone un modelo entrenado con datos públicos que ofrezca una referencia de precio explicable a partir de las características del alojamiento, útil para:

Anfitriones nuevos, que necesitan un precio de partida sin historial.
Anfitriones con experiencia, para comprobar si su precio está por encima o por debajo de anuncios comparables.

2. Datos

- Fuente: Inside Airbnb – Madrid. https://insideairbnb.com/get-the-data/
- Archivo: `listings.csv` (capturas del 19 al 22 de septiembre de 2026).
- Tamaño: 23.109 anuncios × 90 columnas.
- Unidad: un anuncio (alojamiento publicado en Airbnb).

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
- Escenarios: A (anuncio nuevo, el más útil para el negocio), A + H y A + H + B (techo de rendimiento). La diferencia entre ellos mide cuánto aportan el anfitrión y las reseñas.
- Evaluación: R^2 y RMSE sobre log_price (RMSE en log es la métrica de selección), y RMSE y MAE en euros. División entrenamiento/prueba y validación cruzada agrupadas por anfitrión (host_id): los anfitriones grandes publican muchos anuncios casi idénticos y, de lo contrario, el modelo vería en entrenamiento el "gemelo" de cada anuncio de prueba.

4. Análisis exploratorio (notebook 01)

- 13 columnas 100 % vacías; URLs, identificadores y texto libre sin uso. Se eliminan.
- El precio falta en el 18,7 % de los anuncios, y el 76 % de ellos no tiene disponibilidad anual (anuncios inactivos). Se eliminan; el modelo es válido para anuncios activos.
- Los nulos de reseñas coinciden exactamente con los anuncios sin reseñas. Indicador sin_resenas; imputación dentro del pipeline.
- Las seis columnas de noches mínimas/máximas fallan a la vez, siempre en anuncios sin calendario. Usar minimum_nights_avg_ntm y se descartan las seis.
- Precios por debajo de 18 € (viviendas completas a unos 9 € por persona) y por encima de 1.000 € (ocupación estimada mediana de 0, muchos sin reseñas). Se conserva solo 18–1.000 € (el 1 % de los anuncios).
- Precio muy asimétrico, se modela log_price.
- Latitud y longitud no se relacionan linealmente con el precio, pero la distancia al centro sí (Spearman −0,31): creamos la variable dist_centro_km.
- La capacidad es lo más relacionado con el precio (accommodates 0,60; beds 0,51; bedrooms 0,40). 
- price_quote_* repite el precio y estimated_revenue_l365d es precio × ocupación: se eliminan (fuga de información).
- Anuncios casi idénticos del mismo anfitrión. No se eliminan; se divide por anfitrión al evaluar.
-`amenities` es texto con 3.138 servicios distintos: creamos `n_amenities` y variables binarias de los servicios presentes en al menor el 5% de los anuncios.

5. Preprocesado (notebooks 02 y 03)

El notebook 02 aplica las acciones anteriores y guarda data/processed/listings_clean.csv:
 
- Dataset original: 23.109 filas x 90 columnas.
- Tras eliminar anuncios sin precio: 18.785 filas x 90 columnas.
- Tras filtrar precios fuera de 18-1.000 euros: 18.590 filas x 91 columnas.
- Tras eliminar columnas sin valor y crear las derivadas: 18.590 filas x 142 columnas.

El notebook 03 separa entrenamiento y prueba por anfitrión (80/20, GroupShuffleSplit con semilla 42: 14.987 anuncios de 5.183 anfitriones en entrenamiento y 3.603 de 1.296 en prueba, sin anfitriones compartidos).
Posteriormente, se crean nuevas variables mediante ratios de capacidad, transformaciones logarítmicas y combinaciones de información del anfitrión.
La selección de variables consiste en identificar y eliminar variables numéricas constantes en entrenamiento. No se eliminan variables según su correlación con el precio antes de la validación cruzada.
La imputación por mediana, la codificación mediante OneHotEncoder (incluido el barrio) y la estandarización de las variables numéricas para los modelos lineales se realizan dentro del Pipeline, ajustándose únicamente con los datos de entrenamiento de cada pliegue.

6. Modelos y evaluación (notebooks 04 a 06)
 
- 04: modelado, en tres partes. (1) Líneas base (mediana global; mediana por distrito y tipo de habitación), Ridge y Lasso. (2) Random Forest. (3) Gradient boosting (HistGradientBoostingRegressor de scikit-learn). Hiperparámetros por validación cruzada agrupada por anfitrión; no carga el conjunto de prueba.
- 05: evaluación final en el conjunto de prueba (abierto una sola vez), intervalos por bootstrap de anfitriones, análisis de errores e interpretación (importancia por permutación, dependencia parcial).
- - 06: análisis adicional.
  - Parte A: PCA como técnica de reducción de dimensionalidad. Se realiza un PCA exploratorio y una comparación mediante validación cruzada agrupada por anfitrión. PCA empeora el rendimiento de Ridge (RMSE log: 0,4222 sin PCA frente a 0,4334 con PCA) y Gradient Boosting (0,3995 frente a 0,4473). Por tanto, no se incorpora al modelo final.
  - Parte B: análisis de sensibilidad al filtro de precios y al umbral de frecuencia de los servicios. Los resultados sobre el conjunto de prueba se presentan como diagnósticos de robustez y no se utilizan para seleccionar una nueva configuración del modelo.
 
Hiperparámetros: búsqueda con validación cruzada agrupada por anfitrión (5 pliegues) dentro del entrenamiento. El modelo de cada escenario se elige por menor RMSE en log en validación cruzada, antes de abrir la prueba.

7. Resultados principales (conjunto de prueba, modelo elegido en cada escenario: gradient boosting)
 
- A, alojamiento: R2 (log) 0,689; RMSE 91,8 euros; MAE 49,9 euros.
- A+H, con anfitrión: R2 (log) 0,685; RMSE 92,3 euros; MAE 49,6 euros.
- A+H+B, con actividad: R2 (log) 0,750; RMSE 84,6 euros; MAE 45,8 euros.
- Línea base (mediana por distrito y tipo): R2 (log) 0,260; RMSE 118,6 euros; MAE 72,4 euros.
 
Conclusiones:
- El modelo recomendado para el caso de negocio (anuncio nuevo) es el escenario A: error medio de unos 50 euros por noche.
- Añadir las variables del anfitrión no mejora el modelo (diferencia del RMSE en log: +0,002, intervalo 95 % de -0,008 a +0,011). Añadir reseñas y actividad sí lo mejora (unos 4 euros menos de MAE), pero no existen para un anuncio nuevo.
- El modelo encoge las predicciones hacia la media: sobreestima los anuncios baratos y subestima los caros (en el tramo de 400 a 1.000 euros el MAE es de 274 euros).
- Los intervalos de la prueba son amplios (RMSE en log entre 0,356 y 0,417 en el escenario A).
- Decisiones abiertas de la primera entrega, ya medidas en el notebook 06: el filtro de 18-1.000 euros es el mejor de los probados (sin filtro, el RMSE en euros sobre el test propio sube a 268 euros); bajar el umbral de los servicios al 1 % no mejora el resultado; la codificación del barrio (target encoding dentro del pipeline) y las variables redundantes (filtro de correlación, regularización y árboles) se resuelven en los notebooks 03 a 06.
 
Todos los resultados numéricos están en results/ (csv y json) y las figuras en images/.

8. Estructura del repositorio
 
trabajo-aprendizaje/
├── README.md
├── requirements.txt            # dependencias con versiones
├── .gitignore
├── data/
│   ├── listings.csv            # datos originales (Inside Airbnb; no se sube a GitHub, ver .gitignore)
│   └── processed/
│       ├── listings_clean.csv              # salida del notebook 02 (18.590 x 142)
│       ├── feature_groups.json             # grupos A, H, B (salida del notebook 02)
│       ├── train.csv, test.csv             # salida del notebook 03
│       └── feature_groups_modeling.json    # grupos tras la ingeniería y la selección (notebook 03)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_data.ipynb
│   ├── 03_split_and_features.ipynb
│   ├── 04_modeling.ipynb
│   ├── 05_final_evaluation.ipynb
│   └── 06_additional_analysis.ipynb
├── html/                       # los 6 notebooks guardados como HTML (con sus salidas)
├── src/
│   ├── common.py               # funciones compartidas (variables, preprocesado, métricas, modelos)
│   └── preprocessing.py        # versión parametrizada del notebook 02 (para el notebook 06)
├── models/
│   └── modelo_precio_A.joblib  # modelo final (escenario A), entrenado con todos los anuncios
├── results/                    # métricas y parámetros (csv y json) que genera cada notebook
├── images/                     # figuras de la memoria
└── reports/
    ├── memoria_primera_entrega.pdf
    └── memoria_entrega_final.pdf

9. Cómo reproducirlo
 
1. Clonar el repositorio. Si el archivo data/listings.csv no está, descargarlo de https://insideairbnb.com/get-the-data/ (Madrid, España; capturas del 19 al 22 de septiembre de 2026; el enlace "listings.csv.gz" de la sección detallada), descomprimirlo y guardarlo como data/listings.csv. Si Inside Airbnb ha publicado capturas más recientes, las cifras de este proyecto no se reproducirán exactamente; el archivo usado se incluye en la entrega comprimida.

2. Crear un entorno con Python 3.13 e instalar las dependencias: pip install -r requirements.txt

3. Ejecutar los notebooks en orden, desde la carpeta notebooks (cada uno genera los archivos que necesita el siguiente). Las semillas están fijadas (42), así que los resultados son reproducibles.

4. Tiempos aproximados con 2 CPUs: 01-03 menos de 1 minuto cada uno, 04 entre 30 minutos y algo más de 1 hora según el equipo (es el más lento: búsqueda de hiperparámetros de Random Forest y gradient boosting), 05 unos 2 minutos, 06 unos 4 minutos. En total, entre 40 minutos y 1 hora y media.
 
Para predecir con el modelo guardado: joblib.load("models/modelo_precio_A.joblib").predict(X), donde X es un DataFrame con las columnas del escenario A.
 
10. Limitaciones y posibles mejoras
 
- El modelo solo es válido entre 18 y 1.000 euros y para anuncios activos.
- Son precios publicados en un solo momento, no precios pagados, y no recogen estacionalidad.
- Encoge hacia la media: poco fiable en los extremos de precio.
- La importancia de las variables describe el modelo, no relaciones causales.
- Los hiperparámetros se buscaron con pocas combinaciones (6 en Random Forest y 10 en gradient boosting).
- Mejoras: modelar aparte el segmento de precio alto, añadir información externa (eventos, turismo, transporte), usar el texto de las descripciones y capturas de varias fechas para recoger la estacionalidad.

11. Referencias

[1] The Challenges of Deploying an Algorithmic Pricing Tool: Evidence from Airbnb. Marketing Science. https://pubsonline.informs.org/doi/10.1287/mksc.2024.0964
[2] Huang, Y. (2021). Pricing Frictions and Platform Remedies: The Case of Airbnb. https://chicagobooth.edu/-/media/Research/Kilts/docs/qme2021-paper54---Pricing-Frictions-and-Platform-Remedies-The-Case-of-Airbnb ; y Simon Business School (Universidad de Rochester), Tweaking the pricing algorithm. https://simon.rochester.edu/blog/deans-corner/tweaking-pricing-algorithm
[3] PriceLabs. Base Price Help. https://hello.pricelabs.co/?p=137329
[4] BnbCalc. PriceLabs vs Wheelhouse in 2026. https://bnbcalc.com/reviews/pricelabs-vs-wheelhouse-review

Integrantes:
Alba Barriopedro (alba.barriopedro@cunef.edu) - GITHUB: @albarriopedro2
Alejandra Mosquera (alejandra.mosquera@cunef.edu)- @alemos00
Lucía Rodríguez (l.rodriguezhuertas@cunef.edu)- @Luciarodriguezh
Sabrina Torino (claudia.torino@cunef.edu) - @sabrinatorinoblanco

Ruta al repositorio: https://github.com/Luciarodriguezh/trabajo-aprendizaje