# Trabajo de Aprendizaje: [Nombre de vuestro proyecto]

## 1. Descripción del Problema

Problema y objetivo. El objetivo de este proyecto es predecir el precio por noche de un alojamiento turístico en Madrid a partir de sus características, debido a que actualmente existe la necesidad de fijar precios de forma objetiva en un mercado muy grande y heterogéneo. En Madrid hay más de 23.000 anuncios en Airbnb, con precios que van desde unos pocos euros hasta varios miles por noche y que dependen de muchos factores a la vez (ubicación, capacidad, tipo de alojamiento, equipamiento, reputación del anfitrión). Para un anfitrión nuevo, o para uno que quiere revisar su tarifa, resulta difícil saber cuál es un precio razonable sin comparar manualmente con cientos de anuncios similares.

Pregunta de investigación. ¿Es posible predecir con precisión razonable el precio por noche de un alojamiento de Airbnb en Madrid a partir de sus características (capacidad, número de habitaciones y camas, tipo de propiedad y de habitación, distrito y coordenadas, servicios ofrecidos, valoraciones y perfil del anfitrión)? ¿Qué variables influyen más en ese precio?

Tipo de problema de aprendizaje automático. Aprendizaje supervisado, en concreto un problema de regresión, donde la variable objetivo es el precio por noche (probablemente en escala logarítmica, ya que su distribución es muy asimétrica). Compararemos varios modelos, desde una regresión lineal como referencia hasta modelos de árboles (Random Forest y Gradient Boosting), evaluándolos con métricas como RMSE, MAE y R² mediante validación cruzada.

Fuente de los datos. Inside Airbnb (insideairbnb.com/get-the-data), un proyecto independiente que publica de forma abierta datos públicos de Airbnb por ciudad. Usamos el archivo listings.csv.gz de Madrid, con 23.109 anuncios y 90 columnas, de los cuales unos 18.800 tienen precio informado. (La versión descargada es la del 17 de septiembre de 2026)

Utilidad de los resultados.

Para anfitriones: orientar la fijación del precio de un anuncio nuevo o la revisión de uno existente, a partir de lo que el mercado paga por alojamientos comparables.
Para detectar anomalías: identificar anuncios cuyo precio se aleja mucho del que predice el modelo, ya sea por estar infravalorados o por errores de publicación (en los datos hay precios superiores a 5.000 $ por noche que probablemente lo son).
Para entender el mercado: conocer qué características pesan más en el precio (por ejemplo, la capacidad o el distrito), lo que ayuda a interpretar cómo se estructura la oferta en la ciudad.

Consideraciones sobre los datos. El precio disponible es el publicado en el anuncio, no el realmente cobrado. Además, falta en cerca del 19% de los anuncios, principalmente en los que no tienen disponibilidad, por lo que el modelo se entrenará con los anuncios activos. Para evitar fugas de información, se excluirán como variables de entrada aquellas derivadas del propio precio, como los ingresos estimados.

## 2. Datos y Fuente

* **Fuente de los datos:** Inside Airbnb (proyecto independiente que publica datos abiertos y públicos de Airbnb por ciudad) — [Enlace directo al dataset](https://insideairbnb.com/madrid/) (Madrid, Comunidad de Madrid, España; versión del 17 de septiembre de 2026, archivo `listings.csv.gz`)

* **Descripción del dataset:** Archivo en formato CSV comprimido con gzip que contiene 23.109 anuncios de alojamientos en Madrid y 90 columnas. Los datos corresponden a una captura de septiembre de 2026, aunque las reseñas que incluye abarcan desde 2010 hasta esa fecha. Aproximadamente 18.800 anuncios tienen el precio informado.

* **Variables principales:**
  * `price`: precio por noche del alojamiento (variable objetivo). Viene como texto con símbolo `$` y se convierte a número.
  * `accommodates`: número máximo de personas que admite el alojamiento.
  * `bedrooms` y `beds`: número de habitaciones y de camas.
  * `room_type`: tipo de alojamiento (vivienda completa, habitación privada, habitación compartida o de hotel).
  * `property_type`: tipo de propiedad con más detalle (por ejemplo, apartamento de alquiler completo, habitación en hotel).
  * `neighbourhood_group_cleansed` y `neighbourhood_cleansed`: distrito y barrio de Madrid donde se ubica.
  * `latitude` y `longitude`: coordenadas geográficas del alojamiento.
  * `amenities`: lista de servicios que ofrece (wifi, aire acondicionado, cocina, etc.).
  * `review_scores_rating` (y puntuaciones por categoría): valoración media de los huéspedes, de 0 a 5.
  * `number_of_reviews`: número total de reseñas recibidas.
  * `host_is_superhost`: indica si el anfitrión tiene la distinción de superhost.
  * `calculated_host_listings_count`: número de anuncios que gestiona el mismo anfitrión.
  * `minimum_nights`: estancia mínima exigida, en noches.
  * `availability_365`: días disponibles en los próximos 365 días.

## 3. Enfoque Técnico

* **Lenguaje y herramientas:** [Ej. Python 3.11, Jupyter Notebook, Visual Studio Code, Git/GitHub]
* **Librerías principales:** [Ej. Pandas y NumPy para limpieza de datos, Matplotlib/Seaborn para visualización, Scikit-learn para modelado]
* **Metodología seguida:**
  1. **Limpieza y preprocesamiento:** [Cómo habéis tratado los valores nulos, duplicados o formatos.]
  2. **Análisis exploratorio (EDA):** [Qué patrones o relaciones habéis buscado.]
  3. **Modelado / Solución:** [Qué tipo de algoritmo, modelo de aprendizaje o técnica habéis aplicado y por qué lo habéis elegido frente a otras opciones.]
  4. **Evaluación:** [Qué métricas habéis usado para comprobar si funciona bien, por ejemplo: Accuracy, RMSE, F1-Score, etc.]

## Equipo de Trabajo

* **Alba Barriopedro** - [@albarriopedro2](https://github.com/albarriopedro2)
* **Alejandra Mosquera** - [@alemos00](https://github.com/alemos00)
* **Lucía Rodríguez** - [@Luciarodriguezh](https://github.com/Luciarodriguezh)
* **Sabrina Torino** - [@sabrinatorinoblanco](https://github.com/sabrinatorinoblanco)