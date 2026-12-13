# Clasificador de Viviendas con K-Means 🏠🤖

## Descripción del proyecto

Proyecto de Machine Learning desarrollado como parte de la formación de **4Geeks Academy**.

El objetivo es agrupar viviendas de California mediante el algoritmo no supervisado **K-Means** y posteriormente entrenar un clasificador supervisado **Random Forest** que aprenda a reproducir los grupos generados.

## Dataset

Se utiliza el dataset California Housing, descargado desde el repositorio público *Hands-On Machine Learning*.

El conjunto contiene **20.640 registros**. Para el análisis se seleccionaron tres características:

- `Latitude`: latitud de la vivienda.
- `Longitude`: longitud de la vivienda.
- `MedInc`: ingreso medio de la zona.

Los datos se dividieron en:

- **Entrenamiento:** 16.512 registros (80 %).
- **Prueba:** 4.128 registros (20 %).

## Modelo K-Means

Se entrenó un modelo `KMeans` con **6 grupos**, utilizando únicamente los datos de entrenamiento.

Distribución de los grupos:

| Grupo | Viviendas |
|---|---:|
| 0 | 1.348 |
| 1 | 342 |
| 2 | 5.628 |
| 3 | 3.024 |
| 4 | 3.919 |
| 5 | 2.251 |

El modelo identificó patrones basados en la ubicación geográfica y los ingresos medios. Los grupos no representan necesariamente regiones geográficas independientes, ya que las tres características intervienen en la agrupación.

## Visualizaciones

Se generaron dos gráficos:

**Agrupación de entrenamiento**

![Grupos K-Means](data/kmeans_entrenamiento.png)

**Entrenamiento y prueba**

![Entrenamiento y prueba](data/kmeans_entrenamiento_prueba.png)

En el segundo gráfico, los puntos representan las viviendas de entrenamiento y las cruces identifican las viviendas de prueba.

## Clasificador supervisado: Random Forest

Se entrenó un modelo `RandomForestClassifier` utilizando los grupos generados por K-Means como etiquetas.

### Resultados

| Métrica | Resultado |
|---|---:|
| Exactitud (accuracy) | **99,54 %** |
| F1-score por grupo | 0,98 a 1,00 |
| Viviendas de prueba | 4.128 |

El clasificador reproduce las etiquetas de K-Means con una exactitud del **99,54 %** en el conjunto de prueba.

**Interpretación:** esta exactitud mide la coincidencia entre Random Forest y las agrupaciones de K-Means. No representa una medición de precisión en la predicción de precios ni demuestra que los grupos sean categorías reales de viviendas.

## Archivos principales

- `src/kmeans_viviendas.py`: carga de datos, entrenamiento, visualización y evaluación.
- `data/housing.csv`: dataset utilizado.
- `data/kmeans_entrenamiento.png`: gráfico de los seis grupos.
- `data/kmeans_entrenamiento_prueba.png`: gráfico comparativo.
- `models/kmeans_viviendas.pkl`: modelo K-Means entrenado.
- `models/random_forest_viviendas.pkl`: clasificador Random Forest entrenado.

## Tecnologías utilizadas

Python, Pandas, NumPy, Scikit-learn, Matplotlib y Joblib.

## Ejecución

Instalar las dependencias:

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

Ejecutar el proyecto desde la raíz del repositorio:

```bash
python src/kmeans_viviendas.py
```

El programa muestra los resultados, genera las visualizaciones y guarda los modelos entrenados en `models/`.

## Conclusión

Se completó un flujo de aprendizaje automático que combina **clustering no supervisado** y **clasificación supervisada**.

K-Means identificó seis grupos de viviendas a partir de sus características y Random Forest aprendió a reproducir esas agrupaciones con una exactitud del **99,54 %** sobre los datos de prueba.