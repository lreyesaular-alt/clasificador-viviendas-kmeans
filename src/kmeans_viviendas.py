
import pandas as pd

# Cargar los datos de las viviendas de California
df = pd.read_csv("data/housing.csv")

# Seleccionar las tres variables solicitadas por 4Geeks
df = df[["latitude", "longitude", "median_income"]].copy()

# Adaptar los nombres de las columnas
df = df.rename(columns={
    "latitude": "Latitude",
    "longitude": "Longitude",
    "median_income": "MedInc"
})

# Comprobar los datos preparados
print("Dimensiones:", df.shape)
print(df.head())


from sklearn.model_selection import train_test_split

# Dividir los datos: 80 % entrenamiento y 20 % prueba
X_train, X_test = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

print("Viviendas para entrenamiento:", X_train.shape)
print("Viviendas para prueba:", X_test.shape)


from sklearn.cluster import KMeans

# Crear el modelo K-Means con 6 grupos
kmeans = KMeans(
    n_clusters=6,
    random_state=42,
    n_init=10
)

# Entrenar únicamente con los datos de entrenamiento
kmeans.fit(X_train)

# Añadir a cada vivienda el grupo asignado
X_train = X_train.copy()
X_train["cluster"] = kmeans.labels_

# Mostrar cuántas viviendas hay en cada grupo
print("\nViviendas por grupo:")
print(X_train["cluster"].value_counts().sort_index())


import matplotlib.pyplot as plt

# Visualizar los 6 grupos de viviendas
plt.figure(figsize=(10, 7))

plt.scatter(
    X_train["Longitude"],
    X_train["Latitude"],
    c=X_train["cluster"],
    cmap="tab10",
    s=8,
    alpha=0.6
)

plt.colorbar(label="Grupo K-Means")
plt.xlabel("Longitud")
plt.ylabel("Latitud")
plt.title("Agrupación de viviendas de California - K-Means")
plt.grid(alpha=0.2)

plt.savefig("data/kmeans_entrenamiento.png", dpi=150)
plt.show()


# Predecir los grupos de las viviendas de prueba
X_test = X_test.copy()
X_test["cluster"] = kmeans.predict(X_test)

# Mostrar cuántas viviendas de prueba hay en cada grupo
print("\nViviendas de prueba por grupo:")
print(X_test["cluster"].value_counts().sort_index())


# Comparar viviendas de entrenamiento y prueba
plt.figure(figsize=(10, 7))

# Viviendas de entrenamiento
plt.scatter(
    X_train["Longitude"],
    X_train["Latitude"],
    c=X_train["cluster"],
    cmap="tab10",
    vmin=0,
    vmax=5,
    s=8,
    alpha=0.4,
    label="Entrenamiento"
)

# Viviendas de prueba: marcadas con una X
plt.scatter(
    X_test["Longitude"],
    X_test["Latitude"],
    c=X_test["cluster"],
    cmap="tab10",
    vmin=0,
    vmax=5,
    s=15,
    marker="x",
    label="Prueba"
)

plt.colorbar(label="Grupo K-Means")
plt.xlabel("Longitud")
plt.ylabel("Latitud")
plt.title("K-Means: entrenamiento y prueba")
plt.legend()
plt.grid(alpha=0.2)

plt.savefig("data/kmeans_entrenamiento_prueba.png", dpi=150)
plt.show()


from sklearn.ensemble import RandomForestClassifier

# Separar las características y los grupos asignados por K-Means
X_train_features = X_train.drop(columns=["cluster"])
y_train = X_train["cluster"]

X_test_features = X_test.drop(columns=["cluster"])
y_test = X_test["cluster"]

# Crear y entrenar el clasificador supervisado
clasificador = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

clasificador.fit(X_train_features, y_train)

print("\nClasificador Random Forest entrenado correctamente.")


from sklearn.metrics import accuracy_score, classification_report

# Predecir los grupos con Random Forest
y_pred = clasificador.predict(X_test_features)

# Comparar las predicciones con los grupos de K-Means
precision = accuracy_score(y_test, y_pred)

print(f"\nExactitud del clasificador: {precision:.2%}")

print("\nInforme de clasificación:")
print(classification_report(y_test, y_pred, zero_division=0))


import joblib
from pathlib import Path

# Crear la carpeta models si todavía no existe
Path("models").mkdir(exist_ok=True)

# Guardar los dos modelos entrenados
joblib.dump(kmeans, "models/kmeans_viviendas.pkl")
joblib.dump(clasificador, "models/random_forest_viviendas.pkl")

print("\nModelos guardados correctamente en models/")
