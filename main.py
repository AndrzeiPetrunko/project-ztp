import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree

with open ("seeds_dataset.txt", "r") as file:
    lines = file.readlines()
    data = []
    for line in lines:
        data.append([
            float(x) for x in line.strip().split('\t') if x.strip()
        ])
columns = [
    "area",
    "perimeter",
    "compactness",
    "kernel_length",
    "kernel_width",
    "asymmetry_coefficient",
    "kernel_groove_length",
    "class"
]
df = pd.DataFrame(data,columns=columns)
df["class"] = df["class"].map({
    1: "Kama",
    2: "Rosa",
    3: "Canadian"
})





# Oddzielenie cech od etykiet klas
X = df.drop(columns=["class"])
y = df["class"]

print("\nRozmiar danych X:")
print(X.shape)

print("\nRozmiar danych y:")
print(y.shape)

print("\nPrzykładowe dane X:")
print(X.head())

print("\nPrzykładowe etykiety y:")
print(y.head())

# Podział danych na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nRozmiar zbioru treningowego:")
print(X_train.shape)

print("\nRozmiar zbioru testowego:")
print(X_test.shape)

# Standaryzacja danych
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nPierwsze 5 wierszy po standaryzacji:")
print(X_train_scaled[:5])

print("\nŚrednia pierwszej cechy po standaryzacji:")
print(X_train_scaled[:, 0].mean())

# Utworzenie i trenowanie modelu KNN
knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

print("\nModel KNN został wytrenowany!")

# Przewidywanie klas dla danych testowych
y_pred = knn.predict(X_test_scaled)

print("\nPrzewidziane klasy:")
print(y_pred)

print("\nRzeczywiste klasy:")
print(y_test.values)
# Obliczenie dokładności modelu
accuracy = accuracy_score(y_test, y_pred)

print("\nDokładność modelu KNN:")
print(f"{accuracy * 100:.2f}%")
# Macierz pomyłek
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Kama", "Rosa", "Canadian"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Kama", "Rosa", "Canadian"]
)

display.plot(cmap="Blues")
plt.title("Macierz pomyłek modelu KNN")
plt.show()
# Raport klasyfikacji
print("\nRaport klasyfikacji:")
print(classification_report(y_test, y_pred))
# Porównanie różnych wartości K
for k in [3, 5, 7]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    score = accuracy_score(y_test, predictions)

    print(f"K = {k}, dokładność: {score * 100:.2f}%")



    # Utworzenie modelu
tree = DecisionTreeClassifier(random_state=42)

    # Trenowanie modelu
tree.fit(X_train, y_train)

print("Drzewo decyzyjne zostało wytrenowane!")


# Przewidywanie klas dla danych testowych
y_pred_tree = tree.predict(X_test)

# Obliczenie dokładności
accuracy_tree = accuracy_score(y_test, y_pred_tree)

print("\nDokładność drzewa decyzyjnego:")
print(f"{accuracy_tree * 100:.2f}%")


cm_tree = confusion_matrix(
    y_test,
    y_pred_tree,
    labels=["Kama", "Rosa", "Canadian"]
)

display_tree = ConfusionMatrixDisplay(
    confusion_matrix=cm_tree,
    display_labels=["Kama", "Rosa", "Canadian"]
)

display_tree.plot(cmap="Blues")
plt.title("Macierz pomyłek drzewa decyzyjnego")
plt.show()


print("\nRaport klasyfikacji drzewa decyzyjnego:")
print(classification_report(y_test, y_pred_tree))



plt.figure(figsize=(20, 10))

plot_tree(
    tree,
    feature_names=X.columns,
    class_names=tree.classes_,
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Wizualizacja drzewa decyzyjnego")
plt.show()
print(tree.feature_importances_)


importances = tree.feature_importances_
features = X.columns

plt.figure(figsize=(10, 5))
plt.barh(features, importances)
plt.xlabel("Ważność cechy")
plt.title("Ważność cech w drzewie decyzyjnym")
plt.show()
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

cv_scores = cross_val_score(
    knn_pipeline,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("Wyniki walidacji krzyżowej KNN:")
print(cv_scores)

print("Średnia dokładność:", cv_scores.mean() * 100, "%")


tree_cv = DecisionTreeClassifier(random_state=42)

tree_cv_scores = cross_val_score(
    tree_cv,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("Wyniki walidacji krzyżowej drzewa decyzyjnego:")
print(tree_cv_scores)

print("Średnia dokładność:", tree_cv_scores.mean() * 100, "%")


# Test 10 sztucznie wygenerowanych nasion

new_seeds = pd.DataFrame([
    [14.72, 14.61, 0.8732, 5.612, 3.281, 2.437, 5.184],
    [15.91, 15.08, 0.8897, 5.781, 3.417, 1.284, 5.392],
    [13.61, 13.91, 0.8846, 5.347, 3.126, 3.764, 4.936],
    [16.48, 15.31, 0.8826, 5.946, 3.526, 2.713, 5.621],
    [18.12, 16.04, 0.8953, 6.214, 3.742, 3.418, 6.112],
    [19.72, 16.81, 0.8876, 6.421, 3.891, 2.576, 6.284],
    [17.44, 15.79, 0.8793, 6.083, 3.538, 4.126, 5.864],
    [11.06, 13.02, 0.8219, 5.142, 2.731, 5.638, 5.238],
    [12.54, 13.58, 0.8547, 5.318, 2.914, 4.583, 5.087],
    [10.91, 12.88, 0.8364, 5.087, 2.684, 6.247, 5.312]
], columns=X.columns)

# Sprawdzenie, czy wymyślone nasiona nie występują w oryginalnych danych
for i, row in new_seeds.iterrows():
    if df[X.columns].eq(row).all(axis=1).any():
        print(f"Uwaga! Nasiono {i + 1} występuje w oryginalnym zbiorze!")
    else:
        print(f"Nasiono {i + 1} jest nowe.")

# Standaryzacja danych dla KNN
new_seeds_scaled = scaler.transform(new_seeds)

# Klasyfikacja przez KNN
predictions_knn = knn.predict(new_seeds_scaled)

# Klasyfikacja przez drzewo decyzyjne
predictions_tree = tree.predict(new_seeds)

# Wyświetlenie wyników
results = pd.DataFrame({
    "Nasiono": range(1, 11),
    "KNN": predictions_knn,
    "Drzewo decyzyjne": predictions_tree
})

print("\nWyniki klasyfikacji nowych nasion:")
print(results)

if __name__ == '__main__':
    print()