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

print("Liczba brakujących wartości:")
print(df.isna().sum())

cechy = df.select_dtypes(include=["int64", "float64"])

indeksy_odstajace = set()

print("Liczba rekordów przed usunięciem:", len(df))

for kolumna in cechy.columns:
    Q1 = cechy[kolumna].quantile(0.25)
    Q3 = cechy[kolumna].quantile(0.75)

    IQR = Q3 - Q1

    dolna_granica = Q1 - 1.5 * IQR
    gorna_granica = Q3 + 1.5 * IQR

    odstajace = cechy[
        (cechy[kolumna] < dolna_granica) |
        (cechy[kolumna] > gorna_granica)
    ][kolumna]

    print(f"\nCecha: {kolumna}")
    print(f"Liczba wartości odstających: {len(odstajace)}")
    print(odstajace.values)

    indeksy_odstajace.update(odstajace.index)

df = df.drop(index=list(indeksy_odstajace))
df = df.reset_index(drop=True)

print("\nLiczba usuniętych rekordów:", len(indeksy_odstajace))
print("Liczba rekordów po usunięciu:", len(df))


print(df.dtypes)
X = df.drop(columns=["class"])
y = df["class"]

print(X.shape)
print(y.shape)
print(X.head())
print(y.head())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print(X_train.shape)
print(X_test.shape)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nPierwsze 5 wierszy po standaryzacji:")
print(X_train_scaled[:5])

print("\nŚrednia pierwszej cechy po standaryzacji:")
print(X_train_scaled[:, 0].mean())


knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)


y_pred = knn.predict(X_test_scaled)


print(y_pred)

print("\nRzeczywiste klasy:")
print(y_test.values)

accuracy = accuracy_score(y_test, y_pred)

print("\nDokładność modelu KNN:")
print(f"{accuracy * 100:.2f}%")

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

print("\nRaport klasyfikacji:")
print(classification_report(y_test, y_pred))

for k in [3, 5, 7]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    score = accuracy_score(y_test, predictions)

    print(f"K = {k}, dokładność: {score * 100:.2f}%")




tree = DecisionTreeClassifier(random_state=42)


tree.fit(X_train, y_train)

print("Drzewo decyzyjne zostało wytrenowane!")



y_pred_tree = tree.predict(X_test)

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

if __name__ == '__main__':
    print()