import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

# Liczba nasion poszczególnych odmian
print("\nLiczba nasion w poszczególnych klasach:")
print(df["class"].value_counts())

# Informacje o typach danych
print("\nInformacje o zbiorze:")
df.info()

# Podstawowe statystyki
print("\nPodstawowe statystyki:")
print(df.describe())

# Rozmiar zbioru
print("\nRozmiar zbioru:")
print(df.shape)
class_counts = df["class"].value_counts()

# Utworzenie wykresu
plt.figure(figsize=(8, 5))

plt.bar(
    class_counts.index,
    class_counts.values
)

plt.title("Liczba nasion poszczególnych odmian pszenicy")
plt.xlabel("Odmiana pszenicy")
plt.ylabel("Liczba nasion")

plt.show()
plt.figure(figsize=(8, 5))

plt.hist(df["area"], bins=30, edgecolor="black")

plt.title("Rozkład powierzchni nasion pszenicy")
plt.xlabel("Powierzchnia nasiona")
plt.ylabel("Liczba nasion")

plt.show()
plt.figure(figsize=(8, 5))

for variety in df["class"].unique():
    plt.hist(
        df[df["class"] == variety]["area"],
        bins=10,
        alpha=0.5,
        label=variety
    )

plt.title("Porównanie powierzchni nasion dla poszczególnych odmian")
plt.xlabel("Powierzchnia nasiona")
plt.ylabel("Liczba nasion")
plt.legend()

plt.show()
plt.figure(figsize=(8, 5))

for variety in df["class"].unique():
    plt.hist(
        df[df["class"] == variety]["kernel_length"],
        bins=10,
        alpha=0.5,
        label=variety
    )

plt.title("Porównanie długości nasion dla poszczególnych odmian")
plt.xlabel("Długość nasiona")
plt.ylabel("Liczba nasion")
plt.legend()

plt.show()

plt.figure(figsize=(8, 5))

for variety in df["class"].unique():
    plt.hist(
        df[df["class"] == variety]["kernel_width"],
        bins=10,
        alpha=0.5,
        label=variety
    )

plt.title("Porównanie szerokości nasion dla poszczególnych odmian")
plt.xlabel("Szerokość nasiona")
plt.ylabel("Liczba nasion")
plt.legend()

plt.show()
correlation_matrix = df.drop(columns=["class"]).corr()

print("\nMacierz korelacji:")
print(correlation_matrix)
# Wyświetlenie macierzy korelacji jako heatmapy
plt.figure(figsize=(10, 8))

plt.imshow(correlation_matrix, cmap="coolwarm", interpolation="nearest")

plt.colorbar(label="Współczynnik korelacji")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("Macierz korelacji cech nasion pszenicy")
plt.tight_layout()

varieties = df["class"].unique()

data = [
    df[df["class"] == variety]["area"]
    for variety in varieties
]

# Utworzenie wykresu pudełkowego
plt.figure(figsize=(8, 5))

plt.boxplot(data)

plt.xticks(range(1, len(varieties) + 1), varieties)

plt.title("Rozkład powierzchni nasion dla poszczególnych odmian")
plt.xlabel("Odmiana pszenicy")
plt.ylabel("Powierzchnia nasiona")

plt.show()

plt.show()

# Mediana powierzchni dla każdej odmiany
print("\nMediana powierzchni nasion:")
print(df.groupby("class")["area"].median())

# Rozrzut środkowych 50% danych (IQR)
print("\nRozstęp międzykwartylowy:")
print(
    df.groupby("class")["area"].quantile(0.75)
    - df.groupby("class")["area"].quantile(0.25))
if __name__ == '__main__':
    print()