from main import df
import matplotlib.pyplot as plt

print("\nLiczba nasion w poszczególnych klasach:")
print(df["class"].value_counts())


print("\nInformacje o zbiorze:")
df.info()


print("\nPodstawowe statystyki:")
print(df.describe())


print("\nRozmiar zbioru:")
print(df.shape)
class_counts = df["class"].value_counts()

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


plt.figure(figsize=(8, 5))

plt.boxplot(data)

plt.xticks(range(1, len(varieties) + 1), varieties)

plt.title("Rozkład powierzchni nasion dla poszczególnych odmian")
plt.xlabel("Odmiana pszenicy")
plt.ylabel("Powierzchnia nasiona")

plt.show()

plt.show()


print("\nMediana powierzchni nasion:")
print(df.groupby("class")["area"].median())


print("\nRozstęp międzykwartylowy:")
print(
    df.groupby("class")["area"].quantile(0.75)
    - df.groupby("class")["area"].quantile(0.25))

liczba_klas = df["class"].value_counts().sort_index()


nazwy = ["Kama", "Rosa", "Canadian"]


plt.figure(figsize=(7, 7))
plt.pie(
    liczba_klas,
    labels=nazwy,
    autopct="%1.1f%%",
    startangle=90,
    explode=(0.05, 0.05, 0.05)
)

plt.title("Udział poszczególnych odmian nasion")
plt.axis("equal")
plt.show()