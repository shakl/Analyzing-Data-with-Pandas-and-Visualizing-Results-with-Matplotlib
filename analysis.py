# ---------------------------------------------------------
# Analyzing Data with Pandas and Visualizing Using Matplotlib
# ---------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend (no Tkinter needed)

plt.savefig("plot.png")

import seaborn as sns
from sklearn.datasets import load_iris

# Use seaborn styling
sns.set_style("whitegrid")


# ---------------------------------------------------------
# Load Dataset
# ---------------------------------------------------------

def load_dataset():
    try:
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
        print("Dataset loaded successfully.\n")
        return df
    except Exception as e:
        print("Error loading dataset:", e)


df = load_dataset()


# ---------------------------------------------------------
# Explore Dataset
# ---------------------------------------------------------

print("FIRST 5 ROWS:")
print(df.head(), "\n")

print("DATASET INFO:")
print(df.info(), "\n")

print("MISSING VALUES:")
print(df.isnull().sum(), "\n")


# ---------------------------------------------------------
# Basic Analysis
# ---------------------------------------------------------

print("DESCRIPTIVE STATISTICS:")
print(df.describe(), "\n")

print("MEAN VALUES GROUPED BY SPECIES:")
species_mean = df.groupby("species").mean()
print(species_mean, "\n")

print("OBSERVATIONS:")
print("- Setosa has the smallest petal size.")
print("- Virginica has the largest measurements overall.\n")


# ---------------------------------------------------------
# Visualizations
# ---------------------------------------------------------

# Line Chart: Average petal length per species
plt.figure(figsize=(8, 5))
plt.plot(species_mean.index, species_mean["petal length (cm)"], marker="o")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.savefig("line_chart_petal_length.png")
plt.show()


# Bar Chart: Average sepal width
plt.figure(figsize=(8, 5))
plt.bar(species_mean.index, species_mean["sepal width (cm)"])
plt.title("Average Sepal Width per Species")
plt.xlabel("Species")
plt.ylabel("Sepal Width (cm)")
plt.savefig("bar_chart_sepal_width.png")
plt.show()


# Histogram: Sepal length distribution
plt.figure(figsize=(8, 5))
plt.hist(df["sepal length (cm)"], bins=15, edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.savefig("histogram_sepal_length.png")
plt.show()


# Scatter Plot: Sepal vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="petal length (cm)",
    hue="species",
    palette="Set1",
)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.savefig("scatter_sepal_vs_petal.png")
plt.show()


print("\nAnalysis complete. All plots displayed and saved successfully.")

