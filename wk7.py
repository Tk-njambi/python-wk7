import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = iris.target_names[iris.target]
except Exception as e:
    print("Error loading dataset:", e)

# First look at the data
print(df.head())
print(df.info())
print(df.isnull().sum())

# Drop missing values just in case
df = df.dropna()

# Basic stats
print(df.describe())

# Group by species
print(df.groupby("species").mean())

# Line chart
df_sorted = df.sort_values(by="sepal length (cm)")
plt.plot(df_sorted.index, df_sorted["sepal length (cm)"].cumsum())
plt.title("Cumulative Sepal Length")
plt.xlabel("Index")
plt.ylabel("Total Sepal Length")
plt.show()

# Bar chart
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length by Species")
plt.show()

# Histogram
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Sepal Width Distribution")
plt.show()

# Scatter plot
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal vs Petal Length")
plt.show()
