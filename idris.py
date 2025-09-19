# =========================================
# Task 1: Load and Explore the Dataset
# =========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Error handling while loading
try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # pandas DataFrame
    
    print("Dataset loaded successfully!\n")
    
except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print("Unexpected error occurred:", e)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Dataset info
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values per Column:")
print(df.isnull().sum())

# Cleaning (if missing values exist, drop or fill)
if df.isnull().values.any():
    df = df.fillna(df.mean(numeric_only=True))  # fill missing with column means
    print("\nMissing values handled by filling with mean.")
else:
    print("\nNo missing values found.")


# =========================================
# Task 2: Basic Data Analysis
# =========================================

# Basic statistics
print("\nBasic Statistics of Numerical Columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
grouped = df.groupby("target").mean()
print("\nMean of numerical columns grouped by species:")
print(grouped)

# Map species names
df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))

# Interesting finding
print("\nObservation:")
print("Setosa flowers generally have smaller sepal and petal measurements, while Virginica has the largest.")


# =========================================
# Task 3: Data Visualization
# =========================================

# Set a nice style
sns.set(style="whitegrid", palette="muted")

# 1. Line chart: petal length trends (just plotting first 30 samples as example time series)
plt.figure(figsize=(8,5))
plt.plot(df.index[:30], df["petal length (cm)"][:30], marker='o', linestyle='-')
plt.title("Petal Length Trend (first 30 samples)")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.show()

# 2. Bar chart: average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean", ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: distribution of sepal length
plt.figure(figsize=(8,5))
plt.hist(df["sepal length (cm)"], bins=20, edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
