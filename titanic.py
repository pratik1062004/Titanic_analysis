import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("titanic-Dataset.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isna().sum())

group_median = df.groupby(
    ["Pclass", "Sex"]
)["Age"].transform("median")

df["Age"] = df["Age"].fillna(group_median)

df["Age"] = df["Age"].fillna(df["Age"].median())

df.drop("Cabin", axis=1, inplace=True)

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

print("\nMissing Values After Cleaning:")
print(df.isna().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nData Types Before Conversion:")
print(df.dtypes)

df["Sex"] = df["Sex"].astype("category")
df["Pclass"] = df["Pclass"].astype("category")
df["Embarked"] = df["Embarked"].astype("category")

print("\nData Types After Conversion:")
print(df.dtypes)


survival_by_sex = (
    df.groupby("Sex", observed=True)["Survived"].mean() * 100
)

print("\nSurvival Rate by Gender:")
print(survival_by_sex.sort_values(ascending=False))

survival_by_class = (
    df.groupby("Pclass", observed=True)["Survived"].mean() * 100
)

print("\nSurvival Rate by Passenger Class:")
print(survival_by_class.sort_values(ascending=False))

bins = [0, 12, 19, 39, 59, 100]

labels = ["Child", "Teenager", "Young Adult", "Adult", "Senior"]

df["Age_Band"] = pd.cut(
    df["Age"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

survival_by_age = (
    df.groupby("Age_Band", observed=True)["Survived"].mean() * 100
)

print("\nSurvival Rate by Age Group:")
print(survival_by_age.sort_values(ascending=False))

survival_by_sex.plot(
    kind="bar",
    title="Survival Rate by Gender"
)

plt.xlabel("Gender")
plt.ylabel("Survival Rate (%)")
plt.tight_layout()
plt.show()

survival_by_class.plot(
    kind="bar",
    title="Survival Rate by Passenger Class"
)

plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate (%)")
plt.tight_layout()
plt.show()

survival_by_age.plot(
    kind="bar",
    title="Survival Rate by Age Group"
)

plt.xlabel("Age Group")
plt.ylabel("Survival Rate (%)")
plt.tight_layout()
plt.show()

print("\nFinal Dataset:")
print(df.head())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nAnalysis Completed Successfully!")
