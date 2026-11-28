# %% [markdown]
# # Exploratory Data Analysis (EDA) on the Titanic Dataset
# **Goal:** clean the Titanic passenger data with pandas and find out who was most likely to survive.

# %% [markdown]
# ## Step 1 - My three questions
# 1. Did women survive more than men?
# 2. Did ticket class matter?
# 3. Was age related to survival?

# %%
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)

# %% [markdown]
# ## Step 2 - Load and look

# %%
df = sns.load_dataset("titanic")
print("Shape (rows, columns):", df.shape)
df.head()

# %%
df.info()

# %%
df.describe()

# %%
# Categorical columns summary
df.describe(include=["object", "category"])

# %% [markdown]
# **What each column means**
#
# | Column | Meaning |
# |---|---|
# | survived | 0 = died, 1 = survived (target) |
# | pclass | Ticket class: 1 = upper, 2 = middle, 3 = lower |
# | sex | male / female |
# | age | Age in years |
# | sibsp | Number of siblings/spouses aboard |
# | parch | Number of parents/children aboard |
# | fare | Ticket price |
# | embarked | Port of embarkation: C = Cherbourg, Q = Queenstown, S = Southampton |
# | class | Same as pclass, as a category (First/Second/Third) |
# | who | man / woman / child |
# | adult_male | True if adult male |
# | deck | Cabin deck letter |
# | embark_town | Town name for the embarkation port |
# | alive | yes/no version of survived |
# | alone | True if travelling with no family |

# %% [markdown]
# ## Step 3 - Find missing values

# %%
missing = pd.DataFrame({
    "missing": df.isna().sum(),
    "percent": (df.isna().mean() * 100).round(1),
})
missing[missing["missing"] > 0].sort_values("missing", ascending=False)

# %% [markdown]
# `deck` is mostly empty (~77% missing), `age` is missing for ~20% of passengers,
# and `embarked` / `embark_town` have just 2 missing values each.

# %% [markdown]
# ## Step 4 - Fix them with a reason
#
# - **age -> median age of the same class and sex.** Age differs a lot between groups
#   (first-class passengers were older on average), so a group median is more realistic than one global
#   value. The median is also not distorted by a few very old or very young passengers.
# - **deck -> drop the column.** About 77% of values are missing, so any fill would be mostly invented data.
# - **embarked / embark_town -> most common value (mode).** Only 2 rows are missing, so filling with the
#   most frequent port changes almost nothing and lets us keep those passengers.

# %%
df_clean = df.copy()

# age: median of same pclass + sex
df_clean["age"] = df_clean["age"].fillna(
    df_clean.groupby(["pclass", "sex"])["age"].transform("median")
)

# embarked + embark_town: mode
df_clean["embarked"] = df_clean["embarked"].fillna(df_clean["embarked"].mode()[0])
df_clean["embark_town"] = df_clean["embark_town"].fillna(df_clean["embark_town"].mode()[0])

# deck: drop
df_clean = df_clean.drop(columns=["deck"])

print("Missing values after cleaning:")
print(df_clean.isna().sum()[lambda s: s > 0] if df_clean.isna().sum().any() else "None - all filled")

# %% [markdown]
# ## Step 5 - Check duplicates and data types

# %%
n_dups = df_clean.duplicated().sum()
print("Duplicate rows:", n_dups)

# %% [markdown]
# **Decision:** this dataset has no passenger name or ID column, so two different passengers with the same
# class, sex, age, fare, port and outcome look identical. These are very likely *different people*, not
# data-entry errors, so I **keep** them instead of dropping rows blindly.

# %%
df_clean.dtypes

# %%
# Make types explicit: categories for labels, integers/floats for numbers
for col in ["sex", "embarked", "embark_town", "who", "alive"]:
    df_clean[col] = df_clean[col].astype("category")

df_clean["survived"] = df_clean["survived"].astype(int)
df_clean["pclass"] = df_clean["pclass"].astype(int)
df_clean["age"] = df_clean["age"].astype(float)
df_clean["fare"] = df_clean["fare"].astype(float)

df_clean.dtypes

# %% [markdown]
# ## Step 6 - Group and compare

# %%
overall = df_clean["survived"].mean()
print(f"Overall survival rate: {overall:.1%}")

# %%
# By sex
by_sex = (
    df_clean.groupby("sex", observed=True)["survived"]
    .agg(survival_rate="mean", passengers="count")
    .sort_values("survival_rate", ascending=False)
    .round(2)
)
by_sex

# %%
# By class
by_class = (
    df_clean.groupby("pclass")["survived"]
    .agg(survival_rate="mean", passengers="count")
    .sort_values("survival_rate", ascending=False)
    .round(2)
)
by_class

# %%
# By age band
df_clean["age_band"] = pd.cut(
    df_clean["age"],
    bins=[0, 12, 18, 40, 60, 100],
    labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"],
)
by_age = (
    df_clean.groupby("age_band", observed=True)["survived"]
    .agg(survival_rate="mean", passengers="count")
    .sort_values("survival_rate", ascending=False)
    .round(2)
)
by_age

# %%
# Bonus: sex and class together
by_sex_class = (
    df_clean.groupby(["sex", "pclass"], observed=True)["survived"]
    .mean()
    .unstack()
    .round(2)
)
by_sex_class

# %%
# Bonus: embarkation port and travelling alone
print(df_clean.groupby("embark_town", observed=True)["survived"].agg(["mean", "count"]).round(2))
print()
print(df_clean.groupby("alone")["survived"].agg(["mean", "count"]).round(2))

# %% [markdown]
# ### Charts

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

by_sex["survival_rate"].plot(kind="bar", ax=axes[0], color=["#2a9d8f", "#e76f51"])
axes[0].set_title("Survival rate by sex")

by_class["survival_rate"].sort_index().plot(kind="bar", ax=axes[1], color="#264653")
axes[1].set_title("Survival rate by class")

by_age["survival_rate"].reindex(["Child", "Teen", "Adult", "Middle-aged", "Senior"]).plot(
    kind="bar", ax=axes[2], color="#e9c46a"
)
axes[2].set_title("Survival rate by age band")

for ax in axes:
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
axes[0].set_ylabel("Survival rate")
plt.tight_layout()
plt.show()

# %%
sns.heatmap(by_sex_class, annot=True, cmap="YlGnBu", vmin=0, vmax=1)
plt.title("Survival rate by sex and class")
plt.show()

# %% [markdown]
# ## Step 7 - Answers to my questions
# The sentences below are generated from the data, so the numbers always match the tables above.

# %%
f_rate = by_sex.loc["female", "survival_rate"]
m_rate = by_sex.loc["male", "survival_rate"]
c1, c2, c3 = (by_class.loc[i, "survival_rate"] for i in (1, 2, 3))
child = by_age.loc["Child", "survival_rate"]
senior = by_age.loc["Senior", "survival_rate"]
corr_age = df_clean["age"].corr(df_clean["survived"])

print(f"Q1. Women survived at about {f_rate:.0%} compared with about {m_rate:.0%} for men.")
print(f"Q2. Yes - survival fell from {c1:.0%} in first class to {c2:.0%} in second class "
      f"and {c3:.0%} in third class.")
print(f"Q3. Only weakly overall (correlation {corr_age:.2f}), but children (12 and under) survived at "
      f"about {child:.0%} versus {senior:.0%} for seniors (60+).")

# %% [markdown]
# **Caution:** these are associations, not proof of cause. Sex, class and age overlap (for example, many
# third-class passengers were men), and the "women and children first" rule, cabin location and other
# factors may all play a part.
#
# ## Summary of findings
# 1. **Sex was the strongest factor:** women survived far more often than men (see Q1 above).
# 2. **Ticket class mattered:** survival dropped steadily from first to third class (see Q2).
# 3. **Age mattered mostly for children:** young children had the best odds, while adults and seniors had
#    lower odds (see Q3).
# 4. **Combined:** first/second-class women had the highest survival rates; third-class men had the lowest
#    (see the heatmap).
