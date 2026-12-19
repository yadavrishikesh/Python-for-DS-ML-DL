# %% [markdown]
# # Lab 2 · NumPy, pandas and plots on real data
# **Short course: Introduction to Python for Data Science, Machine & Deep Learning** — Rishikesh Yadav (IIT Mandi)
#
# ≈ 20 minutes. We meet the three libraries that almost every data-science notebook starts with:
#
# * **NumPy**: fast arrays and vectorised maths;
# * **pandas**: tables (`DataFrame`) with named columns: load, clean, filter, group;
# * **Matplotlib / seaborn**: plots, from quick looks to publication figures.
#
# Data: the **Palmer penguins** (344 penguins, 3 species, 3 islands in Antarctica; Gorman, Williams & Fraser 2014,
# collected at Palmer Station LTER; licence CC0). It is the friendly modern replacement for the iris data.

# %%
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
rng = np.random.default_rng(2026)          # one random generator, seeded: reproducible results
print("numpy", np.__version__, "| pandas", pd.__version__, "| seaborn", sns.__version__)

# %% [markdown]
# ## 1. NumPy: why arrays?
# A Python list can hold anything, so every `+` has to check types one element at a time. A NumPy array holds one
# type in one block of memory, and its operations run in compiled C. Let us time the sum of squares of a million numbers.

# %%
x_list = list(range(1_000_000))
x_arr = np.arange(1_000_000)

t0 = time.perf_counter(); s1 = sum(v * v for v in x_list); t_list = time.perf_counter() - t0
t0 = time.perf_counter(); s2 = int(np.sum(x_arr * x_arr)); t_np = time.perf_counter() - t0
print(f"pure Python: {t_list*1e3:7.1f} ms\nNumPy:       {t_np*1e3:7.1f} ms   -> about {t_list/t_np:.0f}x faster, same answer: {s1 == s2}")

# %% [markdown]
# **Shape, dtype, indexing.** Arrays have a `shape` (rows, columns, …) and a single `dtype`.
# `A[i, j]` picks an element, `A[:, j]` a column, and a Boolean mask `A[A > 5]` filters.

# %%
A = np.arange(12).reshape(3, 4)
print(A, "\nshape", A.shape, "dtype", A.dtype)
print("row 0:", A[0], "| column 1:", A[:, 1], "| > 5:", A[A > 5])
print("column means:", A.mean(axis=0), "| row sums:", A.sum(axis=1))

# %% [markdown]
# **Broadcasting.** When shapes differ, NumPy stretches the smaller array along the missing axis:
# a `(3, 4)` matrix minus a `(4,)` row vector subtracts the row from every row. This is how you centre the columns
# of a data matrix in one line.

# %%
col_means = A.mean(axis=0)            # shape (4,)
A_centred = A - col_means             # (3,4) - (4,) -> (3,4)
print(A_centred)
print(np.ones((3, 1)) * np.arange(4))   # (3,1) * (4,) -> (3,4): an "outer" product by broadcasting

# %% [markdown]
# **Linear algebra in one line.** Simulate $y = 2 + 3x + \varepsilon$ and recover the coefficients by least squares,
# $\hat{\boldsymbol\beta} = \arg\min_{\boldsymbol\beta}\|\mathbf y - X\boldsymbol\beta\|^2$.

# %%
n = 200
x = rng.uniform(0, 10, n)
y = 2 + 3 * x + rng.normal(0, 2, n)
X = np.column_stack([np.ones(n), x])            # design matrix with an intercept column
beta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
print("beta_hat =", beta_hat.round(3), " (truth: 2, 3)")

# %% [markdown]
# ## 2. pandas: tables with names
# A `DataFrame` is a table: each **column** is a `Series` with a name and one dtype; each row has an **index** label.
# We read the penguins from the course repository (or from the seaborn data repository as a fallback).

# %%
URLS = ["https://raw.githubusercontent.com/yadavrishikesh/Python-for-DS-ML-DL/main/data/penguins.csv",
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"]

def read_first(urls):
    for u in urls:
        try:
            return pd.read_csv(u)
        except Exception as err:          # no internet, file moved, ...
            print("could not read", u, "->", type(err).__name__)
    raise RuntimeError("no copy of the data could be read")

penguins = read_first(URLS)
penguins.head()

# %% [markdown]
# **First look**: size, column types, missing values, summaries. Do this with *every* new data set.

# %%
print(penguins.shape)
penguins.info()

# %%
penguins.describe().round(1)

# %%
print(penguins.isna().sum())
print(penguins["species"].value_counts())

# %% [markdown]
# **Selecting.** `df["col"]` gives one column, `df[["a", "b"]]` several. `.loc[rows, cols]` selects by *label*,
# `.iloc[i, j]` by *position*. A Boolean condition filters rows; combine conditions with `&` (and), `|` (or),
# with brackets around each condition.

# %%
print(penguins.loc[0:2, ["species", "body_mass_g"]])
print(penguins.iloc[-2:, :3])

heavy_gentoo = penguins[(penguins["species"] == "Gentoo") & (penguins["body_mass_g"] > 5500)]
print(len(heavy_gentoo), "Gentoo penguins heavier than 5.5 kg")

# %% [markdown]
# **Cleaning and new columns.** Drop the rows with missing measurements, then add body mass in kg.
# `.assign` returns a new DataFrame, which keeps the original intact and lets us *chain* steps.

# %%
df = (penguins
      .dropna()                                       # 344 -> 333 rows
      .assign(body_mass_kg=lambda d: d["body_mass_g"] / 1000,
              bill_ratio=lambda d: d["bill_length_mm"] / d["bill_depth_mm"]))
print(penguins.shape, "->", df.shape)
df.head(3)

# %% [markdown]
# **Group by: split → apply → combine.** Split the rows by species, compute a summary in each group, glue the
# results together. This one idea answers most "compare groups" questions.

# %%
df.groupby("species")[["bill_length_mm", "flipper_length_mm", "body_mass_kg"]].mean().round(2)

# %%
(df.groupby(["species", "sex"])
   .agg(n=("body_mass_kg", "size"), mass_mean=("body_mass_kg", "mean"), mass_sd=("body_mass_kg", "std"))
   .round(2))

# %%
pd.crosstab(df["species"], df["island"])      # which species live on which island?

# %% [markdown]
# ## 3. Plots
# **Matplotlib** is the engine: a `Figure` holds one or more `Axes` (panels); you draw on an `Axes`.
# The pattern `fig, ax = plt.subplots(...)` gives you both and works for every plot.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for sp, d in df.groupby("species"):
    ax[0].scatter(d["flipper_length_mm"], d["body_mass_kg"], s=14, alpha=0.7, label=sp)
ax[0].set(xlabel="flipper length (mm)", ylabel="body mass (kg)", title="Bigger flippers, heavier birds")
ax[0].legend()
ax[1].hist(df["bill_length_mm"], bins=30, color="tab:gray", edgecolor="white")
ax[1].set(xlabel="bill length (mm)", ylabel="count", title="A bimodal histogram: a hint of groups")
plt.tight_layout(); plt.show()

# %% [markdown]
# **seaborn** works directly with DataFrames: give it column names and a `hue` for colour.

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.scatterplot(data=df, x="bill_length_mm", y="bill_depth_mm", hue="species", style="sex", ax=ax[0])
sns.kdeplot(data=df, x="bill_length_mm", hue="species", fill=True, alpha=0.3, ax=ax[1])
sns.boxplot(data=df, x="species", y="body_mass_kg", hue="sex", ax=ax[2])
ax[0].set_title("Bill shape separates the species"); ax[1].set_title("The bimodal histogram, explained"); ax[2].set_title("Males are heavier in every species")
plt.tight_layout(); plt.show()

# %% [markdown]
# A **pair plot** shows every pairwise scatter plot at once: the quickest overview of a numeric data set.

# %%
sns.pairplot(df, vars=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
             hue="species", corner=True, plot_kws=dict(s=12, alpha=0.7), height=1.9)
plt.show()

# %% [markdown]
# ### Simpson's paradox, live
# Across *all* penguins, deeper bills go with *shorter* bills (negative correlation). Within *each* species the
# relation is **positive**. The pooled trend is driven by the species differences. Always ask: *what are the groups?*

# %%
print("pooled correlation:", round(df["bill_length_mm"].corr(df["bill_depth_mm"]), 2))
print(df.groupby("species")[["bill_length_mm", "bill_depth_mm"]].corr().iloc[0::2, 1].round(2))

g = sns.lmplot(data=df, x="bill_length_mm", y="bill_depth_mm", hue="species", height=3.6, aspect=1.4,
               scatter_kws=dict(s=10, alpha=0.6))
sns.regplot(data=df, x="bill_length_mm", y="bill_depth_mm", scatter=False, color="black",
            line_kws=dict(ls="--"), ax=g.ax)
g.ax.set_title("dashed: pooled fit (negative) | coloured: within species (positive)"); plt.show()

# %% [markdown]
# ## ✍️ Exercises (about 6 minutes)
# **E1.** Which island has the heaviest penguins on average? (one `groupby` line)
#
# **E2.** Add a column `big` that is `True` when `body_mass_kg` is above the median of *its own species*.
# Hint: `df.groupby("species")["body_mass_kg"].transform("median")`.
#
# **E3.** Make a seaborn `violinplot` of `flipper_length_mm` by `island`, coloured by `species`.

# %%
# E1: your code here


# %%
# E2: your code here


# %%
# E3: your code here


# %% [markdown]
# <details><summary><b>Show solution</b></summary>
#
# ```python
# # E1
# df.groupby("island")["body_mass_kg"].mean().sort_values(ascending=False)
# # E2
# df["big"] = df["body_mass_kg"] > df.groupby("species")["body_mass_kg"].transform("median")
# df["big"].mean()          # about one half, by construction
# # E3
# sns.violinplot(data=df, x="island", y="flipper_length_mm", hue="species"); plt.show()
# ```
# </details>

# %%
print(df.groupby("island")["body_mass_kg"].mean().sort_values(ascending=False).round(2))
df["big"] = df["body_mass_kg"] > df.groupby("species")["body_mass_kg"].transform("median")
print("share of 'big' penguins:", round(df["big"].mean(), 2))
sns.violinplot(data=df, x="island", y="flipper_length_mm", hue="species"); plt.show()

# %% [markdown]
# **Saving your work.** `df.to_csv("penguins_clean.csv", index=False)` writes a file; in Colab it appears in the
# folder icon on the left and disappears when the runtime stops, so download it or save it to Google Drive.
#
# **Next: notebook 03, a machine-learning workflow with scikit-learn.**

# %%
df.to_csv("penguins_clean.csv", index=False)
print(pd.read_csv("penguins_clean.csv").shape)
