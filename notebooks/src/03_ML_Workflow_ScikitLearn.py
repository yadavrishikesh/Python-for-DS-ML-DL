# %% [markdown]
# # Lab 3 · A machine-learning workflow with scikit-learn
# **Short course: Introduction to Python for Data Science, Machine & Deep Learning** — Rishikesh Yadav (IIT Mandi)
#
# ≈ 15 minutes. The workflow from the slides, step by step:
#
# **data → split (train / test) → preprocess → fit → validate (cross-validation) → test once → interpret**
#
# Every scikit-learn model has the same three verbs: `fit(X, y)` learns from data, `predict(X)` makes predictions,
# and transformers have `transform(X)`. Learn them once, use them for 100+ models.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report, mean_squared_error

sns.set_theme(style="whitegrid")
SEED = 2026
print("scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. The data and the question
# Can we tell the **species** of a penguin from its measurements, island and sex? This is *classification*.

# %%
URLS = ["https://raw.githubusercontent.com/yadavrishikesh/Python-for-DS-ML-DL/main/data/penguins.csv",
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"]
for u in URLS:
    try:
        penguins = pd.read_csv(u); break
    except Exception as err:
        print("could not read", u, "->", type(err).__name__)

df = penguins.dropna().reset_index(drop=True)
num_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
cat_cols = ["island", "sex"]
X, y = df[num_cols + cat_cols], df["species"]
print(X.shape, y.value_counts().to_dict())

# %% [markdown]
# ## 2. Split first, look later
# The **test set** is locked away until the very end: it plays the role of *new* penguins. `stratify=y` keeps the
# species proportions equal in both parts.

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
print("train:", X_train.shape, "test:", X_test.shape)

# %% [markdown]
# ## 3. Preprocess + model = one `Pipeline`
# Numbers get standardised (mean 0, sd 1); categories get one-hot encoded (one 0/1 column per level).
# Putting the preprocessing *inside* the pipeline means it is learned from the training data only:
# no information leaks from the test set.

# %%
preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
logreg = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000))])
logreg.fit(X_train, y_train)
print("training accuracy:", round(logreg.score(X_train, y_train), 3))

# %% [markdown]
# ## 4. Validate with cross-validation (on the training set only)
# $k$-fold CV: split the training data into $k$ folds, train on $k-1$, score on the one left out, rotate.
# The spread across folds tells you how much the score would move with a different sample.

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models = {
    "logistic regression": logreg,
    "random forest": Pipeline([("prep", preprocess), ("model", RandomForestClassifier(n_estimators=300, random_state=SEED))]),
    "logistic, bill only": Pipeline([("prep", ColumnTransformer([("num", StandardScaler(), ["bill_length_mm"])])),
                                     ("model", LogisticRegression(max_iter=1000))]),
}
for name, m in models.items():
    s = cross_val_score(m, X_train, y_train, cv=cv)
    print(f"{name:22s} CV accuracy {s.mean():.3f} ± {s.std():.3f}")

# %% [markdown]
# ## 5. Tune a hyper-parameter with `GridSearchCV`
# `C` is the inverse strength of the L2 penalty in logistic regression (small `C` = strong shrinkage).
# The grid search runs CV for each value and refits the best one on all training data.

# %%
grid = GridSearchCV(logreg, {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]}, cv=cv)
grid.fit(X_train, y_train)
print("best C:", grid.best_params_, "| CV accuracy:", round(grid.best_score_, 3))
print(pd.Series(grid.cv_results_["mean_test_score"], index=grid.param_grid["model__C"]).round(3))

# %% [markdown]
# ## 6. Test once, then interpret

# %%
best = grid.best_estimator_
y_pred = best.predict(X_test)
print("TEST accuracy:", round(accuracy_score(y_test, y_pred), 3))
print(classification_report(y_test, y_pred, digits=3))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues"); plt.title("Test set"); plt.show()

# %% [markdown]
# Which features does the random forest use? (Impurity-based importances: quick, but biased towards
# continuous features; `sklearn.inspection.permutation_importance` is the careful version.)

# %%
rf = models["random forest"].fit(X_train, y_train)
names = rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values()
imp.plot.barh(figsize=(6, 3.5), color="tab:green"); plt.title("Random forest feature importance"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7. Data leakage: how to get ~90% accuracy on pure noise
# 100 "patients", 5,000 random features, labels from a coin toss: no model can beat 50% honestly.
# **Wrong:** pick the 20 features most associated with the label using *all* the data, then cross-validate.
# **Right:** put the feature selection *inside* the pipeline, so each CV fold selects its own features.

# %%
rng_noise = np.random.default_rng(1)
Xn = rng_noise.normal(size=(100, 5000))
yn = rng_noise.integers(0, 2, 100)

from sklearn.model_selection import RepeatedStratifiedKFold
cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1)   # 25 fits: a steadier estimate
X_sel = SelectKBest(f_classif, k=20).fit_transform(Xn, yn)                 # looked at all labels!
wrong = cross_val_score(LogisticRegression(max_iter=1000), X_sel, yn, cv=cv_rep).mean()
right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), Xn, yn, cv=cv_rep).mean()
print(f"leaky CV accuracy:  {wrong:.2f}   <- looks like a Nature paper")
print(f"honest CV accuracy: {right:.2f}   <- about a coin toss, as it must be")

# %% [markdown]
# ## 8. Regression and over-fitting in one picture
# Fit polynomials of increasing degree to 30 noisy points from a smooth curve. Training error always falls;
# test error falls, then **rises**: the model starts fitting the noise.

# %%
rng = np.random.default_rng(SEED)
f = lambda x: np.sin(2 * np.pi * x)
x_tr = rng.uniform(0, 1, 30); y_tr = f(x_tr) + rng.normal(0, 0.25, 30)
x_te = rng.uniform(0, 1, 500); y_te = f(x_te) + rng.normal(0, 0.25, 500)
degrees = range(1, 16)
err = []
for d in degrees:
    m = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression()).fit(x_tr[:, None], y_tr)
    err.append([mean_squared_error(y_tr, m.predict(x_tr[:, None])), mean_squared_error(y_te, m.predict(x_te[:, None]))])
err = np.array(err)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(degrees, err[:, 0], "o-", label="training"); ax[0].plot(degrees, err[:, 1], "s-", label="test")
ax[0].set(yscale="log", xlabel="polynomial degree", ylabel="mean squared error", title="Under-fit → good → over-fit"); ax[0].legend()
grid_x = np.linspace(0, 1, 300)[:, None]
ax[1].scatter(x_tr, y_tr, color="k", s=15, zorder=3)
for d, c in [(1, "tab:blue"), (4, "tab:green"), (15, "tab:red")]:
    m = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression()).fit(x_tr[:, None], y_tr)
    ax[1].plot(grid_x, m.predict(grid_x), color=c, label=f"degree {d}")
ax[1].plot(grid_x, f(grid_x), "k--", lw=1, label="truth"); ax[1].set_ylim(-2, 2); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## ✍️ Exercises (about 4 minutes)
# **E1.** Replace the logistic regression by `sklearn.neighbors.KNeighborsClassifier(n_neighbors=5)` inside the same
# pipeline and compare its CV accuracy. Then try it *without* the `StandardScaler`: why does the accuracy drop?
#
# **E2.** Predict `body_mass_g` (regression!) from the other measurements with `LinearRegression` and report the
# test RMSE in grams.

# %%
# E1: your code here


# %%
# E2: your code here


# %% [markdown]
# <details><summary><b>Show solution</b></summary>
#
# ```python
# from sklearn.neighbors import KNeighborsClassifier
# knn = Pipeline([("prep", preprocess), ("model", KNeighborsClassifier(5))])
# print(cross_val_score(knn, X_train, y_train, cv=cv).mean())
# raw = Pipeline([("prep", ColumnTransformer([("num", "passthrough", num_cols)])), ("model", KNeighborsClassifier(5))])
# print(cross_val_score(raw, X_train, y_train, cv=cv).mean())
# # Without scaling, body mass (thousands of grams) dominates every distance: kNN ignores the bills.
#
# feats = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]
# Xtr, Xte, ytr, yte = train_test_split(df[feats], df["body_mass_g"], test_size=0.25, random_state=SEED)
# lm = LinearRegression().fit(Xtr, ytr)
# print("test RMSE (g):", mean_squared_error(yte, lm.predict(Xte)) ** 0.5)
# ```
# </details>

# %%
from sklearn.neighbors import KNeighborsClassifier
knn = Pipeline([("prep", preprocess), ("model", KNeighborsClassifier(5))])
raw = Pipeline([("prep", ColumnTransformer([("num", "passthrough", num_cols)])), ("model", KNeighborsClassifier(5))])
print("kNN, scaled:  ", round(cross_val_score(knn, X_train, y_train, cv=cv).mean(), 3))
print("kNN, unscaled:", round(cross_val_score(raw, X_train, y_train, cv=cv).mean(), 3))

feats = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]
Xtr, Xte, ytr, yte = train_test_split(df[feats], df["body_mass_g"], test_size=0.25, random_state=SEED)
lm = LinearRegression().fit(Xtr, ytr)
print("body mass, test RMSE (g):", round(mean_squared_error(yte, lm.predict(Xte)) ** 0.5, 1))

# %% [markdown]
# **Next: notebook 04, the same ideas with neural networks (PyTorch, Keras) and a first taste of TensorFlow Probability.**
