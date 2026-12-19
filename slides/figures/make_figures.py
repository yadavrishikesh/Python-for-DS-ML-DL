"""Figures for the slides of "Introduction to Python for Data Science, Machine & Deep Learning".
Run from this folder:  python make_figures.py
Needs numpy, pandas, matplotlib, seaborn, scikit-learn. Reads ../../data/penguins.csv.
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
PAL = {"Adelie": "#E08214", "Chinstrap": "#6A51A3", "Gentoo": "#2F6F5E"}
rng = np.random.default_rng(2026)
penguins = pd.read_csv("../../data/penguins.csv").dropna()

# ---------------------------------------------------------------- 1. speed: lists vs NumPy
def timeit(f, reps=3):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    return best

N = 1_000_000
L = list(range(N)); A = np.arange(N, dtype=float)
m = 150
Ml = [[float(i + j) for j in range(m)] for i in range(m)]; Ma = np.array(Ml)
tests = {
    "sum of squares\n($10^6$ numbers)": (lambda: sum(v * v for v in L), lambda: np.sum(A * A)),
    "add two vectors\n($10^6$ numbers)": (lambda: [a + b for a, b in zip(L, L)], lambda: A + A),
    "matrix product\n($150\\times150$)": (lambda: [[sum(Ml[i][k] * Ml[k][j] for k in range(m)) for j in range(m)] for i in range(m)],
                                       lambda: Ma @ Ma),
}
res = {k: (timeit(a, 1 if "matrix" in k else 3), timeit(b)) for k, (a, b) in tests.items()}
fig, ax = plt.subplots(figsize=(6.2, 2.7))
ypos = np.arange(len(res))
ax.barh(ypos + 0.2, [v[0] * 1e3 for v in res.values()], height=0.38, color="#B03A2E", label="pure Python (lists)")
ax.barh(ypos - 0.2, [v[1] * 1e3 for v in res.values()], height=0.38, color="#306998", label="NumPy")
for i, (k, (a, b)) in enumerate(res.items()):
    ax.text(a * 1e3 * 1.15, i + 0.2, f"{a*1e3:,.0f} ms", va="center", fontsize=8)
    ax.text(b * 1e3 * 1.15, i - 0.2, f"{b*1e3:.2f} ms  ({a/b:,.0f}x faster)", va="center", fontsize=8, color="#306998")
ax.set_xscale("log"); ax.set_yticks(ypos); ax.set_yticklabels(res.keys(), fontsize=8)
ax.set_xlabel("time (milliseconds, log scale; this laptop)"); ax.set_xlim(right=ax.get_xlim()[1] * 30)
ax.legend(fontsize=8, loc="lower right", frameon=False)
plt.tight_layout(); fig.savefig("speed.pdf"); plt.close(fig)
print("speed:", {k.split(chr(10))[0]: round(a / b) for k, (a, b) in res.items()})

# ---------------------------------------------------------------- 2. Anscombe's quartet
x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ans = {"I": (x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
       "II": (x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
       "III": (x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
       "IV": ([8] * 7 + [19] + [8] * 3, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])}
fig, ax = plt.subplots(1, 4, figsize=(9.5, 2.4), sharey=True)
for a, (k, (xx, yy)) in zip(ax, ans.items()):
    xx, yy = np.array(xx, float), np.array(yy)
    b1, b0 = np.polyfit(xx, yy, 1)
    a.scatter(xx, yy, color="#306998", s=18, zorder=3)
    a.plot([3, 20], [b0 + b1 * 3, b0 + b1 * 20], color="#B03A2E", lw=1)
    a.set_title(f"{k}:  mean {yy.mean():.2f}, r = {np.corrcoef(xx, yy)[0,1]:.2f}", fontsize=8.5)
    a.set_xlim(3, 20)
plt.tight_layout(); fig.savefig("anscombe.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 3. penguins: Simpson's paradox
fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
sns.scatterplot(data=penguins, x="flipper_length_mm", y="body_mass_g", hue="species", palette=PAL, s=14, ax=ax[0], legend=False)
ax[0].set(xlabel="flipper length (mm)", ylabel="body mass (g)", title="Bigger flippers, heavier birds")
for sp, d in penguins.groupby("species"):
    ax[1].scatter(d["bill_length_mm"], d["bill_depth_mm"], s=12, color=PAL[sp], alpha=0.7, label=sp)
    b1, b0 = np.polyfit(d["bill_length_mm"], d["bill_depth_mm"], 1)
    xs = np.linspace(d["bill_length_mm"].min(), d["bill_length_mm"].max(), 10); ax[1].plot(xs, b0 + b1 * xs, color=PAL[sp], lw=2)
b1, b0 = np.polyfit(penguins["bill_length_mm"], penguins["bill_depth_mm"], 1)
xs = np.linspace(32, 60, 10); ax[1].plot(xs, b0 + b1 * xs, "k--", lw=1.5, label="all penguins")
ax[1].set(xlabel="bill length (mm)", ylabel="bill depth (mm)", title="Simpson's paradox: pooled slope < 0, within species > 0")
ax[1].title.set_fontsize(9); ax[1].legend(fontsize=7, frameon=False, ncol=2)
plt.tight_layout(); fig.savefig("penguins.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 4. decision regions
Xp = penguins[["bill_length_mm", "bill_depth_mm"]].to_numpy(); yp = penguins["species"].to_numpy()
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xp, yp)
gx, gy = np.meshgrid(np.linspace(31, 61, 300), np.linspace(12.5, 22, 300))
Z = clf.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
codes = {s: i for i, s in enumerate(PAL)}
fig, ax = plt.subplots(figsize=(4.3, 3.0))
ax.contourf(gx, gy, np.vectorize(codes.get)(Z), levels=[-0.5, 0.5, 1.5, 2.5], colors=[PAL[s] for s in PAL], alpha=0.18)
for sp in PAL:
    d = penguins[penguins.species == sp]; ax.scatter(d.bill_length_mm, d.bill_depth_mm, s=10, color=PAL[sp], label=sp)
ax.set(xlabel="bill length (mm)", ylabel="bill depth (mm)", title=f"Logistic regression: training accuracy {clf.score(Xp, yp):.2f}")
ax.title.set_fontsize(9); ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); fig.savefig("decision.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 5. over-fitting
f = lambda x: np.sin(2 * np.pi * x)
x_tr = rng.uniform(0, 1, 30); y_tr = f(x_tr) + rng.normal(0, 0.25, 30)
x_te = rng.uniform(0, 1, 500); y_te = f(x_te) + rng.normal(0, 0.25, 500)
deg = np.arange(1, 16); err = []
fit = lambda d: make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression()).fit(x_tr[:, None], y_tr)
for d in deg:
    mdl = fit(d); err.append([mean_squared_error(y_tr, mdl.predict(x_tr[:, None])), mean_squared_error(y_te, mdl.predict(x_te[:, None]))])
err = np.array(err)
fig, ax = plt.subplots(1, 2, figsize=(9, 2.9))
gxx = np.linspace(0, 1, 300)[:, None]
ax[0].scatter(x_tr, y_tr, color="k", s=12, zorder=3)
for d, c in [(1, "#306998"), (4, "#2F6F5E"), (15, "#B03A2E")]:
    ax[0].plot(gxx, fit(d).predict(gxx), color=c, lw=1.8, label=f"degree {d}")
ax[0].plot(gxx, f(gxx), "k--", lw=1, label="truth"); ax[0].set_ylim(-2, 2); ax[0].legend(fontsize=7, frameon=False, ncol=2)
ax[0].set_title("30 noisy points, three polynomials", fontsize=9)
ax[1].plot(deg, err[:, 0], "o-", color="#306998", ms=4, label="training error")
ax[1].plot(deg, err[:, 1], "s-", color="#B03A2E", ms=4, label="test error")
ax[1].axvspan(3.5, 6.5, color="#2F6F5E", alpha=0.12); ax[1].text(5, err.max() * 0.5, "just right", ha="center", fontsize=8, color="#2F6F5E")
ax[1].set(yscale="log", xlabel="polynomial degree (model complexity)", ylabel="mean squared error")
ax[1].set_title("under-fit  →  good  →  over-fit", fontsize=9); ax[1].legend(fontsize=7, frameon=False)
plt.tight_layout(); fig.savefig("overfit.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 6. anatomy of a matplotlib figure
fig, ax = plt.subplots(figsize=(5.4, 3.1))
xs = np.linspace(0, 10, 100)
ax.plot(xs, np.sin(xs), label="sin(x)", color="#306998"); ax.plot(xs, np.cos(xs), label="cos(x)", color="#E08214", ls="--")
ax.set(title="Axes title", xlabel="x label", ylabel="y label"); ax.legend(loc="lower left", fontsize=8)
fig.patch.set_facecolor("#F3F6FB")
kw = dict(fontsize=8, color="#B03A2E", arrowprops=dict(arrowstyle="->", color="#B03A2E"))
ax.annotate("Line (ax.plot)", xy=(1.6, np.sin(1.6)), xytext=(2.8, 1.25), **kw)
ax.annotate("Legend", xy=(1.8, -0.75), xytext=(3.4, -0.62), **kw)
ax.annotate("Tick label", xy=(6, -1.1), xytext=(6.6, -0.62), **kw)
ax.annotate("Axes = one panel\n(the thing you draw on)", xy=(9.6, 0.92), xytext=(6.6, 1.25), **kw)
fig.text(0.99, 0.02, "Figure = the whole canvas", ha="right", fontsize=8, color="#B03A2E")
ax.set_ylim(-1.15, 1.55)
plt.tight_layout(); fig.savefig("mpl_anatomy.pdf", facecolor=fig.get_facecolor()); plt.close(fig)

# ---------------------------------------------------------------- 7. gradient descent on a loss surface
w1, w2 = np.meshgrid(np.linspace(-2.5, 2.5, 200), np.linspace(-2.5, 2.5, 200))
loss = lambda a, b: 0.5 * (3 * a ** 2 + b ** 2) + 0.4 * a * b
grad = lambda a, b: np.array([3 * a + 0.4 * b, b + 0.4 * a])
fig, ax = plt.subplots(1, 2, figsize=(8, 3.0))
for a_, lr, title in [(ax[0], 0.15, "learning rate 0.15: steady"), (ax[1], 0.62, "learning rate 0.62: zig-zag")]:
    a_.contour(w1, w2, loss(w1, w2), levels=15, cmap="Blues_r", linewidths=0.8)
    p = np.array([-2.2, 2.0]); path = [p]
    for _ in range(25):
        p = p - lr * grad(*p); path.append(p)
    path = np.array(path)
    a_.plot(path[:, 0], path[:, 1], "o-", color="#B03A2E", ms=3, lw=1)
    a_.plot(0, 0, "*", color="#2F6F5E", ms=12)
    a_.set(title=title, xlabel="weight 1", ylabel="weight 2", aspect="equal")
    a_.title.set_fontsize(9)
plt.tight_layout(); fig.savefig("gradient_descent.pdf"); plt.close(fig)

# ---------------------------------------------------------------- 8. activation functions
u = np.linspace(-4, 4, 400)
fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.plot(u, np.maximum(0, u), label="ReLU  max(0,u)", color="#B03A2E", lw=2)
ax.plot(u, 1 / (1 + np.exp(-u)), label="sigmoid  1/(1+e$^{-u}$)", color="#306998", lw=2)
ax.plot(u, np.tanh(u), label="tanh(u)", color="#2F6F5E", lw=2)
ax.plot(u, u / (1 + np.exp(-1.702 * u)), label="GELU (transformers)", color="#E08214", lw=1.5, ls="--")
ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
ax.set_ylim(-1.3, 3); ax.legend(fontsize=7, frameon=False); ax.set_xlabel("u")
plt.tight_layout(); fig.savefig("activations.pdf"); plt.close(fig)

print("figures written")
