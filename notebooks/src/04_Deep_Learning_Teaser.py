# %% [markdown]
# # Lab 4 · A first look at deep learning: PyTorch, Keras and TensorFlow Probability
# **Short course: Introduction to Python for Data Science, Machine & Deep Learning** — Rishikesh Yadav (IIT Mandi)
#
# ≈ 10 minutes. Not a deep-learning course (that is the follow-up course on *Bayesian neural networks*), but enough
# to recognise the moving parts:
#
# 1. **tensors** (NumPy arrays that can live on a GPU) and **automatic differentiation**;
# 2. the **training loop**: forward pass → loss → gradients → update;
# 3. the **same small network** in PyTorch and in Keras;
# 4. **TensorFlow Probability**: distributions as Python objects, and a network that predicts a *distribution*.
#
# *Tip:* *Runtime → Change runtime type → T4 GPU* gives you a free GPU in Colab. This notebook is small enough for a CPU.

# %%
import subprocess, sys, importlib.util

def ensure(pkg, pip_name=None):
    """Install a package only if it is missing (Colab ships most of them)."""
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or pkg])

ensure("torch")
ensure("tensorflow")
ensure("tensorflow_probability", "tensorflow-probability[tf]")

# %%
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")        # quieter TensorFlow start-up
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import tensorflow as tf
import keras
import tensorflow_probability as tfp
tfd = tfp.distributions

torch.manual_seed(2026); tf.random.set_seed(2026); rng = np.random.default_rng(2026)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} | tensorflow {tf.__version__} | keras {keras.__version__} | tfp {tfp.__version__} | device: {device}")

# %% [markdown]
# ## 1. Tensors and automatic differentiation
# A tensor looks like a NumPy array. Ask for `requires_grad=True` and PyTorch records every operation, so
# `.backward()` can compute derivatives by the chain rule (**backpropagation**). Check: for $y = x^3 + 2x$,
# $dy/dx = 3x^2 + 2 = 14$ at $x=2$.

# %%
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 2 * x
y.backward()
print("y =", y.item(), "| dy/dx =", x.grad.item())

t = torch.arange(6.0).reshape(2, 3)
print(t, t.shape, "| as NumPy:", t.numpy().sum())

# %% [markdown]
# ## 2. The training loop, by hand
# Fit $y = w x + b$ by gradient descent: $\;(w, b) \leftarrow (w, b) - \eta\,\nabla \text{loss}$. Every deep-learning
# library automates exactly these four lines.

# %%
xs = torch.linspace(0, 1, 100)
ys = 2 + 3 * xs + 0.2 * torch.randn(100)
w = torch.zeros(1, requires_grad=True); b = torch.zeros(1, requires_grad=True)
lr, history = 0.5, []
for step in range(200):
    loss = ((w * xs + b - ys) ** 2).mean()   # 1. forward pass + loss
    loss.backward()                          # 2. gradients
    with torch.no_grad():                    # 3. update (no gradient tracking here)
        w -= lr * w.grad; b -= lr * b.grad
        w.grad.zero_(); b.grad.zero_()       # 4. reset gradients for the next step
    history.append(loss.item())
print(f"w = {w.item():.3f}, b = {b.item():.3f}  (truth 3, 2)")
plt.figure(figsize=(5, 3)); plt.plot(history); plt.yscale("log"); plt.xlabel("step"); plt.ylabel("MSE"); plt.title("Gradient descent"); plt.show()

# %% [markdown]
# ## 3. A small neural network, two ways
# Data: a wiggly curve with noise. A straight line cannot fit it; a **multilayer perceptron** (MLP) with two hidden
# layers of 32 ReLU units can.

# %%
x_np = np.sort(rng.uniform(-3, 3, 400)).astype("float32")[:, None]
y_np = (np.sin(2 * x_np) + 0.3 * x_np + rng.normal(0, 0.15, x_np.shape)).astype("float32")
x_grid = np.linspace(-3, 3, 300, dtype="float32")[:, None]

# %% [markdown]
# **PyTorch**: you write the loop (full control, popular in research).

# %%
net = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
opt = torch.optim.Adam(net.parameters(), lr=0.01)
X_t, Y_t = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)
for epoch in range(1500):
    opt.zero_grad()
    loss = nn.functional.mse_loss(net(X_t), Y_t)
    loss.backward(); opt.step()
print("PyTorch final MSE:", round(loss.item(), 4), "| parameters:", sum(p.numel() for p in net.parameters()))
with torch.no_grad():
    pred_torch = net(torch.from_numpy(x_grid).to(device)).cpu().numpy()

# %% [markdown]
# **Keras**: you describe the model, then `compile` and `fit` (less code, popular in production and teaching).

# %%
model = keras.Sequential([keras.Input(shape=(1,)),
                          keras.layers.Dense(32, activation="relu"),
                          keras.layers.Dense(32, activation="relu"),
                          keras.layers.Dense(1)])
model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
hist = model.fit(x_np, y_np, epochs=300, batch_size=64, verbose=0)
print("Keras final MSE:", round(hist.history["loss"][-1], 4))
pred_keras = model.predict(x_grid, verbose=0)

# %%
plt.figure(figsize=(7, 3.6))
plt.scatter(x_np, y_np, s=6, color="grey", alpha=0.6, label="data")
plt.plot(x_grid, pred_torch, lw=2, label="PyTorch MLP")
plt.plot(x_grid, pred_keras, lw=2, ls="--", label="Keras MLP")
plt.legend(); plt.title("Same architecture, two libraries"); plt.show()

# %% [markdown]
# ## 4. TensorFlow Probability: distributions are objects
# A distribution can be **sampled**, can evaluate a **log-density**, and has a mean and a standard deviation.
# Its parameters can be tensors, so gradients flow through them.

# %%
d = tfd.Normal(loc=70.0, scale=10.0)           # e.g. exam scores
print("samples:", d.sample(5, seed=1).numpy().round(1))
print("log p(85) =", round(float(d.log_prob(85.0)), 3), "| P(score < 50) =", round(float(d.cdf(50.0)), 4))

coin = tfd.Beta(8.0, 4.0)                      # belief about a coin after 7 heads, 3 tails, Beta(1,1) prior
print("posterior mean of P(heads):", round(float(coin.mean()), 3), "| 90% interval:",
      np.round(coin.quantile([0.05, 0.95]).numpy(), 3))

# %% [markdown]
# ### A network that predicts a distribution
# Instead of one number, let the network output a **mean and a standard deviation**, and train it by maximising the
# Gaussian log-likelihood (equivalently, minimising the negative log-likelihood, NLL). Now it can say "*here the data are
# noisier*". The data below have noise that grows with $x$.

# %%
x_h = rng.uniform(0, 10, 600).astype("float32")[:, None]
y_h = (np.sin(x_h) + rng.normal(0, 0.05 + 0.08 * x_h)).astype("float32")

inputs = keras.Input(shape=(1,))
h = keras.layers.Dense(32, activation="relu")(inputs)
h = keras.layers.Dense(32, activation="relu")(h)
out = keras.layers.Dense(2)(h)                  # column 0: mean, column 1: raw scale
dist_net = keras.Model(inputs, out)

def gaussian_nll(y_true, out):
    dist = tfd.Normal(loc=out[:, :1], scale=1e-3 + tf.nn.softplus(out[:, 1:]))
    return -tf.reduce_mean(dist.log_prob(y_true))

dist_net.compile(optimizer=keras.optimizers.Adam(0.01), loss=gaussian_nll)
dist_net.fit(x_h, y_h, epochs=400, batch_size=128, verbose=0)

xg = np.linspace(0, 10, 300, dtype="float32")[:, None]
o = dist_net.predict(xg, verbose=0)
mu, sd = o[:, 0], 1e-3 + np.log1p(np.exp(o[:, 1]))
plt.figure(figsize=(7, 3.6))
plt.scatter(x_h, y_h, s=5, color="grey", alpha=0.5)
plt.plot(xg, mu, color="tab:blue", label="predicted mean")
plt.fill_between(xg[:, 0], mu - 1.96 * sd, mu + 1.96 * sd, color="tab:blue", alpha=0.25, label="95% band")
plt.plot(xg, np.sin(xg), "k--", lw=1, label="truth"); plt.legend(); plt.title("A network that knows the data get noisier"); plt.show()
inside = np.mean(np.abs(y_h[:, 0] - np.interp(x_h[:, 0], xg[:, 0], mu)) < 1.96 * np.interp(x_h[:, 0], xg[:, 0], sd))
print(f"share of training points inside the 95% band: {inside:.2f}")

# %% [markdown]
# This band describes noise in the **data** (*aleatoric* uncertainty). It says nothing about how unsure the network is
# about its own **weights** (*epistemic* uncertainty), which matters most far from the data. Try it: predict at
# $x = 15$, where there are no data. You still get a mean and an sd, but the sd is just the noise *trend* carried on
# past the data, not an admission of "I have never seen $x=15$"; re-run training with another seed and the answer
# there can change a lot. Making the weights themselves random is what **Bayesian neural networks** do:
# that is the next course, *Bayesian Neural Networks and Probabilistic Deep Learning*.

# %%
o15 = dist_net.predict(np.array([[15.0]], dtype="float32"), verbose=0)
print(f"prediction at x = 15 (no data beyond 10!): mean {o15[0,0]:.2f}, sd {1e-3 + np.log1p(np.exp(o15[0,1])):.2f}")

# %% [markdown]
# ## ✍️ Exercise (if time allows)
# Change the PyTorch network to a single hidden layer with **4** units and refit. What happens to the fit? And with
# 256 units and 5,000 epochs? Relate what you see to the polynomial picture in notebook 03.
#
# ### Where next
# * PyTorch tutorials: <https://pytorch.org/tutorials/beginner/basics/intro.html>
# * Keras getting-started guides: <https://keras.io/getting_started/>
# * TensorFlow Probability: <https://www.tensorflow.org/probability>
# * The follow-up course: <https://github.com/yadavrishikesh/BNN-for-Probabilistic-DL>
