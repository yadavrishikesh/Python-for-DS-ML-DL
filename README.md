# Introduction to Python for Data Science, Machine & Deep Learning

A short course (about 2 hours of lecture + 1 hour of hands-on) by **Rishikesh Yadav**
(School of Mathematical and Statistical Sciences, IIT Mandi). Teaching assistant: **Vedant Vibhor**.

Everything runs in the browser in **Google Colab**: click a badge below, then *Runtime → Run all*. Nothing to install.

**Follow-up course:** [Bayesian Neural Networks and Probabilistic Deep Learning](https://github.com/yadavrishikesh/BNN-for-Probabilistic-DL).
This course is its prerequisite.

## Slides

[**Slides (PDF)**](slides/Python-for-DS-ML-DL.pdf)

| min | Part |
|---|---|
| 0–10 | 1. Why Python? The ecosystem in one picture |
| 10–25 | 2. Where Python runs: Jupyter, Google Colab, Miniconda and package management |
| 25–50 | 3. Python fundamentals: variables, types, lists, dictionaries, loops, functions |
| 50–75 | 4. NumPy and pandas |
| 75–85 | 5. Visualisation: Matplotlib and seaborn |
| 85–105 | 6. Machine-learning workflows: preprocessing, train/test, cross-validation, scikit-learn |
| 105–120 | 7. Deep-learning ecosystems: PyTorch, TensorFlow/Keras, TensorFlow Probability |

## Hands-on notebook (1 hour)

Everything is in **one notebook**, [`Python_Course_All_Labs.ipynb`](notebooks/Python_Course_All_Labs.ipynb):
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/Python-for-DS-ML-DL/blob/main/notebooks/Python_Course_All_Labs.ipynb)

Each part starts with a large coloured "Part k of 4" banner and ends with an "End of Part" line; use Colab's
table of contents (☰ on the left) to jump between parts.

| Part | What you do | Time |
|---|---|---|
| 1 · Python basics | variables, lists, dictionaries, loops, functions; 3 exercises | 15 min |
| 2 · NumPy, pandas and plots | arrays, broadcasting; Palmer penguins: clean, group, plot; Simpson's paradox | 20 min |
| 3 · Machine learning with scikit-learn | split, pipeline, cross-validation, tuning, test; data leakage on pure noise; over-fitting | 15 min |
| 4 · Deep learning teaser | autograd, the training loop, the same network in PyTorch and Keras, TFP distributions | 10 min |

Exercises are marked ✍️; solutions hide under *Show solution*. The notebook runs top to bottom as it is
(about a minute on a laptop CPU; Colab is similar).

Part 4 uses PyTorch, TensorFlow and TensorFlow Probability, which Colab normally ships; if one is missing,
its first code cell installs it.

## Running locally instead of Colab

```bash
conda env create -f environment.yml
conda activate pyds-course
jupyter lab
```

## Repository layout

```
slides/        the lecture slides (PDF)
notebooks/     the Colab notebook (.ipynb)
notebooks/src  the four parts as plain Python scripts (percent format) + build_notebooks.py
data/          penguins.csv (Palmer penguins)
```

To rebuild the notebook: `python notebooks/src/build_notebooks.py` (scripts → notebook).

## Data and credits

* Palmer penguins: Gorman, Williams & Fraser (2014), *PLoS ONE* 9(3): e90081; data from Palmer Station Antarctica LTER,
  released under CC0. Copy taken from the [seaborn-data](https://github.com/mwaskom/seaborn-data) repository.
* Anscombe's quartet: Anscombe (1973), *The American Statistician* 27(1): 17–21.
