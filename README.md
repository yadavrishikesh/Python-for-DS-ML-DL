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

## Hands-on notebooks (1 hour)

**One notebook for the whole session (recommended for teaching):**
[`Python_Course_All_Labs.ipynb`](notebooks/Python_Course_All_Labs.ipynb) contains all four labs in order, each
introduced by a large coloured "Part k of 4" banner and closed by an "End of Part" line. Use Colab's table of
contents (☰ on the left) to jump between parts.
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/Python-for-DS-ML-DL/blob/main/notebooks/Python_Course_All_Labs.ipynb)

The same four labs are also available as separate notebooks:

| # | Notebook | What you do | Time | Open |
|---|---|---|---|---|
| 1 | [`01_Python_Basics.ipynb`](notebooks/01_Python_Basics.ipynb) | variables, lists, dictionaries, loops, functions; 3 exercises | 15 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/Python-for-DS-ML-DL/blob/main/notebooks/01_Python_Basics.ipynb) |
| 2 | [`02_NumPy_Pandas_Visualisation.ipynb`](notebooks/02_NumPy_Pandas_Visualisation.ipynb) | arrays, broadcasting; Palmer penguins: clean, group, plot; Simpson's paradox | 20 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/Python-for-DS-ML-DL/blob/main/notebooks/02_NumPy_Pandas_Visualisation.ipynb) |
| 3 | [`03_ML_Workflow_ScikitLearn.ipynb`](notebooks/03_ML_Workflow_ScikitLearn.ipynb) | split, pipeline, cross-validation, tuning, test; data leakage on pure noise; over-fitting | 15 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/Python-for-DS-ML-DL/blob/main/notebooks/03_ML_Workflow_ScikitLearn.ipynb) |
| 4 | [`04_Deep_Learning_Teaser.ipynb`](notebooks/04_Deep_Learning_Teaser.ipynb) | autograd, the training loop, the same network in PyTorch and Keras, TFP distributions | 10 min | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yadavrishikesh/Python-for-DS-ML-DL/blob/main/notebooks/04_Deep_Learning_Teaser.ipynb) |

Exercises are marked ✍️; solutions hide under *Show solution*. Every notebook runs top to bottom as it is
(run times on a laptop CPU: 5 s, 10 s, 10 s, 30 s; Colab is similar).

Notebook 04 uses PyTorch, TensorFlow and TensorFlow Probability, which Colab normally ships; if one is missing,
the first code cell installs it.

## Running locally instead of Colab

```bash
conda env create -f environment.yml
conda activate pyds-course
jupyter lab
```

## Repository layout

```
slides/        the lecture slides (PDF)
notebooks/     the Colab notebooks (.ipynb)
notebooks/src  the same notebooks as plain Python scripts (percent format) + build_notebooks.py
data/          penguins.csv (Palmer penguins)
```

To rebuild the notebooks: `python notebooks/src/build_notebooks.py` (scripts → notebooks).

## Data and credits

* Palmer penguins: Gorman, Williams & Fraser (2014), *PLoS ONE* 9(3): e90081; data from Palmer Station Antarctica LTER,
  released under CC0. Copy taken from the [seaborn-data](https://github.com/mwaskom/seaborn-data) repository.
* Anscombe's quartet: Anscombe (1973), *The American Statistician* 27(1): 17–21.
