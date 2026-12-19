# %% [markdown]
# # Lab 1 · Python basics in 15 minutes
# **Short course: Introduction to Python for Data Science, Machine & Deep Learning** — Rishikesh Yadav (IIT Mandi), TA: Vedant Vibhor
#
# This is the first of four hands-on notebooks (≈ 1 hour in total):
#
# | Notebook | Topic | Time |
# |---|---|---|
# | **01 (this one)** | variables, types, lists, dictionaries, loops, functions | 15 min |
# | 02 | NumPy, pandas and plots on a real data set (Palmer penguins) | 20 min |
# | 03 | a machine-learning workflow with scikit-learn | 15 min |
# | 04 | a first look at deep learning: PyTorch, Keras, TensorFlow Probability | 10 min |
#
# **How to use a notebook.** A notebook is a list of *cells*. Text cells (like this one) explain; code cells run Python.
# Click a code cell and press **Shift + Enter** to run it and move to the next one. Run the cells *in order*:
# a cell can use anything that an earlier cell created.
#
# **Exercises** are marked ✍️. Type your answer in the empty cell under each one; a worked solution hides under
# *"Show solution"*. Everything else runs as it is, so *Runtime → Run all* works from top to bottom.

# %% [markdown]
# ## 0. Is this thing on?
# The traditional first program. Then ask Python which version we are running: Colab updates it now and then.

# %%
print("Hello, IIT Mandi!")

import sys, platform
print("Python", sys.version.split()[0], "on", platform.system())

# %% [markdown]
# ## 1. Variables and types
# A variable is a **name** attached to a value. You do not declare a type: Python works it out from the value
# (*dynamic typing*). `type()` tells you what you have.

# %%
n_students = 42                  # int
mean_score = 71.5                # float
course     = "Python for DS"     # str (text), single or double quotes
is_online  = False               # bool: True / False
ta         = None                # "nothing here yet"

for value in [n_students, mean_score, course, is_online, ta]:
    print(repr(value), "->", type(value).__name__)

# %% [markdown]
# **f-strings** put values inside text; `:.2f` means "2 decimals". Arithmetic is as you would expect, with three
# operators worth remembering: `/` always gives a float, `//` is integer division, `**` is a power (not `^`!).

# %%
print(f"{n_students} students, mean score {mean_score:.2f}")
print(7 / 2, 7 // 2, 7 % 2, 2 ** 10)
print("2 ^ 10 =", 2 ^ 10, " <- this is bitwise XOR, not a power. A classic trap.")
print(0.1 + 0.2 == 0.3, "| floats are binary approximations:", 0.1 + 0.2)

# %% [markdown]
# ## 2. Lists: ordered, changeable collections
# Indexing starts at **0**. Negative indices count from the end. A *slice* `a[start:stop]` includes `start` and
# **excludes** `stop`, so `a[0:3]` has exactly 3 elements.
#
# ```
#  index:     0      1       2        3        4
# rivers = ["Beas", "Ganga", "Yamuna", "Sutlej", "Ravi"]
#  from end: -5     -4      -3       -2       -1
# ```

# %%
rivers = ["Beas", "Ganga", "Yamuna", "Sutlej", "Ravi"]
print(rivers[0], rivers[-1], rivers[1:3], len(rivers))

rivers.append("Chenab")          # add at the end
rivers.sort()                    # sort in place
print(rivers)
print("Beas" in rivers)          # membership test

# %% [markdown]
# **Gotcha: `=` does not copy a list.** Both names then point at the *same* list. Use `.copy()` when you want a copy.

# %%
a = [1, 2, 3]
b = a            # same list, two names
c = a.copy()     # a new list
b.append(99)
print("a =", a, "| c =", c)

# %% [markdown]
# Tuples `(…)` are like lists but cannot be changed; sets `{…}` keep unique values only.

# %%
point = (31.7, 76.9)             # (lat, lon) of Mandi, roughly
lat, lon = point                 # "unpacking"
print(lat, lon)
print(set(["chai", "coffee", "chai", "chai"]))

# %% [markdown]
# ## 3. Dictionaries: look things up by key
# A dictionary maps **keys** to **values**: think of a JSON record or one row of a table.

# %%
student = {"name": "Asha", "roll": "B23045", "scores": [78, 85, 91]}
print(student["name"], student["scores"][-1])

student["branch"] = "Data Science"          # add a key
for key, value in student.items():
    print(f"{key:>7}: {value}")

print(student.get("hostel", "not given"))   # .get avoids a KeyError for missing keys

# %% [markdown]
# ## 4. Loops and conditions
# Python uses **indentation** (4 spaces) instead of `{ }` to mark blocks. The colon `:` opens a block.

# %%
scores = [45, 78, 91, 62, 38, 88]
for s in scores:
    if s >= 85:
        grade = "A"
    elif s >= 60:
        grade = "B"
    else:
        grade = "C"
    print(s, grade)

# %% [markdown]
# `range`, `enumerate` and `zip` cover most loops you will write:

# %%
for i in range(3):                                   # 0, 1, 2
    print("round", i)

for i, r in enumerate(["Beas", "Ravi"]):             # index and value together
    print(i, r)

for name, s in zip(["Asha", "Ravi", "Meera"], [78, 64, 92]):   # walk two lists in step
    print(f"{name} scored {s}")

# %% [markdown]
# **List comprehensions**: a one-line loop that builds a list. Read it as "*square of x, for x in …, if …*".

# %%
squares      = [x ** 2 for x in range(10)]
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]
print(squares)
print(even_squares)
print({r: len(r) for r in ["Beas", "Ganga", "Yamuna"]})   # a dictionary comprehension

# %% [markdown]
# ## 5. Functions
# `def` defines a function. Arguments can have **default values** and can be passed **by name**.
# The triple-quoted string under `def` is the *docstring*: `help(bmi)` will print it.

# %%
def bmi(weight_kg, height_m, digits=1):
    """Body-mass index = weight / height^2, rounded to `digits` decimals."""
    return round(weight_kg / height_m ** 2, digits)

print(bmi(70, 1.75))
print(bmi(height_m=1.62, weight_kg=55, digits=2))   # keyword arguments: any order
help(bmi)

# %% [markdown]
# Functions are values too: you can pass them to other functions. `lambda` writes a tiny unnamed function.

# %%
people = [("Asha", 1.62), ("Ravi", 1.80), ("Meera", 1.55)]
print(sorted(people, key=lambda p: p[1]))       # sort by height

# %% [markdown]
# **Errors are friends.** Python tells you *what* went wrong and *where*. Read the last line first.
# `try/except` lets a program handle an error instead of stopping.

# %%
try:
    bmi(70, 0)
except ZeroDivisionError as err:
    print("Caught it:", err)

# %% [markdown]
# ## ✍️ Exercises (about 5 minutes)
#
# **E1.** Make a list `temps_c = [12.5, 18.0, 25.3, 31.8, 7.2]` (Mandi temperatures, °C) and build a list `temps_f`
# with the values in Fahrenheit, $F = 9C/5 + 32$, using a list comprehension.
#
# **E2.** Write a function `describe(x)` that takes a list of numbers and returns a dictionary with keys
# `"n"`, `"mean"`, `"min"`, `"max"`. Test it on `temps_c`.
#
# **E3.** Count how many times each word appears in
# `"the chai is hot the samosa is hot the exam is not"` and store the counts in a dictionary.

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
# temps_c = [12.5, 18.0, 25.3, 31.8, 7.2]
# temps_f = [9 * c / 5 + 32 for c in temps_c]
#
# # E2
# def describe(x):
#     return {"n": len(x), "mean": sum(x) / len(x), "min": min(x), "max": max(x)}
# describe(temps_c)
#
# # E3
# counts = {}
# for w in "the chai is hot the samosa is hot the exam is not".split():
#     counts[w] = counts.get(w, 0) + 1
# counts
# # (or: from collections import Counter; Counter(text.split()))
# ```
# </details>

# %% [markdown]
# The next cell runs the solutions so the notebook works top to bottom (and checks them with `assert`).

# %%
temps_c = [12.5, 18.0, 25.3, 31.8, 7.2]
temps_f = [9 * c / 5 + 32 for c in temps_c]

def describe(x):
    return {"n": len(x), "mean": sum(x) / len(x), "min": min(x), "max": max(x)}

counts = {}
for w in "the chai is hot the samosa is hot the exam is not".split():
    counts[w] = counts.get(w, 0) + 1

assert abs(temps_f[0] - 54.5) < 1e-9
assert describe(temps_c)["max"] == 31.8
assert counts["the"] == 3 and counts["is"] == 3
print(temps_f, describe(temps_c), counts, sep="\n")

# %% [markdown]
# ### What you met
# `int float str bool None` · lists and slicing · `dict` · `for / if / elif / else` · comprehensions · `def` with defaults
# · `try/except`. That is enough Python to read most data-science code. **Next: notebook 02 (NumPy, pandas, plots).**
