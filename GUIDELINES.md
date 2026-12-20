# GUIDELINES.md

The specification every notebook in this repository follows. Read it before creating or editing a notebook.

The repository teaches the mathematics of neural networks in five numbered folders, in reading order:

- `00_prerequisites/` — ten notebooks, from dot products to attention, built entirely in numpy.
- `01_gpt/` — six notebooks from one neuron to a GPT, each step fixing the one before, in numpy.
- `02_pytorch/` — four projects (a dense network, a CNN on digits, a small GPT, an ensemble of GPTs) rebuilt in PyTorch.
- `03_mlx/` — the same four projects in Apple's MLX, mirroring the PyTorch notebooks section by section.
- `04_dynamics/` — training and generation as differential equations (gradient flow, momentum, neural ODEs, diffusion), in numpy.

It is the fourth repository of a series and builds on the other three: `../LearningLinearAlgebra`, `../LearningCalculus` and `../LearningProbability`; `04_dynamics/` also builds on `../LearningDifferentialEquations`.

---

## Golden Rule

Every notebook should help the learner **understand**, **see** and **apply** the concept — and nothing in it should be hidden. In `00_prerequisites/` every operation is built by hand in numpy; in `02_pytorch/` and `03_mlx/` every framework call is tied back to the notebook that built it by hand.

---

## Teaching Style

### Tone

- Clear, structured, precise.
- Beginner-friendly but not simplistic.
- Practical: every idea is computed, plotted or checked, not only stated.

### Explain concepts in layers

For each topic:

1. Intuition
2. Formal definition
3. Worked examples, by hand
4. Python implementation
5. Visual explanation
6. Exercises with solutions
7. Summary

### Build on what came before

Refer to earlier material explicitly and specifically: "notebook 08's training loop", "the shift invariance of notebook 07, section 2.4", "PyTorch notebook 03, Solution 2". A reader should always be able to follow a reference to the exact place.

---

## Notebook Structure

Every notebook has these sections, in this order, with these numbered headings.

### Title cell

`# Title`, a paragraph describing what the notebook builds and why, and a closing sentence that places it in its series:

- `00_prerequisites/`: "This is notebook N of 10 in the **Deep Learning Prerequisites** series."
- `02_pytorch/`: "It is the PyTorch companion of prerequisites notebook NN and the Mth notebook of the **pytorch** series."
- `03_mlx/`: "It is the MLX companion of prerequisites notebook NN (and of PyTorch notebook NN) and the Mth notebook of the **mlx** series."
- `01_gpt/`: "It is notebook N of 6 in the **gpt** series, which builds a GPT from a single neuron in six steps, each fixing the one before."
- `04_dynamics/`: "It applies differential equations notebook NN to prerequisites notebook NN and is the Mth notebook of the **dynamics** series."

### 1. Introduction

- **Why this matters** — why the topic matters and where it shows up in real networks.
- **What you will be able to do** — concrete skills.
- **Prerequisites** — a list of links:
  - In `00_prerequisites/`: the earlier notebooks of the series, and the specific notebooks in the sibling repositories the topic relies on, as relative links (`../../LearningCalculus/coursera/03_gradient_descent/`). Link a specific folder or notebook, never a whole course.
  - In `02_pytorch/` and `03_mlx/`: the prerequisites notebooks being mirrored (and, for MLX, the PyTorch notebook), plus a sibling-repository notebook only where one adds something.
  - In `01_gpt/`: the prerequisites notebooks it relies on and the earlier gpt notebooks. From 02 on, the Introduction opens with a **Where we left off** paragraph naming the problem the previous notebook left, and the Conclusion ends with the problem this one leaves before **Next**.
  - In `04_dynamics/`: the prerequisites notebooks it builds on and the specific notebooks of `../../LearningDifferentialEquations/notebooks/` it applies.

### 2. Theory

Markdown with LaTeX, in numbered subsections (2.1, 2.2, …). In `03_mlx/` the theory is a translation guide: it refers to the PyTorch notebook for the mathematics and covers what MLX does differently, ending with a translation table.

### 3. Worked Examples

Small numerical examples computed step by step, by hand, with every number shown. Section 4 reproduces them in code where possible.

### 4. Python Examples

Numbered subsections (4.1, 4.2, …), each a short markdown cell saying what the code does and why, followed by the code. Imports and setup come first.

### 5. Visualizations

Numbered subsections, each with a markdown cell that says what the plot shows and what to look for.

### The whole story on one page

A cell before the exercises that embeds the notebook's concept sheet, `<folder>/img/NN_*.png` (see *Concept sheets* below):

```markdown
### The whole story on one page

Everything above in a single sheet: …

<img src="img/NN_name.png" alt="Concept sheet for this notebook" width="900">
```

### 6. Exercises

Six exercises in three levels, two each:

- **Basic** — direct application.
- **Intermediate** — multi-step reasoning.
- **Advanced** — interpretation, proof, or building something new.

### 7. Solutions

A full solution for every exercise: an explanation in markdown — the reasoning and what the result shows — followed by the code that confirms it. Never a heading followed only by code.

### 8. Conclusion

- **Recap** — the key results as a short bullet list.
- **Next** — a closing paragraph hinting at the following notebook's topic. The last notebook of a series points to the next series.

---

## Libraries

```python
import numpy as np
import pandas as pd            # tables of results, when useful
import matplotlib.pyplot as plt
import sympy as sp             # symbolic derivations, when useful
```

- `00_prerequisites/`: numpy and matplotlib, with pandas and sympy when useful. **No deep-learning frameworks** — the point is to build everything so nothing is hidden.
- `02_pytorch/`: torch, mapping every framework call to the prerequisites notebook that built it by hand.
- `01_gpt/`: numpy and matplotlib, like `00_prerequisites/`: every forward and backward pass, up to a full GPT, is written by hand and checked against finite differences.
- `04_dynamics/`: numpy and matplotlib, like `00_prerequisites/`: every solver and every gradient (including the adjoint method) is written by hand.
- `03_mlx/`: MLX, likewise. Remember that MLX parameters are values in a tree: assigning one array to two attributes does not tie them.

Datasets are downloaded on first use into `data/` inside the notebook's folder and are never committed. A loader downloads into a temporary file, checks it against a fixed SHA-256, and only then moves it into place, so an interrupted download is never reused. (The MNIST loader also accepts an existing Keras cache, `~/.keras/datasets/mnist.npz`.)

---

## Checking the Mathematics

A notebook does not only state a result; it checks it.

- **Gradients**: every hand-derived gradient is compared against finite differences (central differences, relative error) or against a second implementation.
- **Frameworks**: in `02_pytorch/` every layer, loss and gradient is checked against numpy at least once (an `nn.Conv2d` against notebook 09's cross-correlation, autograd against notebook 08's `backward`). In `03_mlx/` likewise, and the results are compared with the PyTorch notebook's.
- **Worked examples**: the numbers in section 3 are reproduced by code in section 4 where possible.
- **Bounds and identities**: when the theory promises an inequality or an identity, check it numerically (at every position, if it is a per-position statement).

---

## Markdown Rules

- Use headings generously, numbered as above.
- Use bullet lists for clarity; keep paragraphs short.
- Use LaTeX for formulas: inline `$ax^2+bx+c$`, display

```markdown
$$
x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}
$$
```

- Use code spans for code, shapes and file names: `nn.Linear`, `(N, C, H, W)`, `data/`.

**Currency dollar signs**: never write a literal `$` (or `\$`, or `&#36;`) in markdown prose — PyCharm's renderer pairs it with the next math `$` and swallows the text between as LaTeX. Write amounts as code spans (`` `$1` ``, `` `$22,000` ``), and keep the `$` symbol out of LaTeX formulas entirely (write `= 5`, not `= \$5`; the surrounding prose carries the currency).

---

## Prose That Matches the Outputs

Every number and every claim in the prose must agree with what the code prints and plots. This was the most common error in the review of all eighteen notebooks.

- After changing code, re-execute and reread every sentence that describes its output.
- Write prose that stays true from run to run. Training on a GPU, library versions and machine speed all change exact numbers:
  - describe patterns and use ranges ("about 99%", "roughly 75–90%");
  - avoid one run's specifics (which attention head does what, which digit pair is confused most);
  - time code after a warm-up and over several repeats, and describe the trend rather than the milliseconds;
  - quote exact numbers only where the notebook prints them deterministically (CPU runs, fixed seeds, closed-form checks).
- Check the direction of every comparison against the plot ("the CNN's validation loss levels off", not the dense network's).
- When a solution claims to confirm something, make sure the code actually exercises it (a gradient-descent check that starts at the optimum confirms nothing).

---

## Code Rules

- Every code cell should run independently where practical, given the imports cell and the data cell.
- Prefer readable variable names; use comments sparingly but clearly.
- Avoid unnecessary abstraction and dense one-liners.
- Seed every random generator (`np.random.default_rng(42)`, `torch.manual_seed`, `mx.random.seed`) so results are reproducible.

Good:

```python
x = np.linspace(-5, 5, 400)
y = x**2
```

Avoid:

```python
a=np.linspace(-5,5,400);b=a**2
```

### numpy 1.x and 2.x

The notebooks are executed under numpy 1.x (Anaconda) and run interactively under numpy 2.x (the PyCharm virtualenv). Write code that works in both:

- keep the shim in the imports cell:

  ```python
  # numpy < 2 fallback: np.trapezoid was called np.trapz
  if not hasattr(np, "trapezoid"):
      np.trapezoid = np.trapz
  ```

- avoid APIs removed in numpy 2.0: `np.trapz`, `np.in1d`, `np.row_stack`.

---

## Visualization Rules

Use matplotlib.

- A readable figure size
- A title and axis labels
- A grid where it helps reading values
- A legend whenever there is more than one series
- If an axis does not start at zero, say so in the title or the text, and make sure every bar is still visible

Template:

```python
plt.figure(figsize=(8, 5))
plt.plot(x, y, label="f(x)")
plt.title("Function Plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
```

---

## Concept Sheets

Every notebook embeds a one-page concept sheet, `<folder>/img/NN_*.png`. The sheets are generated by `scripts/make_*_concept_images.py`, with a shared style in `scripts/viz_style.py`. Each script recomputes every number on its sheets from the notebook's data and seeds and checks them against the values the notebook prints. Committed notebooks carry no outputs, so those values are copied into the script as constants and asserts.

After changing a number or a phrase that a sheet shows, update those values in the script and rerun it. Redraw only the sheets that changed: `make_pytorch_mlx_concept_images.py` takes sheet names (`pytorch_03`, `mlx_01`, …), because GPU-trained sheets come out slightly different on every run.

---

## Quality Checklist

Before finishing:

- The notebook JSON is valid (`nbformat.validate`).
- The notebook executes end to end without errors.
- All cells render; math formatting is correct; there are no literal `$` amounts in prose.
- Every number and claim in the prose matches the outputs (see *Prose That Matches the Outputs*).
- Every gradient and framework call is checked as described in *Checking the Mathematics*.
- Every internal reference ("section 4.3", "Exercise 5", "notebook 07, section 2.4") points to the right place.
- Every link resolves.
- The title sentence, the Prerequisites list and the Next paragraph follow the conventions above.
- Every solution has explanatory prose.
- The concept sheet is up to date.
- Outputs are not committed (an nbstripout filter strips them; see `README.md`).
