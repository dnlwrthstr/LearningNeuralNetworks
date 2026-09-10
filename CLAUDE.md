# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A personal learning project on the mathematics of neural networks — the fourth in a series of repositories alongside `../LearningLinearAlgebra`, `../LearningCalculus`, and `../LearningProbability`. The deliverables are educational Jupyter notebooks. There is no application code, build system, or test suite.

## Structure

- `prerequisites/` — the "Deep Learning Prerequisites" series, ten numbered notebooks from dot products to attention, numpy only. See the table in `README.md` for the curriculum.
- `pytorch/` — the same material rebuilt in PyTorch, one notebook per project, each tied back to the prerequisites notebook it mirrors. PyTorch is allowed (and required) here; the Anaconda authoring environment has it, the PyCharm venv may need `pip install torch`.
- `mlx/` — the same three projects in Apple's MLX, mirroring the `pytorch/` notebooks section by section; the theory sections are translation guides (lazy evaluation, functional gradients, parameter trees, channels-last convolutions). MLX 0.31+ is in Anaconda and in the PyCharm venv (`.idea/VirtualEnvironment`). Note that the folder name equals the package name: harmless when MLX is installed (namespace packages merge), but a missing install shows up as "No module named 'mlx.core'".
- `GUIDELINES.md` — the authoritative spec for how every notebook must be written. Read it before creating or editing a notebook.

## Creating and filling in notebooks

Follow GUIDELINES.md. The essentials:

- Standard section order: Introduction → Theory (markdown + LaTeX) → Worked Examples → Python Examples → Visualizations → Exercises (basic/intermediate/advanced) → Solutions → Conclusion.
- Explain each topic in layers: intuition first, then formal definition, worked examples, visuals, code, exercises.
- Default libraries: numpy, matplotlib; pandas and sympy when useful. In `prerequisites/` no deep-learning frameworks — the point is to build everything from numpy so nothing is hidden. In `pytorch/` use torch, but map every framework call to the prerequisites notebook that built it by hand, and cross-check against numpy where a gradient is involved. In `mlx/` likewise with MLX, and cross-check against both numpy and the PyTorch notebook's results; remember MLX parameters are values in a tree (assigning one array to two attributes does not tie them).
- Code cells should run independently where practical; readable variable names, no dense one-liners.
- Plots use matplotlib with figsize, title, axis labels, grid, and legends.
- Before finishing: verify the notebook JSON is valid, all cells render, and code runs.

Series conventions:

- Prerequisites title cells end with "This is notebook N of 10 in the **Deep Learning Prerequisites** series."; pytorch title cells end with "It is the PyTorch companion of prerequisites notebook NN and the Mth notebook of the **pytorch** series." mlx title cells end with "It is the MLX companion of prerequisites notebook NN (and of PyTorch notebook M) and the Mth notebook of the **mlx** series."
- The Introduction has a **Prerequisites** list linking to the specific notebooks in the sibling repositories (relative links like `../../LearningCalculus/coursera/03_gradient_descent/`).
- The Conclusion ends with a **Next** paragraph hinting at the following notebook's topic.
- The ten prerequisites notebooks are complete (no outline markers remain). New notebooks in future directories (`cnn/`, `transformer/`) should follow the same conventions and build on the prerequisites by explicit reference ("notebook 08's training loop", etc.).
- Notebooks are generated from Python builder scripts that emit the JSON (kept outside the repo); when editing, either edit the `.ipynb` directly or regenerate — do not leave the two out of sync.
- Currency dollar signs: never write a literal `$` in prose (PyCharm pairs it with the next math `$`); write amounts as code spans.

## Environment

Python 3 with Jupyter. Run notebooks with `jupyter notebook`.

Two Python environments touch the notebooks: Anaconda (numpy 1.x, `/opt/anaconda3/bin/python`) executes them during authoring, and the user's PyCharm virtualenv (numpy 2.x) runs them interactively. Write numpy code that works in both — keep the `np.trapezoid` shim (`if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz`) in the imports cell, and avoid APIs removed in numpy 2.0 (`np.trapz`, `np.in1d`, `np.row_stack`).

Verify a notebook by executing it in place:

```bash
/opt/anaconda3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 <directory>/<notebook>.ipynb
```

## Git

Notebook outputs are stripped on commit via an nbstripout git filter (`.gitattributes` + local git config). In a fresh clone the filter must be re-registered once with `nbstripout --install --attributes .gitattributes`. Never commit notebooks with outputs; local working copies may keep them.
