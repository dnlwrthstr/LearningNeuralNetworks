# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A personal learning project on the mathematics of neural networks — the fourth in a series of repositories alongside `../LearningLinearAlgebra`, `../LearningCalculus`, and `../LearningProbability`. The deliverables are educational Jupyter notebooks. There is no application code, build system, or test suite.

## Structure

- `00_prerequisites/` — the "Deep Learning Prerequisites" series, ten numbered notebooks from dot products to attention, numpy only. See the table in `README.md` for the curriculum.
- `02_pytorch/` — the same material rebuilt in PyTorch, one notebook per project, each tied back to the prerequisites notebook it mirrors. PyTorch is allowed (and required) here; both the Anaconda authoring environment and the PyCharm venv have it.
- `03_mlx/` — the same four projects in Apple's MLX, mirroring the `02_pytorch/` notebooks section by section; the theory sections are translation guides (lazy evaluation, functional gradients, parameter trees, channels-last convolutions). MLX 0.31+ is in Anaconda and in the PyCharm venv (`.idea/VirtualEnvironment`).
- `01_gpt/` — six notebooks from one neuron to a GPT (one neuron; teach it to learn; make it deep; words into numbers; words look at each other; the whole machine), each fixing the problem the one before leaves, numpy only, following the outline of a Latent Theory video. They retell the prerequisites at a quicker pace and refer to them for the maths; 04–06 train character-level models on Tiny Shakespeare (`01_gpt/data/`) and score them with 20 batches of 64 validation windows drawn with `np.random.default_rng(1234)`: 05 and 06 use identical windows of 32 and score every position (plus positions 7–31 for comparisons at a context of 8), while 04 draws windows of 8 + 1 with one prediction each, so its losses compare with theirs only roughly. The concept-sheet scripts are `scripts/make_gpt_NN_concept_images.py`, one per notebook.
- `04_dynamics/` — training and generation as differential equations (gradient flow, momentum as a heavy ball, ResNets and neural ODEs, diffusion models), numpy only, applying the notebooks of the sibling repo `../LearningDifferentialEquations` to the prerequisites. 01 (gradient flow), 02 (momentum) and 03 (ResNets and neural ODEs) are complete; 04 (diffusion models) is planned (the table in `README.md` is the plan). Concept-sheet scripts are `scripts/make_dynamics_NN_concept_images.py`. Prerequisites links into the sibling repo look like `../../LearningDifferentialEquations/notebooks/03_numerical_methods.ipynb`.
- `GUIDELINES.md` — the authoritative spec for how every notebook must be written. Read it before creating or editing a notebook.

## Creating and filling in notebooks

Follow GUIDELINES.md. The essentials:

- Standard section order: Introduction → Theory (markdown + LaTeX) → Worked Examples → Python Examples → Visualizations → Exercises (basic/intermediate/advanced) → Solutions → Conclusion.
- Explain each topic in layers: intuition first, then formal definition, worked examples, visuals, code, exercises.
- Default libraries: numpy, matplotlib; pandas and sympy when useful. In `00_prerequisites/` no deep-learning frameworks — the point is to build everything from numpy so nothing is hidden. In `02_pytorch/` use torch, but map every framework call to the prerequisites notebook that built it by hand, and cross-check against numpy where a gradient is involved. In `03_mlx/` likewise with MLX, and cross-check against both numpy and the PyTorch notebook's results; remember MLX parameters are values in a tree (assigning one array to two attributes does not tie them).
- Code cells should run independently where practical; readable variable names, no dense one-liners.
- Plots use matplotlib with figsize, title, axis labels, grid, and legends.
- Before finishing: verify the notebook JSON is valid, all cells render, and code runs.

Series conventions:

- Prerequisites title cells end with "This is notebook N of 10 in the **Deep Learning Prerequisites** series."; pytorch title cells end with "It is the PyTorch companion of prerequisites notebook NN and the Mth notebook of the **pytorch** series." mlx title cells end with "It is the MLX companion of prerequisites notebook NN (and of PyTorch notebook M) and the Mth notebook of the **mlx** series."; gpt title cells end with "It is notebook N of 6 in the **gpt** series, which builds a GPT from a single neuron in six steps, each fixing the one before."; dynamics title cells end with "It applies differential equations notebook NN to prerequisites notebook NN and is the Mth notebook of the **dynamics** series."
- The Introduction has a **Prerequisites** list. In `00_prerequisites/` it links the specific notebooks in the sibling repositories it relies on (relative links like `../../LearningCalculus/coursera/03_gradient_descent/`); in `02_pytorch/` and `03_mlx/` it links the prerequisites notebooks (and, for MLX, the PyTorch notebook) being mirrored, plus a sibling-repository notebook only where one adds something.
- The Conclusion ends with a **Next** paragraph hinting at the following notebook's topic.
- The notebooks in `00_prerequisites/`, `02_pytorch/`, `03_mlx/` and `01_gpt/` are complete: ten, four, four and six (no outline markers remain). `04_dynamics/` has 01–03 of 4; create the last one complete, never as an outline. Notebook 03 trains small neural ODEs whose last digits differ between the Anaconda and PyCharm environments (chaotic training), so its prose uses ranges and its sheet script asserts only qualitative facts for those runs. New notebooks, in these folders or in a new one, follow the same conventions and build on the prerequisites by explicit reference ("notebook 08's training loop", etc.).
- Write prose that stays true from run to run. Training on a GPU, library versions and machine speed all change exact numbers: describe patterns and use ranges ("about 99%", "roughly 75–90%") rather than one run's specifics (which attention head does what, which digit pair is confused most), time code after a warm-up and over several repeats, and quote exact numbers only where the notebook prints them deterministically (CPU runs, fixed seeds, closed-form checks).
- The `.ipynb` files are the source of truth: edit them directly. (They were first generated by builder scripts kept outside the repo; those scripts no longer exist, so there is nothing to keep in sync.)
- Each notebook embeds a one-page concept sheet (`<folder>/img/NN_*.png`, in a "The whole story on one page" cell before the Exercises). The sheets are generated by `scripts/make_*_concept_images.py` (shared style in `scripts/viz_style.py`), which recompute every number from the notebook's data and seeds and assert it against the values the notebook prints. Those values are copied into the scripts as constants (committed notebooks carry no outputs): if you change a notebook's numbers or text that a sheet shows, update them and rerun the script, naming only the sheets that changed for `make_pytorch_mlx_concept_images.py` (e.g. `mlx_03`), since GPU-trained sheets change on every run.
- Currency dollar signs: never write a literal `$` in prose (PyCharm pairs it with the next math `$`); write amounts as code spans.

## Environment

Python 3 with Jupyter. Run notebooks with `jupyter notebook`.

Two Python environments touch the notebooks: Anaconda (numpy 1.x, `/opt/anaconda3/bin/python`) executes them during authoring, and the user's PyCharm virtualenv (numpy 2.x) runs them interactively. Write numpy code that works in both — keep the `np.trapezoid` shim (`if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz`) in the imports cell, and avoid APIs removed in numpy 2.0 (`np.trapz`, `np.in1d`, `np.row_stack`).

The two environments also differ in library versions (Anaconda has older torch and MLX than the PyCharm venv), so generated text samples, and sometimes exact losses, differ between them.

To check a notebook's prose against real outputs without touching the outputs of the user's own runs, execute it into a scratch directory:

```bash
/opt/anaconda3/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir <scratch-dir> <directory>/<notebook>.ipynb
```

The notebook still runs from its own folder, so `data/` is found. Execute in place (`--inplace` instead of `--output-dir`) only when the working copy's outputs should be replaced.

## Git

Notebook outputs are stripped on commit via an nbstripout git filter (`.gitattributes` + local git config). In a fresh clone the filter must be re-registered once with `nbstripout --install --attributes .gitattributes`. Never commit notebooks with outputs; local working copies may keep them.
