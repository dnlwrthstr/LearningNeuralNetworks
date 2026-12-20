# Learning Neural Networks

A collection of Jupyter notebooks dedicated to understanding the mathematics behind neural networks — from the dot product inside a single neuron up to convolution and attention, built first in numpy and then rebuilt as small projects in PyTorch and MLX, and retold as one six-step path from a single neuron to a GPT. Each notebook follows the same layered style as the sibling repositories: intuition, formal theory, worked examples, Python code, visualizations, exercises.

This is the fourth repository of a series. The other three supply the foundations it builds on:

- [LearningLinearAlgebra](../LearningLinearAlgebra/) — vectors, matrices, transformations, eigenvalues, SVD.
- [LearningCalculus](../LearningCalculus/) — derivatives, the chain rule, gradients, gradient descent, Newton's method.
- [LearningProbability](../LearningProbability/) — distributions, expected value, joint distributions, maximum likelihood.

A fifth repository, [LearningDifferentialEquations](../LearningDifferentialEquations/), supplies the mathematics of continuous change used by the `04_dynamics/` folder below.

## Project Structure

### [Prerequisites](./00_prerequisites/)

The mathematical building blocks of deep learning, in the order they are needed, built entirely in numpy. Every notebook links back to the specific notebooks in the three foundation repositories it relies on.

| # | Notebook | What it covers | Where it shows up |
|---|---|---|---|
| 01 | [Vectors and Dot Products](./00_prerequisites/01_vectors_and_dot_products.ipynb) | dot product, norm, angle, cosine similarity | a neuron; attention scores; embeddings |
| 02 | [Matrix Multiplication as Transformation](./00_prerequisites/02_matrix_multiplication_as_transformation.ipynb) | shapes, row/column/geometric views, batching | every dense layer |
| 03 | [Nonlinearities and Activation Functions](./00_prerequisites/03_activation_functions.ipynb) | sigmoid, tanh, ReLU, GELU; why stacking linear layers is pointless | between every two layers |
| 04 | [The Chain Rule and Computation Graphs](./00_prerequisites/04_chain_rule_and_computation_graphs.ipynb) | multivariable chain rule, Jacobians, finite-difference checks | backpropagation |
| 05 | [Gradient Descent](./00_prerequisites/05_gradient_descent.ipynb) | learning rate, SGD, momentum, Adam | every training loop |
| 06 | [Backpropagation from Scratch](./00_prerequisites/06_backpropagation_from_scratch.ipynb) | a scalar autograd engine in ~80 lines | `loss.backward()` |
| 07 | [Softmax and Cross-Entropy](./00_prerequisites/07_softmax_and_cross_entropy.ipynb) | categorical distribution, negative log-likelihood, the gradient p − y | the output layer of every classifier |
| 08 | [A Tiny Neural Network in NumPy](./00_prerequisites/08_tiny_neural_network_in_numpy.ipynb) | forward, loss, backward, update — end to end | capstone of the prerequisites |
| 09 | [Convolution](./00_prerequisites/09_convolution.ipynb) | 1-D/2-D convolution, filters, weight sharing, the convolution theorem (FFT) | CNNs |
| 10 | [Attention](./00_prerequisites/10_attention.ipynb) | queries/keys/values, scaled dot-product attention, positional encodings, masks | transformers |

**Status:** complete. Every notebook has full theory, worked examples, numpy code checked against finite differences where gradients are involved, visualizations, and three tiers of exercises with solutions. All notebooks execute end to end.

### [GPT](./01_gpt/)

One path from a single neuron to a GPT in six steps, **each fixing the one before**, in numpy: every forward and backward pass is written by hand and checked against finite differences. The six steps follow the outline of the video [The Entire Architecture Behind AI, Explained From Zero to GPT](https://www.youtube.com/watch?v=VeDkXDlAnjM) (Latent Theory). The prerequisites hold the full mathematics; these notebooks tell the story at a quicker pace, refer back to the prerequisites for the derivations, and spend their space on what each step adds.

| # | Notebook | What it covers | Fixes | Leaves |
|---|---|---|---|---|
| 01 | [One Neuron](./01_gpt/01_one_neuron.ipynb) | a weighted vote and a threshold; weights as a direction, bias as an offset; logic gates by hand; the sigmoid as a soft decision | — | the weights come from our heads |
| 02 | [Teach It to Learn](./01_gpt/02_teach_it_to_learn.ipynb) | a loss to follow downhill, the gradient $(p - y)x$, gradient descent, the perceptron rule; the neuron trained, then stuck on XOR and the spiral | hand-set weights | one neuron draws only a straight line |
| 03 | [Make It Deep](./01_gpt/03_make_it_deep.ipynb) | hidden layers as a change of coordinates, XOR and the spiral solved, depth as folding; vanishing gradients and the residual connections and normalization that fix them | the straight line | inputs are coordinates, not words |
| 04 | [Words Into Numbers](./01_gpt/04_words_into_numbers.ipynb) | one-hot vectors, characters, words and byte-pair encoding, learned embeddings, a neural n-gram language model on Shakespeare | text as numbers | a fixed window with a weight per position |
| 05 | [Words Look at Each Other](./01_gpt/05_words_look_at_each_other.ipynb) | causal self-attention and position embeddings in a language model, trained with a hand-written backward pass | the fixed window | attention only mixes; one layer, no depth |
| 06 | [The Whole Machine](./01_gpt/06_the_whole_machine.ipynb) | the transformer block (layer norm, attention, MLP, residuals), a small GPT trained in numpy, sampling, a KV cache, and the scale of GPT-2 and GPT-3 | depth and computation per token | — |

Notebooks 04–06 use the Tiny Shakespeare corpus of `02_pytorch/03`, downloaded into `01_gpt/data/` on first use. Notebooks 05 and 06 score their models on identical validation windows; 04 uses the same seed with shorter windows. At this size, the numpy GPT of notebook 06 is far ahead of notebook 05's models but only about level with notebook 04's well-tuned n-gram model at the same context. Its advantage shows with scale, as `02_pytorch/03` demonstrates. The whole series runs in about ten minutes on a laptop CPU.

**Status:** complete. All six notebooks execute end to end.

### [PyTorch](./02_pytorch/)

The prerequisites rebuilt in a framework, one notebook per project, each mapping every framework call back to the notebook that built it by hand.

| # | Notebook | What it covers | Mirrors |
|---|---|---|---|
| 01 | [A Tiny Neural Network in PyTorch](./02_pytorch/01_tiny_neural_network_in_pytorch.ipynb) | tensors, autograd, `nn.Linear` / `nn.Sequential`, `CrossEntropyLoss`, optimizers, `DataLoader`, state dicts; autograd checked against the hand-derived backward pass | prerequisites 08 |
| 02 | [A Convolutional Network on Handwritten Digits](./02_pytorch/02_convolutional_network_on_digits.ipynb) | MNIST as `(N, C, H, W)` tensors, `nn.Conv2d` checked against numpy, `MaxPool2d`, a LeNet-style network at 99% test accuracy vs a dense baseline, learned kernels, confusion matrix, receptive fields measured with autograd, shift robustness | prerequisites 09 |
| 03 | [A Minimal Language Model](./02_pytorch/03_minimal_language_model.ipynb) | a character-level GPT on Shakespeare: next-token windows, embeddings, batched causal multi-head attention checked against numpy and `nn.MultiheadAttention`, training against uniform and bigram baselines, perplexity, sampling with temperature and top-k, attention heads inspected, what the causal mask protects against | prerequisites 10, 07 |
| 04 | [Ensembling Language Models](./02_pytorch/04_ensembling_language_models.ipynb) | three small GPTs combined per position as a mixture and a product of experts; raw-logit averaging equals the product of experts (shift invariance), the mixture needs log-softmax; sliding-window scoring across context lengths; Jensen and AM–GM bounds checked at every position; a scrambled vocabulary; weights fitted by EM and gradient descent (gradients checked against numpy); ensemble sampling; ensemble vs one model at equal compute | prerequisites 07, pytorch 03 |

These notebooks need PyTorch: `pip install torch` (listed as optional in `requirements.txt`). Datasets are downloaded on first use into `data/` inside the notebook's directory, checked against a SHA-256 hash, and never committed; if `data/` has no MNIST but Keras's cache (`~/.keras/datasets/mnist.npz`) does, that copy is used instead.

The first three notebooks cover a dense network, a convolutional network and a transformer — the same training loop with different layers in the middle. The fourth combines trained language models at the level of their next-token distributions.

**Status:** complete. All four notebooks execute end to end.

### [MLX](./03_mlx/)

The same projects in [MLX](https://github.com/ml-explore/mlx), Apple's array framework for Apple silicon, each mirroring its PyTorch counterpart section by section so the two can be read side by side. What is different is the framework's design — lazy evaluation, unified memory, gradients as function transformations (`mx.grad`, `nn.value_and_grad`), parameter trees, `optimizer.update`, channels-last convolutions, `mx.compile` — and each notebook's theory section is a translation guide from PyTorch.

| # | Notebook | MLX-specific content | Mirrors |
|---|---|---|---|
| 01 | [A Tiny Neural Network in MLX](./03_mlx/01_tiny_neural_network_in_mlx.ipynb) | arrays and lazy evaluation, `mx.grad` / `nn.value_and_grad`, parameter trees, `optimizer.update` + `mx.eval`, a compiled step, `safetensors`; gradients checked against the numpy backward pass; gradients of intermediates via `mx.grad`; a `custom_function` ReLU | prerequisites 08, pytorch 01 |
| 02 | [A Convolutional Network on Handwritten Digits](./03_mlx/02_convolutional_network_on_digits.ipynb) | channels-last `(N, H, W, C)` images and `(C_out, k, k, C_in)` kernels, `nn.Conv2d` checked against numpy, a compiled step at about a second per epoch, receptive fields via `mx.grad`, `mx.roll` equivariance tests | prerequisites 09, pytorch 02 |
| 03 | [A Minimal Language Model](./03_mlx/03_minimal_language_model.ipynb) | hand-written attention checked against numpy and `nn.MultiHeadAttention`'s additive mask, `clip_grad_norm` in a compiled step, `mx.random.categorical` sampling, why weight tying by assignment does nothing in MLX (and `Embedding.as_linear`) | prerequisites 10, pytorch 03 |
| 04 | [Ensembling Language Models](./03_mlx/04_ensembling_language_models.ipynb) | mixtures and products of experts with `nn.log_softmax` / `mx.logsumexp`, checked against numpy in float64; ensemble weights fitted as plain functions with `mx.grad` and `optimizer.apply_gradients` (and why MLX's `Adam`/`AdamW` need `bias_correction=True` to match PyTorch); sampling with `mx.random.categorical` on fused log-probabilities; one lazy graph for all members; temperature before vs after fusing; entropy-gated weights | prerequisites 07, pytorch 04 |

These notebooks need MLX: `pip install mlx` (Apple silicon only, listed as optional in `requirements.txt`). If `import mlx.core` fails with "No module named 'mlx.core'", the package is not installed in the active interpreter.

**Status:** complete. All four notebooks execute end to end.

### [Dynamics](./04_dynamics/)

Training and generation seen as differential equations: each notebook takes a result from [LearningDifferentialEquations](../LearningDifferentialEquations/) and applies it to a network, in numpy, building on the prerequisites.

| # | Notebook | What it covers | Builds on |
|---|---|---|---|
| 01 | [Gradient Flow](./04_dynamics/01_gradient_flow.ipynb) | gradient descent as Euler's method on dθ/dt = −∇L, the stability limit η < 2/λ_max and the cost of conditioning, sharpness, large learning rates selecting flat minima, the modified loss L + η/4 ‖∇L‖², progressive sharpening and the edge of stability on a 37-parameter network | prerequisites 05, 06, 08; DE 03, 05, 06 |
| 02 | [Momentum as a Heavy Ball](./04_dynamics/02_momentum_as_a_heavy_ball.ipynb) | momentum as a discretized damped oscillator, one friction for all curvatures, √κ steps instead of κ, Polyak's parameters, choosing β (and the divergence below the stability threshold), Nesterov as heavy ball with curvature-proportional friction, inertia on Rosenbrock and a rippled loss, a convex function on which tuned heavy ball cycles | prerequisites 05; dynamics 01; DE 04, 05 |
| 03 | [Residual Networks and Neural ODEs](./04_dynamics/03_residual_networks_and_neural_odes.ipynb) | a residual block as one Euler step and depth as time, neural ODEs with a hand-written adjoint (checked against finite differences), backpropagation through a ResNet as a discretized adjoint, why flows cannot tear (a 2-D flow cannot cleanly separate concentric circles, an augmented 3-D one can), unstable backward reconstruction, stiffening during training | prerequisites 05, 06, 08, 10; DE 01, 03, 05 |
| 04 | [Diffusion Models](./04_dynamics/04_diffusion_models.ipynb) | the forward process in closed form, a 128-unit score network trained in numpy by denoising score matching (noise prediction, log-uniform times), the learned score against the exact score of eight Gaussians, sampling with the reverse SDE and the probability-flow ODE plus Tweedie's final step, step counts, memorization by a perfect score, exact likelihoods through the flow's divergence | prerequisites 05, 08; dynamics 03; DE 07, 08; LearningProbability |

**Status:** complete. All four notebooks execute end to end in numpy; every gradient is written by hand and checked against finite differences, and every learned score against the exact one.

### [Scripts](./scripts/)

Every notebook embeds a one-page concept sheet (`<folder>/img/NN_*.png`, in the cell "The whole story on one page" before the exercises). The sheets are generated by `scripts/make_*_concept_images.py`, with a shared style in `scripts/viz_style.py`. Each script recomputes every number on its sheets from the notebook's data and seeds and checks them against the values the notebook prints, which are copied into the script (committed notebooks carry no outputs). After changing a number or a phrase that a sheet shows, update those values if needed and rerun the script:

```bash
python scripts/make_prerequisites_06_10_concept_images.py
```

The scripts for the PyTorch and MLX sheets retrain the models and need `torch` or `mlx`. GPU training is not reproducible, so redrawing such a sheet changes its image even when nothing on it should; `make_pytorch_mlx_concept_images.py` therefore takes the names of the sheets to redraw (for example `mlx_03`), and draws all six only when given none.

### Root Files

- `GUIDELINES.md`: The specification every notebook follows (structure, teaching style, code and visualization standards).
- `CLAUDE.md`: Working notes for Claude Code: conventions, the two Python environments, and how to verify a notebook.
- `requirements.txt`: The core libraries, with `torch` and `mlx` as optional extras.

## Getting Started

You need a Python 3 environment. Install the dependencies:

```bash
pip install -r requirements.txt
```

Notebook outputs are stripped automatically on commit. After cloning, register the git filter once:

```bash
nbstripout --install --attributes .gitattributes
```

Start the Jupyter Notebook server:

```bash
jupyter notebook
```

## License

This project is for educational purposes.
