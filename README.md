# Learning Neural Networks

A collection of Jupyter notebooks dedicated to understanding the mathematics behind neural networks — from the dot product inside a single neuron up to convolution and attention. Each notebook follows the same layered style as the sibling repositories: intuition, formal theory, worked examples, Python code, visualizations, exercises.

This is the fourth repository of a series. The other three supply the foundations it builds on:

- [LearningLinearAlgebra](../LearningLinearAlgebra/) — vectors, matrices, transformations, eigenvalues, SVD.
- [LearningCalculus](../LearningCalculus/) — derivatives, the chain rule, gradients, gradient descent, Newton's method.
- [LearningProbability](../LearningProbability/) — distributions, expected value, joint distributions, maximum likelihood.

## Project Structure

### [Prerequisites](./prerequisites/)

The mathematical building blocks of deep learning, in the order they are needed, built entirely in numpy. Every notebook links back to the specific notebooks in the three foundation repositories it relies on.

| # | Notebook | What it covers | Where it shows up |
|---|---|---|---|
| 01 | [Vectors and Dot Products](./prerequisites/01_vectors_and_dot_products.ipynb) | dot product, norm, angle, cosine similarity | a neuron; attention scores; embeddings |
| 02 | [Matrix Multiplication as Transformation](./prerequisites/02_matrix_multiplication_as_transformation.ipynb) | shapes, row/column/geometric views, batching | every dense layer |
| 03 | [Nonlinearities and Activation Functions](./prerequisites/03_activation_functions.ipynb) | sigmoid, tanh, ReLU, GELU; why stacking linear layers is pointless | between every two layers |
| 04 | [The Chain Rule and Computation Graphs](./prerequisites/04_chain_rule_and_computation_graphs.ipynb) | multivariable chain rule, Jacobians, finite-difference checks | backpropagation |
| 05 | [Gradient Descent](./prerequisites/05_gradient_descent.ipynb) | learning rate, SGD, momentum, Adam | every training loop |
| 06 | [Backpropagation from Scratch](./prerequisites/06_backpropagation_from_scratch.ipynb) | a scalar autograd engine in ~80 lines | `loss.backward()` |
| 07 | [Softmax and Cross-Entropy](./prerequisites/07_softmax_and_cross_entropy.ipynb) | categorical distribution, negative log-likelihood, the gradient p − y | the output layer of every classifier |
| 08 | [A Tiny Neural Network in NumPy](./prerequisites/08_tiny_neural_network_in_numpy.ipynb) | forward, loss, backward, update — end to end | capstone of the prerequisites |
| 09 | [Convolution](./prerequisites/09_convolution.ipynb) | 1-D/2-D convolution, filters, weight sharing, the convolution theorem (FFT) | CNNs |
| 10 | [Attention](./prerequisites/10_attention.ipynb) | queries/keys/values, scaled dot-product attention, positional encodings, masks | transformers |

**Status:** complete. Every notebook has full theory, worked examples, numpy code checked against finite differences where gradients are involved, visualizations, and three tiers of exercises with solutions. All notebooks execute end to end.

### [PyTorch](./pytorch/)

The prerequisites rebuilt in a framework, one notebook per project, each mapping every framework call back to the notebook that built it by hand.

| # | Notebook | What it covers | Mirrors |
|---|---|---|---|
| 01 | [A Tiny Neural Network in PyTorch](./pytorch/01_tiny_neural_network_in_pytorch.ipynb) | tensors, autograd, `nn.Linear` / `nn.Sequential`, `CrossEntropyLoss`, optimizers, `DataLoader`, state dicts; autograd checked against the hand-derived backward pass | prerequisites 08 |
| 02 | [A Convolutional Network on Handwritten Digits](./pytorch/02_convolutional_network_on_digits.ipynb) | MNIST as `(N, C, H, W)` tensors, `nn.Conv2d` checked against numpy, `MaxPool2d`, a LeNet-style network at 99% test accuracy vs a dense baseline, learned kernels, confusion matrix, receptive fields measured with autograd, shift robustness | prerequisites 09 |
| 03 | [A Minimal Language Model](./pytorch/03_minimal_language_model.ipynb) | a character-level GPT on Shakespeare: next-token windows, embeddings, batched causal multi-head attention checked against numpy and `nn.MultiheadAttention`, training against uniform and bigram baselines, perplexity, sampling with temperature and top-k, attention heads inspected, what the causal mask protects against | prerequisites 10, 07 |

These notebooks need PyTorch: `pip install torch` (listed as optional in `requirements.txt`). Datasets are downloaded on first use into `data/` inside the notebook's directory and are not committed.

The three notebooks cover a dense network, a convolutional network and a transformer — the same training loop with different layers in the middle.

### Root Files

- `GUIDELINES.md`: The specification every notebook follows (structure, teaching style, code and visualization standards).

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
