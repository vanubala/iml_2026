# %%
# %load_ext autoreload
# %autoreload 2

# %%
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# Set global seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# %% [markdown]
# **Group members:** [your names]
# **Course:** Introduction to Machine Learning — Assignment 3 (Understanding MLPs)

# %% [markdown]
# ---
# ## Part 1: Expressivity: Linear Layers and ReLU (2 points)

# %% [markdown]
# ### 1(a) Composition of Linear Layers without Nonlinearities (1 point)
# > Consider a $K$-layer network ($K \ge 2$) without nonlinear activation functions. Each layer computes
# > $$h_k = W_k h_{k-1} + b_k, \quad h_0 = x$$
# > where $W_k \in \mathbb{R}^{d_k \times d_{k-1}}$ and $b_k \in \mathbb{R}^{d_k}$.
# >
# > 1. Show that the composition of these $K$ layers is equivalent to a single affine transformation of the form $f(x) = Wx + b$. Express both $W$ and $b$ in terms of the individual layer parameters.
# > 2. Assume that all layers, including the input and output layers, have the same dimension $d$. Compute the total number of trainable parameters (weights and biases) in the $K$-layer affine network and compare it with the number of parameters in the equivalent single affine map. What does this imply about the parameter efficiency and expressive power of adding depth without nonlinear activation functions?
#
# **Derivation & Explanation:**
#
# *(Write your step-by-step derivation of $W$, $b$, parameter counts, and discussion here)*
#
# 1. **Equivalent Affine Map:**
#    $$W = \dots$$
#    $$b = \dots$$
#
# 2. **Parameter Count Comparison & Implications:**
#    - $K$-layer network parameters: $\dots$
#    - Single affine map parameters: $\dots$
#    - Implications: $\dots$

# %% [markdown]
# ### 1(b) One-Hidden-Layer ReLU Network Expressivity (1 point)
# > Consider a one-hidden-layer ReLU network for scalar inputs:
# > $$g(x) = \sum_{i=1}^{m} v_i \operatorname{ReLU}(w_i x + b_i) + c, \quad w_i \ne 0.$$
# >
# > 1. Prove that $g$ is continuous and piecewise affine, with at most $m+1$ affine intervals.
# > 2. Construct explicit parameters for $m=2$ such that $g(x) = |x|$ for every $x \in \mathbb{R}$.
# > 3. Can a finite-width network of the same form represent $g(x) = x^2$ exactly for every $x \in [-1, 1]$? Justify your answer.
#
# **Proof & Construction:**
#
# *(Write your proof, explicit parameters for $|x|$, and justification for $x^2$ here)*
#
# 1. **Continuity and Piecewise Linearity:**
#    $\dots$
#
# 2. **Explicit Parameters for $g(x) = |x|$ ($m=2$):**
#    - $w_1 = \dots, \quad b_1 = \dots, \quad v_1 = \dots$
#    - $w_2 = \dots, \quad b_2 = \dots, \quad v_2 = \dots$
#    - $c = \dots$
#
# 3. **Exact Representation of $g(x) = x^2$ on $[-1, 1]$:**
#    $\dots$

# %%
# Optional: Quick sanity check for 1(b) construction of |x|
x_test = np.linspace(-3, 3, 100)
# Replace placeholders with your derived parameters:
w1, b1, v1 = 0.0, 0.0, 0.0
w2, b2, v2 = 0.0, 0.0, 0.0
c = 0.0

g_x = v1 * np.maximum(0, w1 * x_test + b1) + v2 * np.maximum(0, w2 * x_test + b2) + c
# print("Max error vs |x|:", np.max(np.abs(g_x - np.abs(x_test))))


# %% [markdown]
# ---
# ## Part 2: Backpropagation (6 points)

# %% [markdown]
# ### 2(a) Gradient of Cross-Entropy Loss w.r.t. Logits $z_2$ (1 point)
# > Starting from the definitions of softmax and cross-entropy:
# > $$\mathcal{L} = -\sum_{k=1}^{C} y_k \log p_k, \qquad p_k = \frac{\exp(z_{2,k})}{\sum_{j=1}^{C} \exp(z_{2,j})}$$
# > derive step by step that
# > $$\frac{\partial \mathcal{L}}{\partial z_2} = p - y.$$
#
# **Derivation:**
#
# *(Write your step-by-step derivation here)*

# %% [markdown]
# ### 2(b) Gradients of Output Layer Parameters (1.5 points)
# > Using the chain rule, derive expressions for the gradients of the output layer parameters:
# > $$\frac{\partial \mathcal{L}}{\partial W_2}, \qquad \frac{\partial \mathcal{L}}{\partial b_2}$$
# > Express your answers in matrix/vector notation and state their dimensions.
#
# **Derivation:**
#
# *(Write your matrix/vector derivations and state dimensions here)*
# - $\frac{\partial \mathcal{L}}{\partial W_2} = \dots \in \mathbb{R}^{\dots \times \dots}$
# - $\frac{\partial \mathcal{L}}{\partial b_2} = \dots \in \mathbb{R}^{\dots}$

# %% [markdown]
# ### 2(c) Manual NumPy Implementation in `float64` (2 points)
# > Implement the forward pass and the two parameter gradients from part (b) using NumPy with double precision (`float64`), without using automatic differentiation.

# %%
# Define inputs and parameters in float64
x_np = np.array([0.6, -1.2, 0.3, 0.8], dtype=np.float64)
y_np = np.array([0.0, 1.0], dtype=np.float64)

W1_np = np.array([
    [ 0.2, -0.3,  0.4,  0.1],
    [-0.5,  0.2,  0.1, -0.2],
    [ 0.3,  0.1, -0.4,  0.2]
], dtype=np.float64)
b1_np = np.array([0.1, -0.1, 0.2], dtype=np.float64)

W2_np = np.array([
    [ 0.3, -0.2,  0.5],
    [-0.4,  0.6, -0.1]
], dtype=np.float64)
b2_np = np.array([0.05, -0.08], dtype=np.float64)

def forward_and_grad_numpy(x, y, W1, b1, W2, b2):
    # <implement forward pass here>
    # z1 = ...
    # h = ...
    # z2 = ...
    # p = ...
    # loss = ...

    # <implement gradients dL_dW2 and dL_db2 here>
    # dL_dz2 = ...
    # dL_dW2 = ...
    # dL_db2 = ...
    loss, dL_dW2, dL_db2 = None, None, None
    return loss, dL_dW2, dL_db2

loss_np, grad_W2_np, grad_b2_np = forward_and_grad_numpy(x_np, y_np, W1_np, b1_np, W2_np, b2_np)
print("NumPy Loss:", loss_np)
print("NumPy dL/dW2:\n", grad_W2_np)
print("NumPy dL/db2:\n", grad_b2_np)

# %% [markdown]
# ### 2(d) Verification with PyTorch Autograd (1.5 points)
# > Construct the same network in PyTorch, using identical parameter values and input data, and the same double precision (`float64`) as in part (c). Compare your NumPy gradients for $W_2$ and $b_2$ with those computed by PyTorch autograd. Report the maximum absolute difference for each of these two parameter gradients. Explain why the results should agree up to numerical precision.

# %%
# Convert arrays to PyTorch float64 tensors
x_pt = torch.tensor(x_np, dtype=torch.float64)
y_pt = torch.tensor(y_np, dtype=torch.float64)

W1_pt = torch.tensor(W1_np, dtype=torch.float64, requires_grad=True)
b1_pt = torch.tensor(b1_np, dtype=torch.float64, requires_grad=True)
W2_pt = torch.tensor(W2_np, dtype=torch.float64, requires_grad=True)
b2_pt = torch.tensor(b2_np, dtype=torch.float64, requires_grad=True)

# <implement PyTorch forward pass and backward() here>
# z1_pt = ...
# h_pt = ...
# z2_pt = ...
# loss_pt = ...
# loss_pt.backward()

# Compare gradients
# max_diff_W2 = np.max(np.abs(grad_W2_np - W2_pt.grad.numpy()))
# max_diff_b2 = np.max(np.abs(grad_b2_np - b2_pt.grad.numpy()))
# print(f"Max absolute difference (W2): {max_diff_W2:.3e}")
# print(f"Max absolute difference (b2): {max_diff_b2:.3e}")

# %% [markdown]
# **Explanation of Numerical Precision Agreement:**
#
# *(Explain why NumPy and PyTorch `float64` results agree up to machine epsilon $\approx 10^{-16}$ here)*


# %% [markdown]
# ---
# ## Part 3: Investigating Training Dynamics (5 points)

# %% [markdown]
# ### 3(a) Sigmoid vs. ReLU Training Dynamics & Gradient Magnitudes (2.5 points)
# > Use the first 2,000 training examples from `fashion_mnist.npz`. Normalize pixel values to $[0, 1]$, flatten to $\mathbb{R}^{784}$, and convert one-hot labels to integer class indices.
# > Train two MLPs ($784 \to 64 \to 64 \to 64 \to 64 \to 10$) with `nn.Sigmoid()` vs. `nn.ReLU()` using SGD (`lr=0.05`, `batch_size=128`, `epochs=30`, `seed=42`).
# > Plot the training cross-entropy loss across epochs for both models on the same axes, evaluated on the complete training dataset. Examine how weight gradient magnitudes vary across layers.

# %%
# Load and preprocess Fashion-MNIST (first 2,000 examples)
fmnist_data = np.load("fashion_mnist.npz")
X_fmnist = fmnist_data["X_train"][:2000].astype(np.float32)
Y_fmnist_raw = fmnist_data["Y_train"][:2000]

# Normalize pixel values to [0, 1] and flatten to (2000, 784)
if X_fmnist.max() > 1.0:
    X_fmnist = X_fmnist / 255.0
X_fmnist = X_fmnist.reshape(X_fmnist.shape[0], -1)

# Convert one-hot labels to integer class indices if needed
if Y_fmnist_raw.ndim > 1 and Y_fmnist_raw.shape[1] > 1:
    y_fmnist = np.argmax(Y_fmnist_raw, axis=1)
else:
    y_fmnist = Y_fmnist_raw.reshape(-1)

X_fmnist_t = torch.tensor(X_fmnist, dtype=torch.float32)
y_fmnist_t = torch.tensor(y_fmnist, dtype=torch.long)

print("Fashion-MNIST subset shape:", X_fmnist_t.shape, y_fmnist_t.shape)

# %%
class DeepMLP(nn.Module):
    def __init__(self, activation_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 64), activation_cls(),
            nn.Linear(64, 64),  activation_cls(),
            nn.Linear(64, 64),  activation_cls(),
            nn.Linear(64, 64),  activation_cls(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.net(x)

def train_and_track(model, X_train, y_train, lr=0.05, batch_size=128, epochs=30, seed=42):
    set_seed(seed)
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    loss_history = []
    grad_norms_history = [] # Store per-layer gradient magnitudes across epochs

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        # Evaluate full-dataset training loss and record layer gradient magnitudes
        model.eval()
        optimizer.zero_grad()
        full_logits = model(X_train)
        full_loss = criterion(full_logits, y_train)
        loss_history.append(full_loss.item())

        # Compute gradients on full training set to inspect gradient flow
        full_loss.backward()
        layer_norms = []
        for module in model.net:
            if isinstance(module, nn.Linear):
                # L2 norm (or mean abs value) of weight gradients
                layer_norms.append(module.weight.grad.norm(2).item())
        grad_norms_history.append(layer_norms)

    return loss_history, np.array(grad_norms_history)

# Train Sigmoid and ReLU models
set_seed(42)
model_sigmoid = DeepMLP(nn.Sigmoid)
losses_sig, grads_sig = train_and_track(model_sigmoid, X_fmnist_t, y_fmnist_t, seed=42)

set_seed(42)
model_relu = DeepMLP(nn.ReLU)
losses_relu, grads_relu = train_and_track(model_relu, X_fmnist_t, y_fmnist_t, seed=42)

# Plot training loss comparison & layer-wise gradient magnitudes
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(range(1, 31), losses_sig, label="Sigmoid MLP", marker="o", markersize=3)
axes[0].plot(range(1, 31), losses_relu, label="ReLU MLP", marker="s", markersize=3)
axes[0].set_title("Training Cross-Entropy Loss (Fashion-MNIST, N=2000)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot gradient L2 norms across layers at Epoch 1 (and/or final epoch)
layers = [f"Layer {i+1}" for i in range(5)]
axes[1].plot(layers, grads_sig[0], label="Sigmoid (Epoch 1)", marker="o")
axes[1].plot(layers, grads_relu[0], label="ReLU (Epoch 1)", marker="s")
axes[1].set_yscale("log")
axes[1].set_title("Weight Gradient L2 Norm Across Layers (Log Scale)")
axes[1].set_xlabel("Linear Layer")
axes[1].set_ylabel("||dL/dW||_2")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# **Findings & Optimization Analysis (3a):**
#
# *(Discuss the training curves, vanishing gradients in Sigmoid vs. healthy gradient propagation in ReLU, the metric used (`||dL/dW||_2`), and the stage of training measured)*

# %% [markdown]
# ### 3(b) Improving the Sigmoid Network (2 points)
# > Investigate possible ways to improve the training behavior of the Sigmoid network while retaining its four hidden layers and Sigmoid activations (e.g., Xavier/Glorot initialization, learning rate tuning, BatchNorm, Adam optimizer, input standardization).

# %%
# Example experiment scaffold for improving the 4-hidden-layer Sigmoid MLP
class ImprovedSigmoidMLP(nn.Module):
    def __init__(self, use_batchnorm=False, init_type="xavier"):
        super().__init__()
        layers = []
        dims = [784, 64, 64, 64, 64]
        for in_d, out_d in zip(dims[:-1], dims[1:]):
            lin = nn.Linear(in_d, out_d)
            if init_type == "xavier":
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
            layers.append(lin)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(out_d))
            layers.append(nn.Sigmoid())
        out_lin = nn.Linear(64, 10)
        if init_type == "xavier":
            nn.init.xavier_uniform_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
        layers.append(out_lin)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# <Run your controlled experiments here and plot against `losses_sig` baseline>

# %% [markdown]
# **Discussion of Modifications & Results (3b):**
#
# *(Describe the changes explored, justify choices, compare against baseline, and discuss limitations)*

# %% [markdown]
# ### 3(c) Theoretical Vanishing Gradient Bound (0.5 points)
# > Consider a scalar depth-$L$ network with unit weights and zero biases:
# > $$h_0 = x, \qquad h_l = \sigma(h_{l-1}), \quad l = 1, \dots, L, \qquad \sigma(t) = \frac{1}{1 + e^{-t}}.$$
# > For $x = 1$, use the chain rule to prove that
# > $$\left|\frac{dh_L}{dx}\right| \le 4^{-L}.$$
# > Compare this result with the corresponding network using ReLU activations. Explain which results are exact equalities and which are bounds.
#
# **Proof & Comparison:**
#
# *(Write your chain-rule proof using $\sigma'(t) = \sigma(t)(1 - \sigma(t)) \le \frac{1}{4}$ and compare with ReLU here)*


# %% [markdown]
# ---
# ## Part 4: Investigating Model Performance (7 points)

# %% [markdown]
# ### 4(a) Baseline MLP on MNIST (2 points)
# > Load `mnist_training.npz`, normalize pixel values to $[0, 1]$, and flatten images to $\mathbb{R}^{784}$. Train an MLP ($784 \to 128 \to 10$) with ReLU hidden activation (`Adam`, `lr=0.001`, `batch_size=128`, `epochs=60`, `seed=42`).
# > Plot training accuracy and cross-entropy loss across epochs, evaluated on the complete training dataset. Report whether the targets ($\ge 75\%$ accuracy and $< 0.5$ cross-entropy loss) were achieved.

# %%
# Load and inspect MNIST training data
mnist_data = np.load("mnist_training.npz")
print("Keys in mnist_training.npz:", list(mnist_data.keys()))

X_mnist = mnist_data["X_train"].astype(np.float32)
# Handle either 'y_train' or 'Y_train'
y_key = "y_train" if "y_train" in mnist_data else "Y_train"
y_mnist_raw = mnist_data[y_key]

if X_mnist.max() > 1.0:
    X_mnist = X_mnist / 255.0
X_mnist = X_mnist.reshape(X_mnist.shape[0], -1)

if y_mnist_raw.ndim > 1 and y_mnist_raw.shape[1] > 1:
    y_mnist = np.argmax(y_mnist_raw, axis=1)
else:
    y_mnist = y_mnist_raw.reshape(-1)

X_mnist_t = torch.tensor(X_mnist, dtype=torch.float32)
y_mnist_t = torch.tensor(y_mnist, dtype=torch.long)

print("MNIST dataset shape:", X_mnist_t.shape, y_mnist_t.shape)
print("Unique labels:", torch.unique(y_mnist_t).tolist())

# %%
class BaselineMNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

def train_mnist_experiment(model, X_train, y_train, optimizer, batch_size=128, epochs=60, seed=42):
    set_seed(seed)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    train_accs = []

    for epoch in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

        # Evaluate on complete training set
        model.eval()
        with torch.no_grad():
            logits = model(X_train)
            loss = criterion(logits, y_train).item()
            preds = logits.argmax(dim=1)
            acc = (preds == y_train).float().mean().item() * 100.0
            train_losses.append(loss)
            train_accs.append(acc)

    return train_losses, train_accs

set_seed(42)
mnist_baseline = BaselineMNIST()
opt_baseline = torch.optim.Adam(mnist_baseline.parameters(), lr=0.001)
base_losses, base_accs = train_mnist_experiment(
    mnist_baseline, X_mnist_t, y_mnist_t, opt_baseline, batch_size=128, epochs=60, seed=42
)

print(f"Final Training Accuracy: {base_accs[-1]:.2f}% (Target: >= 75%)")
print(f"Final Training Loss:     {base_losses[-1]:.4f} (Target: < 0.50)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(range(1, 61), base_accs, label="Train Accuracy")
axes[0].axhline(75.0, color="r", linestyle="--", label="Target (75%)")
axes[0].set_title("MNIST Baseline Training Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(1, 61), base_losses, label="Train Cross-Entropy Loss")
axes[1].axhline(0.5, color="r", linestyle="--", label="Target (0.5)")
axes[1].set_title("MNIST Baseline Training Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Cross-Entropy Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# **Baseline Results & Target Assessment (4a):**
#
# *(Report final accuracy and cross-entropy loss, and note why the targets were or were not achieved)*

# %% [markdown]
# ### 4(b) Further Experiments to Improve Performance (2.5 points)
# > Conduct further experiments (modifying architecture width/depth, learning rate, batch size, epochs, etc.) to try to improve performance on the provided training dataset. Document your experiments, justify your choices, and inspect the dataset if needed!

# %%
# Tip: Check dataset characteristics (e.g., duplicate inputs with conflicting labels / label noise)
# unique_x, inverse_idx, counts = torch.unique(X_mnist_t, dim=0, return_inverse=True, return_counts=True)
# print("Total samples:", len(X_mnist_t), "| Unique images:", len(unique_x))

# <Implement your wider/deeper architectures and hyperparameter experiments here>

# %% [markdown]
# **Experimental Log & Conclusions (4b):**
#
# *(Document your tested configurations, accuracy/loss results, and conclusions)*

# %% [markdown]
# ### 4(c) Mathematical Analysis & Theoretical Bounds (1.5 points)
# > Derive and justify any theoretical bounds on the achievable training accuracy and cross-entropy loss, stating your assumptions clearly. Discuss how your mathematical analysis relates to your experimental results.
#
# **Mathematical Analysis:**
#
# *(Derive the Bayes-optimal / empirical conditional entropy lower bound on cross-entropy loss and upper bound on accuracy when identical/ambiguous inputs have noisy labels)*

# %% [markdown]
# ### 4(d) Model Capacity vs. Data Limitations (1 point)
# > Discuss whether increasing the width or depth of the network would necessarily resolve the observed difficulties. Explain what your investigation reveals about the distinction between limitations imposed by the model and limitations imposed by the data.
#
# **Discussion:**
#
# *(Discuss universal approximation / capacity vs. irreducible Bayes error / label noise in the dataset)*

# %% [markdown]
# ---
# ## Peer Review Paragraph (0 points)
# *(Optional: Outline work distribution within the group, or send individually via email with topic `[IML] HW3 Peer Review G. {your group number}`)*