# Singular Value Decomposition (SVD) from Scratch

[SVD.py](SVD.py) implements SVD using only NumPy. Its `SVD` class splits a matrix into `U`, `Σ` and `V` using the eigen-decomposition of the Gram matrix `AᵀA`, without calling `np.linalg.svd`.

## What SVD does

Any real matrix *A* (*m* × *n*) can be written as the product of three simpler matrices:

$$A = U \, \Sigma \, V^T$$

| Part | Shape | Meaning |
|---|---|---|
| `V` | *n* × *n* | Its columns (the **right singular vectors**) are orthonormal directions in the input space |
| `Σ` | *n* × *n* here | Diagonal matrix of **singular values** σ₁ ≥ σ₂ ≥ … ≥ 0: how much *A* stretches each direction |
| `U` | *m* × *m* | Its columns (the **left singular vectors**) are orthonormal directions in the output space |

Read from right to left, every matrix does the same three things: **rotate** (`Vᵀ`), **stretch** along the axes (`Σ`), then **rotate** again (`U`).

SVD is behind PCA, low-rank approximation and image compression, the pseudo-inverse and least squares, recommender systems, and latent semantic analysis.

## How the code works

### Step 1: Build the Gram matrix

```python
return self.A.T @ self.A
```

*AᵀA* is an *n* × *n* matrix that is symmetric and positive semi-definite, so its eigenvalues are real and never negative. Substituting the SVD shows why it is useful:

$$A^T A = V \, \Sigma^T U^T U \, \Sigma \, V^T = V \, \Sigma^2 \, V^T$$

So the eigenvectors of *AᵀA* are the columns of `V`, and its eigenvalues are the **squared** singular values.

### Step 2: Get `V` and `Σ` from the eigen-decomposition

```python
eigenvalues, eigenvectors = np.linalg.eig(gram)
idx_sorted = np.argsort(eigenvalues)[::-1]
singular_values = np.sqrt(np.clip(eigenvalues[idx_sorted], 0, None))
V = eigenvectors[:, idx_sorted]
sigma = np.diag(singular_values)
```

- Eigenvalues are sorted largest first, and the eigenvector columns are reordered to match, so σ₁ is always the biggest.
- `np.clip(..., 0, None)` guards against tiny negative eigenvalues (like `-1e-15`) caused by floating-point error before taking the square root.
- The singular values go on the diagonal of `sigma`.

### Step 3: Get `U` from `A`, `V` and `Σ`

```python
U[:, i] = (self.A @ V[:, i]) / sigma[i, i]
```

Multiplying *A = UΣVᵀ* on the right by *V* gives *AV = UΣ*, so column by column:

$$A \, v_i = \sigma_i \, u_i \quad\Rightarrow\quad u_i = \frac{A \, v_i}{\sigma_i}$$

Computing `U` this way, instead of from a separate eigen-decomposition of *AAᵀ*, keeps the signs of each `uᵢ` consistent with its `vᵢ`, so the product *UΣVᵀ* rebuilds *A* exactly.

### `apply`

```python
V, sigma = self.__compute_v_and_sigmas()
U = self.__compute_U(V, sigma)
return (U, sigma, V)
```

Returns `U`, `Σ` and `V`. Note it returns **`V`, not `Vᵀ`** (unlike `np.linalg.svd`, which returns `Vt`), so rebuild the matrix with `U @ sigma @ V.T`.

## Usage

```python
import numpy as np
from SVD import SVD

A = np.random.rand(5, 5)

U, sigma, V = SVD(A).apply()

print(np.diag(sigma))                     # singular values, largest first
print(np.allclose(U @ sigma @ V.T, A))    # True
```

**Low-rank approximation.** Keeping only the top *k* singular values gives the best rank-*k* approximation of *A*:

```python
k = 2
A_k = U[:, :k] @ sigma[:k, :k] @ V[:, :k].T
```

## The demo

Run it with:

```bash
python3 SVD.py
```

The demo builds an 8 × 8 matrix of random integers between 10 and 59 (seed 7), decomposes it, and prints `U`, `Σ`, `Vᵀ`, the original matrix, and the rebuilt `U @ Σ @ Vᵀ`. The rebuilt matrix matches the original.

The singular values are:

```
294.73   67.37   46.30   40.15   34.79   21.95   10.12   7.80
```

The first singular value is far larger than the rest because every entry of the matrix is positive (10–59), so the matrix is dominated by one "average" direction. The first column of `V` reflects this: all its entries are about 0.33–0.42.

## Checked against NumPy

On the demo matrix:

| Check | Result |
|---|---|
| Singular values vs `np.linalg.svd` | identical |
| Max error of `U @ Σ @ Vᵀ` vs `A` | ~1e-13 |
| `UᵀU = I` and `VᵀV = I` | yes, to ~1e-14 |

Individual singular vectors can differ from NumPy's by a sign. Both are correct: flipping the sign of `vᵢ` also flips `uᵢ`, and the product stays the same.

## Things to know

- **Square, full-rank matrices only, for now.** The method works as written when *A* is square and invertible, as in the demo. Other cases:
  - **Rank-deficient** (some σᵢ = 0): `A·vᵢ / σᵢ` divides by zero and that column of `U` becomes `nan`.
  - **Tall** (*m* > *n*): `U` is *m* × *m* but only the first *n* columns are filled; the rest stay zero. `U[:, :n] @ Σ @ Vᵀ` still rebuilds *A*.
  - **Wide** (*m* < *n*): raises an `IndexError`, because the loop runs over *n* columns of an *m*-column `U`.
- **`__compute_U` reads the global `A`.** It uses `A.shape[0]` instead of `self.A.shape[0]`, so the class only works inside the script's own `__main__` block. Importing it from another file raises `NameError: name 'A' is not defined`.
- **`np.linalg.eigh` suits the Gram matrix better.** `eig` is for general matrices and can return complex numbers with zero imaginary parts; `eigh` is built for symmetric matrices, always returns real values, and is faster.
- **Squaring loses precision.** Forming *AᵀA* squares the condition number, so small singular values are less accurate than with `np.linalg.svd`, which works on *A* directly. That's fine for learning, but use the library routine in practice.
