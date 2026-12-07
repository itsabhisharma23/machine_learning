# Singular Value Decomposition (SVD) from Scratch

This folder has two NumPy implementations of SVD:

| File | Class | What it does |
|---|---|---|
| [SVD.py](SVD.py) | `SVD` | Full, exact SVD built from the eigen-decomposition of `AᵀA`, without calling `np.linalg.svd` |
| [rSVD.py](rSVD.py) | `randomizedSVD` | **Randomized** SVD: a fast approximation of only the top *k* singular values and vectors |

## What SVD does

Any real matrix *A* (*m* × *n*) can be written as the product of three simpler matrices:

$$A = U \, \Sigma \, V^T$$

| Part | Shape | Meaning |
|---|---|---|
| `V` | *n* × *n* | Its columns (the **right singular vectors**) are orthonormal directions in the input space |
| `Σ` | *m* × *n* | Diagonal matrix of **singular values** σ₁ ≥ σ₂ ≥ … ≥ 0: how much *A* stretches each direction |
| `U` | *m* × *m* | Its columns (the **left singular vectors**) are orthonormal directions in the output space |

Read from right to left, every matrix does the same three things: **rotate** (`Vᵀ`), **stretch** along the axes (`Σ`), then **rotate** again (`U`).

SVD is behind PCA, low-rank approximation and image compression, the pseudo-inverse and least squares, recommender systems, and latent semantic analysis.

---

# Part 1: Exact SVD ([SVD.py](SVD.py))

## How the code works

### Step 1: Build the Gram matrix

```python
return self.A.T @ self.A
```

*AᵀA* is an *n* × *n* matrix that is symmetric and positive semi-definite, so its eigenvalues are real and never negative. Substituting the SVD shows why it is useful:

$$A^T A = V \, \Sigma^T U^T U \, \Sigma \, V^T = V \, (\Sigma^T \Sigma) \, V^T$$

So the eigenvectors of *AᵀA* are the columns of `V`, and its eigenvalues are the **squared** singular values.

### Step 2: Get `V` and `Σ` from the eigen-decomposition

```python
eigenvalues, eigenvectors = np.linalg.eigh(gram)
idx_sorted = np.argsort(eigenvalues)[::-1]
singular_values = np.sqrt(np.clip(eigenvalues[idx_sorted], 0, None))
V = eigenvectors[:, idx_sorted]

m, n = self.A.shape
k = min(m, n)
sigma = np.zeros((m, n))
sigma[:k, :k] = np.diag(singular_values[:k])
```

- **`eigh`, not `eig`.** `eigh` is built for symmetric matrices, so it always returns real values and is faster. (`eigh` must only be used on symmetric matrices: it reads only the lower triangle and assumes the rest mirrors it.)
- Eigenvalues are sorted largest first, and the eigenvector columns are reordered to match, so σ₁ is always the biggest.
- `np.clip(..., 0, None)` guards against tiny negative eigenvalues (like `-1e-15`) caused by floating-point error before taking the square root.
- **`Σ` is *m* × *n*.** A matrix has at most `min(m, n)` non-zero singular values, so only that many go on the diagonal and the rest of `Σ` stays zero. This shape makes `U @ Σ @ Vᵀ` line up for square, tall and wide matrices.

### Step 3: Get `U` from `A`, `V` and `Σ`

```python
U = np.zeros((m, m))
for i in range(min(sigma.shape)):
    U[:, i] = (self.A @ V[:, i]) / sigma[i, i]
```

Multiplying *A = UΣVᵀ* on the right by *V* gives *AV = UΣ*, so column by column:

$$A \, v_i = \sigma_i \, u_i \quad\Rightarrow\quad u_i = \frac{A \, v_i}{\sigma_i}$$

Computing `U` this way, instead of from a separate eigen-decomposition of *AAᵀ*, keeps the sign of each `uᵢ` consistent with its `vᵢ`, so *UΣVᵀ* rebuilds *A* exactly.

### `apply`

Returns `U`, `Σ` and `V`. Note it returns **`V`, not `Vᵀ`** (unlike `np.linalg.svd`, which returns `Vt`), so rebuild the matrix with `U @ sigma @ V.T`.

## Usage

```python
import numpy as np
from SVD import SVD

A = np.random.rand(4, 16)

U, sigma, V = SVD(A).apply()             # U: 4×4, sigma: 4×16, V: 16×16

print(np.diag(sigma))                    # singular values, largest first
print(np.allclose(U @ sigma @ V.T, A))   # True
```

## The demo

```bash
python3 SVD.py
```

The demo builds a 4 × 16 matrix of random integers between 10 and 59 (seed 7), decomposes it, and prints `U`, `Σ`, `Vᵀ`, the original matrix, and the rebuilt `U @ Σ @ Vᵀ`, which matches the original. The singular values are:

```
294.19   69.98   57.76   47.29
```

The first singular value is far larger than the rest because every entry is positive, so the matrix is dominated by one "average" direction.

## Checked against NumPy

| Check | 4 × 16 demo | 8 × 8 matrix |
|---|---|---|
| Singular values vs `np.linalg.svd` | identical | identical |
| Max error of `U @ Σ @ Vᵀ` vs `A` | ~6e-14 | ~5e-14 |
| `UᵀU = I` and `VᵀV = I` | yes | yes |

Individual singular vectors can differ from NumPy's by a sign. Both are correct: flipping the sign of `vᵢ` also flips `uᵢ`, and the product stays the same.

## Things to know

- **Zero singular values.** If *A* is rank-deficient (some σᵢ = 0), `A·vᵢ / σᵢ` divides by zero and that column of `U` becomes `nan`.
- **Tall matrices** (*m* > *n*): only the first *n* columns of `U` are filled; the rest stay zero, so `U` isn't fully orthonormal. `U @ Σ @ Vᵀ` still rebuilds *A* because those columns are multiplied by zero rows of `Σ`.
- **Squaring loses precision.** The eigenvalues of `AᵀA` are σ², so forming it squares the condition number. Small singular values can be lost completely. For example, for `A = [[1, 1], [1e-8, 0], [0, 1e-8]]` the true σ₂ is `1e-8`, but `AᵀA` rounds to `[[1, 1], [1, 1]]` in float64 and this method returns σ₂ = 0. `np.linalg.svd` works on *A* directly (bidiagonalization plus an iterative solver) and gets it right. This approach is great for learning; use the library routine when small singular values matter (rank, pseudo-inverse, least squares).

---

# Part 2: Randomized SVD ([rSVD.py](rSVD.py))

## Why randomized SVD

A full SVD of an *m* × *n* matrix costs about *O(mn · min(m, n))*. For large matrices (say 100,000 × 10,000) that's far too slow, and often you only need the top *k* singular values anyway, as in PCA, compression or recommendations.

Randomized SVD (Halko, Martinsson & Tropp, 2011) finds the top *k* in about *O(mnk)*. The idea: **find a small subspace that captures most of *A*'s range, then do an exact SVD inside that small subspace.**

## How the code works

### Step 1: Sample the range of *A* with random vectors

```python
p = 10                                    # oversampling
target_dim = min(self.rank + p, n)
Omega = rng.standard_normal((n, target_dim))
Y = self.A @ Omega                        # m × (k + p)
```

Multiplying *A* by a random vector gives a random combination of its columns. That combination is pulled mostly toward the directions with the largest singular values, because *A* stretches those the most. With *k + p* random vectors, the columns of `Y` span (almost) the same space as the top *k* left singular vectors.

- **`Omega` must be Gaussian.** The method's accuracy guarantees assume random directions spread evenly in every direction. Positive random integers would all point roughly the same way, so the columns of `Y` would overlap and lose information.
- **Oversampling `p`.** Using a few extra vectors beyond *k* (5–10 is typical) makes it much more likely the subspace captures all of the top *k* directions.

### Step 2: Orthonormalize with QR

```python
Q, _ = np.linalg.qr(Y)                    # m × (k + p), orthonormal columns
```

`Q` has the same column space as `Y`, but its columns are orthonormal. Now *A ≈ QQᵀA*: projecting *A* onto that subspace keeps almost all of it.

### Step 3: Exact SVD of a small matrix

```python
B = Q.T @ self.A                          # (k + p) × n, small
U_tilde, sigma, Vt = np.linalg.svd(B, full_matrices=False)
U = Q @ U_tilde                           # back to m rows
```

Since *A ≈ Q B* and *B = Ũ Σ Vᵀ*:

$$A \approx Q \, \tilde{U} \, \Sigma \, V^T = U \, \Sigma \, V^T$$

`B` has only *k + p* rows, so its SVD is cheap. `U = Q Ũ` lifts its left singular vectors back to the original *m*-dimensional space. `Σ` and `Vᵀ` need no change.

### Step 4: Keep the top *k*

```python
return U[:, :self.rank], sigma[:self.rank], Vt[:self.rank, :]
```

The extra *p* components were only there to improve accuracy, so they are dropped. Unlike `SVD.py`, this returns **`Vt`** (like NumPy) and `sigma` as a **1-D array**, so rebuild with `U @ np.diag(sigma) @ Vt`.

## Usage

```python
import numpy as np
from rSVD import randomizedSVD

A = np.random.standard_normal((500, 300))

U, sigma, Vt = randomizedSVD(A, rank=10).apply()   # U: 500×10, sigma: (10,), Vt: 10×300
A_10 = U @ np.diag(sigma) @ Vt                     # rank-10 approximation of A
```

## The demo

```bash
python3 rSVD.py
```

The demo runs `randomizedSVD(A, 5)` on an 8 × 8 integer matrix and prints its `U`, `sigma` and `Vt` next to the first 5 components from `np.linalg.svd`. The two match exactly, up to the sign of each vector.

**The match is exact here only because the matrix is tiny.** With `rank = 5` and `p = 10`, `target_dim = min(15, 8) = 8 = n`, so `Omega` covers every direction and the "randomized" SVD becomes an exact one. To see the approximation at work, use a matrix much larger than `rank + p`.

## Accuracy on larger matrices

Rank-10 approximations of 500 × 300 matrices, compared with the best possible rank-10 approximation from `np.linalg.svd`:

| Matrix | Top singular values | Error ratio (rSVD / exact) |
|---|---|---|
| Singular values decay quickly (σᵢ = 100·e^(−i/5)) | within 1.2% of exact | **1.05** |
| Pure Gaussian noise (flat spectrum) | 32.5, 31.6, 31.1 vs exact 39.0, 38.7, 38.5 | 1.02 |

The error ratio is ‖A − A_rSVD‖ / ‖A − A_exact‖; 1.0 is optimal.

- **When singular values decay quickly**, as in most real data (images, text, ratings), rSVD finds the right vectors and values almost exactly.
- **When the spectrum is flat**, as with noise, the rank-10 approximation's error is still nearly optimal, but the individual singular values are noticeably underestimated. No small subspace really dominates, so the random samples can't single out the top directions.

## Things to know

- **Power iterations** fix slow decay. Replacing `Y = A @ Omega` with a few rounds of `Y = A @ (A.T @ Y)`, with a QR step between rounds to keep the numbers stable, raises the singular values to a higher power and makes the top directions stand out. One or two rounds usually help a lot. scikit-learn's `randomized_svd` does this by default.
- **Results depend on the random seed.** `apply` fixes `seed=7`, so runs are repeatable; a different seed gives slightly different approximations.
- **Signs are arbitrary**, as with any SVD.
- **`A.shape` on line 23 reads the global `A`.** It should be `self.A.shape`. As written, the class only works inside the script's own `__main__` block; importing it from another file raises `NameError: name 'A' is not defined`.
- In practice, use `sklearn.utils.extmath.randomized_svd`, or `TruncatedSVD` / `PCA(svd_solver="randomized")`.
