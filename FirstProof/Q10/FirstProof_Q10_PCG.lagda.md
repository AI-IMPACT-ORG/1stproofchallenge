<!--
Proposal for an answer for Q10 of the 1stproof challenge
Copyright (C) 2026 AI.IMPACT GmbH
SPDX-License-Identifier: GPL-3.0-only
-->

% First Proof Q10 — PCG for RKHS-constrained CP mode update

```agda
{-# OPTIONS --safe #-}
module FirstProof.Q10.FirstProof_Q10_PCG where

import FirstProof.Q10.Q10 as Q10

Q10-Assumptions : Set1
Q10-Assumptions = Q10.Assumptions

Q10-Claim : Q10.Assumptions → Set1
Q10-Claim = Q10.Claim

Q10-Outcome : Q10.Assumptions → Set1
Q10-Outcome = Q10.Q10Outcome

q10-solve : (A : Q10.Assumptions) → Q10.Claim A
q10-solve = Q10.solve

q10-answer : (A : Q10.Assumptions) → Q10.Q10Outcome A
q10-answer = Q10.answer

q10-main-theorem : (A : Q10.Assumptions) → Q10.Q10Theorem A
q10-main-theorem = Q10.q10MainTheorem

-- Write-up coherence hooks: these definitions are the code-backed anchors for
-- the cost equations stated in the prose below.

writeup-matVecCostClosedForm = Q10.matVecCostClosedForm
writeup-iterationCostNoNClosedForm = Q10.iterationCostNoNClosedForm
writeup-iterationCostNoN≡iterationCost = Q10.iterationCostNoN≡iterationCost
writeup-totalCostNoN≡totalCost = Q10.totalCostNoN≡totalCost

writeup-blockKPreconditionerCost = Q10.BlockKPreconditionerCost
writeup-blockKPreconditionerSetupCost = Q10.BlockKPreconditionerSetupCost
writeup-kronFactoredPreconditionerCost = Q10.KronFactoredPreconditionerCost
writeup-kronFactoredPreconditionerSetupCost = Q10.KronFactoredPreconditionerSetupCost
```

## Built-in Agda isolation for Q10

`Q10` and `Q10PCGCore` depend on a local
`Q10BuiltinPrelude` module implemented directly from
`Agda.Builtin.*` (Nat/Bool/Equality/Sigma/Unit plus local order/arithmetic lemmas),
with no external library dependency.

## Original Q10 system

We solve for `vec(W)` in

`[(Z ⊗ K)^T S S^T (Z ⊗ K) + λ (I_r ⊗ K)] vec(W) = (I_r ⊗ K) vec(B)`

with `n, r < q << N`, and we avoid any `O(N)` computation.

### SPD precondition for PCG (what we assume in practice)

PCG requires a symmetric positive definite (SPD) operator and an SPD preconditioner.
For Q10’s operator this holds under a standard numerical assumption:

- `K` is SPD on the `n` sampled points (e.g. strictly PD kernel + distinct points, or add a small “jitter” `η I`).
- `λ > 0`.

Then `(Z ⊗ K)^T S S^T (Z ⊗ K)` is symmetric positive semidefinite, and `λ (I_r ⊗ K)` is SPD, hence their sum is SPD.

## Matrix-vector product strategy (no `O(N)`)

For an iterate `X` (reshaped from `vec(W)`), the operator application is decomposed as:

1. `U := KX` (first kernel lift).
2. For each observed pair `(i_t, m_t)` from `S`, compute `y_t := <U[i_t,:], Z[m_t,:]>`.
3. Scatter by observed row: `G[i,:] += 1_{i_t=i} * y_t * Z[m_t,:]`.
4. Return `A(X) = K G + λ U`.

This is the normal-equation action
`((Z ⊗ K)^T S S^T (Z ⊗ K) + λ (I_r ⊗ K)) vec(X)` in matrix form.

Algebraically (with `P := S S^T`):

1. `vec(K X Z^T) = (Z ⊗ K) vec(X)` (Kronecker/vec identity; see Van Loan, 2000).
2. `P vec(K X Z^T) = vec(Y)` where `Y` is the masked matrix keeping only observed entries.
3. `(Z ⊗ K)^T vec(Y) = vec(K (Y Z))`.
4. `(I_r ⊗ K) vec(X) = vec(K X)`.

Hence
`A vec(X) = vec(K (Y Z) + λ K X)`, which is exactly
`U := KX`, `Y := P(U Z^T)`, `G := Y Z`, `A(X) = K G + λ U`.
The gather-dot-scatter loop is the sparse execution of `Y := P(U Z^T)` and `G := Y Z`.

In the Agda model this is the executable operator `concreteAexec` in
`FirstProof/Q10/Q10.agda`.

In Agda, `concreteAexec` is definitionally `q10NormalOperator`
(`Q10.concreteAexecKroneckerSelectionView` is `refl`).
The nontrivial “Kronecker/vec vs gather-dot-scatter” equivalence is validated by the independent
NumPy reference in `FirstProof/Q10/q10_operator_sanity.py`.

### Observation data layout

Execution uses an observed-entry array of length `q`:
`obs[t] = (i_t, m_t, value_t)`.

1. `i_t` is the mode-`k` row index.
2. `m_t` is the flattened index for the remaining modes.
3. In Q10, `S` is a selection (so `(i_t,m_t)` are unique). The implementation and sanity checks also allow duplicates, interpreting `S S^T` as an observation-count diagonal.

Matvec arithmetic envelope (no `N`) is

`MatVecCost = 2 * n^2 * r + 2 * q * r`.

With one Jacobi preconditioner apply per PCG iteration, the step envelope is

`IterationCostNoN = 2 * n^2 * r + 2 * q * r + n * r`.

and total envelope at budget `k` is

`TotalCostNoN = IterationCostNoN * k`.

Both are explicit in
`FirstProof/Q10/Q10.agda` as
`IterationCostNoN` and `TotalCostNoN`.

### On-demand Khatri-Rao rows (no `M × r` materialization)

`Q10` models `Z` as a row oracle (`khatriRaoProduct : Matrix M r`), not as a required dense table.
In practice, each row can be generated on demand from factor rows:

`Z[m_t,:] = A_1[j_1,:] ⊙ ... ⊙ A_{k-1}[j_{k-1},:] ⊙ A_{k+1}[j_{k+1},:] ⊙ ... ⊙ A_d[j_d,:]`.

So the observation loop is:

1. `O(q r)` if `Z[m_t,:]` is already cached/materialized.
2. `O(q (d-1) r)` if rows are generated on demand.

This is the standard way Khatri–Rao structure is exploited in CP/MTTKRP computations; see Kolda–Bader (2009).

## RHS assembly (no `O(N)`)

`Q10.OperatorInstance` no longer takes an arbitrary RHS as input.
It carries observed values and defines
`rhs = (I_r ⊗ K) vec(B)` using sparse assembly:

1. Scatter observed entries into `B` by
   `B[i_t,:] += T_t * Z[m_t,:]`.
2. Apply one kernel lift `K` to obtain RHS.

This path is modeled by `Q10.rhsScatterContribution` and `Q10.rhsFromObserved`.
Its no-`N` cost witness is exported as `Q10.q10RhsAssemblyNoN`.

## Literature boundary (explicit assumptions)

The only external mathematical inputs are carried by
`Q10.JacobiLiteratureFacts`, plus explicit witnesses in `Q10.Assumptions`:

1. `operatorSPD` + `operatorSPDWitness`: assembled linear operator SPD.
2. `gershgorinEnvelope`: concrete `Q10.JacobiGershgorinEnvelope` data (entrywise bounds on `K` and `Z`, plus induced entrywise `Aexec` envelope).
3. Executable Jacobi preconditioner is now constructed in-file from 2 via
   `Q10.jacobiPreconditionerModelFromEnvelope` (no extra model input).
4. `preconditionerSPD` + `preconditionerSPDWitness`: SPD of that derived preconditioner.
5. `jacobiResidualDynamicsTheorem`: under 1 and 4, residual dynamics satisfy the PCG core contract.

These are wired directly into `Q10.Assumptions` and used to derive all downstream claims.

The envelope in (2) is no longer a placeholder proposition: `Q10` derives an explicit bound theorem
(`Q10.gershgorinAexecBound`) from matrix-entry bounds (`Q10.rowDotBound`,
`Q10.scatterContributionBound`, `Q10.kernelContributionBound`, `Q10.concreteAexecBound`).

The Jacobi conditioning bound is now derived internally from the same envelope path:
`Q10.kappaFromGershgorinEnvelopeBound` feeds `Q10.kappaJacobiBound`.

The derived preconditioner uses a diagonal surrogate
(`Q10.jacobiDiagonalSurrogate`) and an executable pointwise solver
(`Q10.jacobiPointwiseSolve`, implemented as bounded integer division by
`1 + diagonalSurrogate` via `Q10.divBySucc`), yielding `Q10.jacobiDiagonalApply`.

This tightening comes with an in-file quality contract:
`Q10.jacobiPointwiseQuality` (positive denominator and nonexpansive action),
lifted to matrix entries by `Q10.jacobiDiagonalApplyNonexpansive` and
exported at the theorem surface as `Q10.q10JacobiPointwiseNonexpansive`.

### Practical note

The in-file certified preconditioner is diagonal-Jacobi style because it is small-core executable and easy to certify.
For practical PCG runs on the real-valued Q10 system, see the dedicated section **Preconditioners (practical choices)** below.

## Formal conclusion (what is proved here)

For any `A : Q10.Assumptions`, `Q10.answer A` provides:

1. Convergence contract at budget `IterationBudgetCap = κ_eff * r + n`.
2. Jacobi conditioning bound `κ_eff ≤ jacobiKappaBound`.
3. Per-iteration no-`N` complexity bound.
4. RHS assembly no-`N` complexity bound.
5. One-time preconditioner setup bound.
6. Total no-`N` complexity bound at the chosen budget.
7. Target residual reached at the budget.

A richer proof object is `Q10.solve A : Q10.Claim A`, which additionally exposes executable operator correctness and refinement witnesses used in the derivation.

### Classical PCG rate (reference point)

Standard PCG theory gives (for SPD `A`, SPD `M`):

`||e_k||_A ≤ 2 ((sqrt(κ)-1)/(sqrt(κ)+1))^k ||e_0||_A`, with `κ = κ(M^{-1}A)`,
so `k = O(sqrt(κ) log(1/ε))`.

`Q10`'s `IterationBudgetCap = κ_eff * r + n` should be read as a conservative certified budget contract in this formalization, not as the sharp asymptotic PCG rate.

## PCG method (algorithmic core)

Given an SPD operator `A` and an SPD preconditioner `M`, preconditioned conjugate gradients iterates
`x_k ∈ R^{n×r}` (reshaped from `vec(W)`) using only:

- a matvec oracle `X ↦ A(X)` (matrix-free),
- a preconditioner “solve” oracle `R ↦ M^{-1}(R)`,
- Frobenius inner products `<X,Y> = trace(X^T Y)` (equivalently dot products in `R^{nr}`).

A standard stopping rule is relative residual:

`||r_k||_F ≤ τ ||b||_F` for a target tolerance `τ` (e.g. `1e-6`).

For derivations, stability considerations, and practical stopping criteria, see e.g. Shewchuk (1994), Greenbaum (1997), Saad (2003).

```text
function pcg(A_matvec, M_solve, b, x0, τ, kmax):
    x = x0
    r = b - A_matvec(x)
    z = M_solve(r)
    p = z
    rz = ⟨r, z⟩
    bnorm = ||b||_F
    for k in 0..kmax-1:
        if ||r||_F ≤ τ * bnorm:
            break
        Ap = A_matvec(p)
        alpha = rz / ⟨p, Ap⟩
        x = x + alpha * p
        r = r - alpha * Ap
        z = M_solve(r)
        rz_new = ⟨r, z⟩
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x
```

This is the “real” algorithm that the Agda development above models abstractly.

## Pseudocode (implementation view)

```text
function matvec(X):
    U = K @ X
    G = zeros(n, r)
    for t in 1..q:
        (i, m, val?) = obs[t]        # val not used in matvec, used in RHS build
        z = rowZ(m)                  # from cache or on-demand Khatri-Rao row
        y = dot(U[i, :], z)
        G[i, :] += y * z
    return K @ G + λ * U

function rhs_from_observed():
    B = zeros(n, r)
    for t in 1..q:
        (i, m, val) = obs[t]
        z = rowZ(m)
        B[i, :] += val * z
    return K @ B

function apply_blockK_precond(R):
    # setup once: Cholesky K = L L^T
    # apply: solve K X = R by triangular solves (columnwise)
    return solve_cholesky(L, R)

function M_solve(R):
    return apply_blockK_precond(R)     # recommended in practice
    # return apply_jacobi_diagonal(R)  # certified diagonal surrogate (see Q10.agda)

function solve_W():
    b = rhs_from_observed()
    x0 = zeros(n, r)
    return pcg(matvec, M_solve, b, x0, τ, kmax)
```

## Preconditioners (practical choices)

The Agda development in this repo certifies a Jacobi-style diagonal surrogate because it is lightweight and executable in a minimal core.
For actually running PCG on the real-valued system, the most natural preconditioners exploit the kernel block structure.

### Recommended: block-`K` preconditioner

Take

`M = I_r ⊗ K`  (or `M = λ I_r ⊗ K`).

Then applying `M^{-1}` amounts to `r` independent solves with `K`:

`M^{-1}(R) = [ K^{-1} R[:,1] , … , K^{-1} R[:,r] ]`.

If `K` is dense SPD, a realistic implementation is:

- setup once: Cholesky `K = L L^T` in `O(n^3)`,
- apply per PCG iteration: forward/back substitution for each column in `O(n^2 r)`.

This preconditioner is natural because it “whitens” the RKHS coupling: in the `K`-inner-product geometry the regularization term becomes close to an identity, and the remaining sampled normal term is typically better scaled.

### Stronger (optional): Kronecker-factored preconditioner

If you can afford an `r×r` Gram build, a common upgrade is

`M = (G + λ I_r) ⊗ K`, where `G ≈ Z^T D Z` and `D` is the diagonal observation-count matrix induced by `S S^T`.

You can form `G` without materializing `Z` as `M×r`:

`G = Σ_{t=1..q} z_t z_t^T` with `z_t = Z[m_t,:]` (or with weights if duplicates are present),
in `O(q r^2)` time and `O(r^2)` memory.

Then

`((G+λI_r) ⊗ K)^{-1}` apply is:

- solve `K` in `O(n^2 r)` (as above),
- apply the small `r×r` solve on the right in `O(n r^2)` (after a one-time `O(r^3)` factorization).

This is closer to spectral equivalence for the full normal operator and often reduces PCG iterations substantially.

## Complexity (end-to-end, with tolerance)

Let `k` be the number of PCG iterations to reach residual tolerance `τ`.
With the matrix-free operator and observed-entry representation:

- one `A_matvec` costs `O(n^2 r + q r)` if `Z[m,:]` access is `O(r)` (cached/materialized),
- or `O(n^2 r + q(d-1)r)` if `Z[m,:]` is generated on demand from `d-1` factor rows.

Preconditioner costs:

- Jacobi-diagonal apply: `O(n r)` once the diagonal surrogate is available.
- block-`K` apply: `O(n^2 r)` per iteration after one `O(n^3)` setup.
- Kronecker-factored apply: `O(n^2 r + n r^2)` per iteration after `O(n^3 + q r^2 + r^3)` setup.

The corresponding cost envelopes are also named in Agda as:
`Q10.BlockKPreconditionerCost`, `Q10.BlockKPreconditionerSetupCost`,
`Q10.KronFactoredPreconditionerCost`, `Q10.KronFactoredPreconditionerSetupCost`.

Classical PCG theory yields

`k = O( sqrt(κ(M^{-1}A)) * log(1/τ) )`,

so a realistic end-to-end envelope for the recommended block-`K` preconditioner is:

`O( (n^2 r + q r) * sqrt(κ(M^{-1}A)) * log(1/τ) + n^3 )`,

with no dependence on `N` and no need to materialize `S`, `S S^T`, `Z`, or the `nr×nr` normal matrix.

## Numerical sanity script

To run the full coupled Agda+Python check in one command:

```bash
make q10-sanity
```

For a direct dense-vs-sparse check on small random instances, run:

```bash
python3 FirstProof/Q10/q10_operator_sanity.py \
  --trials 10 --n 4 --M 7 --r 3 --q 9 \
  --tol-abs 1e-9 --tol-rel 1e-9
```

This checks both:

1. Explicit dense Kronecker/selection operator action vs gather-dot-scatter matvec.
2. Dense RHS assembly (`K(TZ)`) vs sparse observed-entry RHS assembly.

The Kronecker reference path applies the operator as chained matvecs
`(Z⊗K)^T diag(counts) (Z⊗K) vec(X) + λ vec(KX)` and does not materialize
either the diagonal projector matrix or the full normal matrix.

Useful options:

1. `--allow-duplicates` to include repeated observed `(i,m)` pairs.
2. `--other-modes 3,4,2` to generate Khatri-Rao rows on demand from factor matrices.
3. `--cache-z-rows` to memoize generated rows.

To also validate an actual PCG solve against a dense `nr×nr` reference on tiny instances:

```bash
python3 FirstProof/Q10/q10_operator_sanity.py \
  --check-pcg-solve --pcg-precond blockK --pcg-tol 1e-8 --pcg-maxit 200 \
  --trials 5 --n 4 --M 7 --r 3 --q 9 \
  --tol-abs 1e-7 --tol-rel 1e-7
```

## Concrete instantiation path

`Q10.JacobiInstance` packages:

1. dimensions,
2. concrete operator instance,
3. explicit `JacobiLiteratureFacts` witness (including Gershgorin envelope).

Then:

- `Q10.solveJacobiInstance` yields the full certified claim.
- `Q10.answerJacobiInstance` yields the compact theorem outcome.

## References (standard)

1. M. R. Hestenes, E. Stiefel. Methods of Conjugate Gradients for Solving Linear Systems (1952).
2. A. Greenbaum. Iterative Methods for Solving Linear Systems (SIAM, 1997).
3. Y. Saad. Iterative Methods for Sparse Linear Systems, 2nd ed. (SIAM, 2003).
4. R. S. Varga. Matrix Iterative Analysis, 2nd ed. (Springer, 2000).
5. O. Axelsson. Iterative Solution Methods (Cambridge, 1994).
6. J. R. Shewchuk. An Introduction to the Conjugate Gradient Method Without the Agonizing Pain (1994).
7. P. Van Loan. The ubiquitous Kronecker product. Journal of Computational and Applied Mathematics (2000).
8. T. G. Kolda, B. W. Bader. Tensor Decompositions and Applications. SIAM Review (2009).
