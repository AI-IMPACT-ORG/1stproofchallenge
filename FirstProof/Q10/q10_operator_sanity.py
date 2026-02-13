#!/usr/bin/env python3
# Proposal for an answer for Q10 of the 1stproof challenge
# Copyright (C) 2026 AI.IMPACT GmbH
# SPDX-License-Identifier: GPL-3.0-only

"""
Q10 numerical sanity checker.

This script validates the Q10 operator/RHS implementation logic on small random
instances via multiple independent reference paths.

Agda mapping (see `FirstProof/Q10/Q10.agda`):
- `gather_dot_scatter_apply` matches the executable normal operator
  `q10NormalOperator` / `concreteAexec` (U := KX, scatterContribution from obs).
- `dense_masked_operator_apply` matches the same operator in dense masked form
  A(X) = K( (D ⊙ (KX Z^T)) Z ) + λ KX.
- `explicit_operator_apply_kron` matches the Kronecker/selection form
  (Z⊗K)^T diag(counts) (Z⊗K) vec(X) + λ (I_r⊗K) vec(X), without building the full normal matrix.

Checks:
1) Operator (primary):
   sparse gather-dot-scatter
   vs dense masked-matrix form
   A(X) = K( (D ⊙ (KX Z^T)) Z ) + lambda KX.
2) Operator (secondary, optional):
   dense masked-matrix form
   vs explicit Kronecker/selection form
   A = (Z ⊗ K)^T P (Z ⊗ K) + lambda (I_r ⊗ K), P = S S^T.
3) RHS:
   sparse observed-entry assembly vs dense T-matrix assembly
   rhs = K(TZ).

It also supports on-demand Khatri-Rao row generation from per-mode factors,
so Z does not need to be conceptually stored as M x r.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


def fro_inner(a: np.ndarray, b: np.ndarray) -> float:
    """Frobenius inner product <a,b> = trace(a^T b) = vec(a)^T vec(b)."""
    return float(np.vdot(a, b))


def fro_norm(a: np.ndarray) -> float:
    return float(np.linalg.norm(a))


def solve_cholesky(l_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve (L L^T) x = rhs given lower-triangular L (Cholesky factor)."""
    y = np.linalg.solve(l_mat, rhs)
    return np.linalg.solve(l_mat.T, y)


def vec_f(x: np.ndarray) -> np.ndarray:
    """Column-major vec, matching Q10 convention."""
    return x.reshape(-1, order="F")


def mat_f(v: np.ndarray, n: int, r: int) -> np.ndarray:
    """Inverse of vec_f to n x r."""
    return v.reshape((n, r), order="F")


def rel_fro_err(ref: np.ndarray, got: np.ndarray) -> float:
    """Relative Frobenius error with a stable denominator."""
    num = np.linalg.norm(ref - got)
    den = max(1.0, float(np.linalg.norm(ref)))
    return float(num / den)


def max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def parse_other_modes(text: str) -> list[int]:
    if not text:
        return []
    vals = [int(p.strip()) for p in text.split(",") if p.strip()]
    if any(v <= 0 for v in vals):
        raise ValueError("--other-modes must contain positive integers")
    return vals


def prod(xs: Sequence[int]) -> int:
    out = 1
    for x in xs:
        out *= x
    return out


def unflatten_index(idx: int, dims: Sequence[int]) -> list[int]:
    if idx < 0:
        raise ValueError("Negative index in unflatten_index")
    coords: list[int] = []
    rem = idx
    for d in dims:
        coords.append(rem % d)
        rem //= d
    if rem != 0:
        raise ValueError("Flattened index out of range for provided dimensions")
    return coords


@dataclass
class Obs:
    i: np.ndarray  # shape (q,), in [0, n)
    m: np.ndarray  # shape (q,), in [0, M)
    val: np.ndarray  # shape (q,)

    @property
    def q(self) -> int:
        return int(self.i.shape[0])


def validate_obs(obs: Obs, n: int, m_cols: int) -> None:
    if obs.i.ndim != 1 or obs.m.ndim != 1 or obs.val.ndim != 1:
        raise ValueError("Obs arrays must be 1-D")
    if not (obs.i.shape[0] == obs.m.shape[0] == obs.val.shape[0]):
        raise ValueError("Obs arrays must have same length")
    if obs.q == 0:
        raise ValueError("Obs must be non-empty")
    if np.min(obs.i) < 0 or np.max(obs.i) >= n:
        raise ValueError("Obs.i out of bounds")
    if np.min(obs.m) < 0 or np.max(obs.m) >= m_cols:
        raise ValueError("Obs.m out of bounds")


def sample_obs(
    rng: np.random.Generator,
    n: int,
    m_cols: int,
    q: int,
    allow_duplicates: bool,
    dtype: np.dtype,
) -> Obs:
    total = n * m_cols
    if allow_duplicates:
        flat = rng.integers(0, total, size=q)
    else:
        if q > total:
            raise ValueError(
                f"q={q} exceeds n*M={total} while duplicates are disabled; "
                "either lower q or pass --allow-duplicates."
            )
        flat = rng.choice(total, size=q, replace=False)
    i = (flat % n).astype(np.int64)
    m = (flat // n).astype(np.int64)
    val = rng.normal(size=flat.shape[0]).astype(dtype)
    obs = Obs(i=i, m=m, val=val)
    validate_obs(obs, n, m_cols)
    return obs


def obs_count_matrix(n: int, m_cols: int, obs: Obs, dtype: np.dtype) -> np.ndarray:
    """D in R^{n x M}, D[i,m] = number of observations of (i,m)."""
    d_mat = np.zeros((n, m_cols), dtype=dtype)
    np.add.at(d_mat, (obs.i, obs.m), 1.0)
    return d_mat


def sampled_mask_counts_vec(n: int, m_cols: int, obs: Obs, dtype: np.dtype) -> np.ndarray:
    """diag(P) as vec(D) in Fortran order."""
    d_mat = obs_count_matrix(n, m_cols, obs, dtype=dtype)
    return d_mat.reshape(-1, order="F")


def row_provider_from_table(z_mat: np.ndarray) -> Callable[[int], np.ndarray]:
    m_cols = z_mat.shape[0]

    def row(m: int) -> np.ndarray:
        if m < 0 or m >= m_cols:
            raise IndexError(f"Z row index out of range: {m}")
        return z_mat[m, :]

    return row


def row_provider_from_factors(
    factors: Sequence[np.ndarray],
    cache_rows: bool,
) -> tuple[Callable[[int], np.ndarray], int]:
    if not factors:
        raise ValueError("factors must be non-empty")
    dims = [f.shape[0] for f in factors]
    r = factors[0].shape[1]
    if any(f.shape[1] != r for f in factors):
        raise ValueError("all factors must have same rank r")
    m_cols = prod(dims)
    cache: dict[int, np.ndarray] = {}

    def row(m: int) -> np.ndarray:
        if m < 0 or m >= m_cols:
            raise IndexError(f"Z row index out of range: {m}")
        if cache_rows and m in cache:
            return cache[m]
        coords = unflatten_index(m, dims)
        z = np.ones((r,), dtype=factors[0].dtype)
        for f, c in zip(factors, coords):
            z *= f[c, :]
        if cache_rows:
            cache[m] = z
        return z

    return row, m_cols


def build_full_z(row_of_m: Callable[[int], np.ndarray], m_cols: int, r: int) -> np.ndarray:
    out = np.zeros((m_cols, r))
    for m in range(m_cols):
        out[m, :] = row_of_m(m)
    return out


def explicit_operator_apply_kron(
    k_mat: np.ndarray,
    z_mat: np.ndarray,
    obs: Obs,
    lam: float,
    x: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    """
    Explicit Kronecker/selection operator action without building A or P:
      out = (Z⊗K)^T diag(counts) (Z⊗K) vec(X) + λ (I_r⊗K) vec(X).
    """
    n, n2 = k_mat.shape
    if n != n2:
        raise ValueError("K must be square")
    m_cols, r = z_mat.shape
    kron_zk = np.kron(z_mat, k_mat)  # shape: (n*M) x (n*r)
    counts = sampled_mask_counts_vec(n, m_cols, obs, dtype=dtype)
    x_vec = vec_f(x)

    # Apply (Z⊗K)^T diag(counts) (Z⊗K) to vec(X) as chained matvecs.
    y = kron_zk @ x_vec
    y_masked = counts * y
    normal_part = kron_zk.T @ y_masked

    # (I_r ⊗ K) vec(X) = vec(KX): same algebra, less allocation.
    lam_t = np.asarray(lam, dtype=dtype)
    reg_part = lam_t * vec_f(k_mat @ x)
    return mat_f(normal_part + reg_part, n, r)


def dense_masked_operator_apply(
    k_mat: np.ndarray,
    z_mat: np.ndarray,
    obs: Obs,
    lam: float,
    x: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    """
    Dense matrix-form operator:
      U = KX
      Y = D ⊙ (U Z^T), D = observation counts matrix
      G = Y Z
      out = K G + lambda U
    """
    n = k_mat.shape[0]
    m_cols = z_mat.shape[0]
    u = k_mat @ x
    yz = u @ z_mat.T
    d_mat = obs_count_matrix(n, m_cols, obs, dtype=dtype)
    y = d_mat * yz
    g = y @ z_mat
    lam_t = np.asarray(lam, dtype=dtype)
    return k_mat @ g + lam_t * u


def gather_dot_scatter_apply(
    k_mat: np.ndarray,
    z_row: Callable[[int], np.ndarray],
    obs: Obs,
    lam: float,
    x: np.ndarray,
) -> np.ndarray:
    """
    Sparse gather-dot-scatter implementation:
      U = KX
      for obs (i_t,m_t): y_t = <U[i_t,:], Z[m_t,:]>, G[i_t,:] += y_t Z[m_t,:]
      out = K G + lambda U
    """
    u = k_mat @ x
    n, r = u.shape
    g = np.zeros((n, r), dtype=u.dtype)
    for t in range(obs.q):
        i_t = int(obs.i[t])
        m_t = int(obs.m[t])
        z = z_row(m_t)
        y_t = np.dot(u[i_t, :], z)
        g[i_t, :] += y_t * z
    lam_t = np.asarray(lam, dtype=u.dtype)
    return k_mat @ g + lam_t * u


def rhs_dense(
    k_mat: np.ndarray,
    z_mat: np.ndarray,
    obs: Obs,
    dtype: np.dtype,
) -> np.ndarray:
    """Dense rhs = K(TZ), with T explicitly assembled as n x M."""
    n = k_mat.shape[0]
    m_cols = z_mat.shape[0]
    t_mat = np.zeros((n, m_cols), dtype=dtype)
    np.add.at(t_mat, (obs.i, obs.m), obs.val)
    return k_mat @ (t_mat @ z_mat)


def rhs_sparse(
    k_mat: np.ndarray,
    z_row: Callable[[int], np.ndarray],
    obs: Obs,
) -> np.ndarray:
    """Sparse rhs build from observed entries, then one kernel lift."""
    n = k_mat.shape[0]
    r = z_row(int(obs.m[0])).shape[0]
    b = np.zeros((n, r), dtype=k_mat.dtype)
    for t in range(obs.q):
        i_t = int(obs.i[t])
        m_t = int(obs.m[t])
        b[i_t, :] += obs.val[t] * z_row(m_t)
    return k_mat @ b


def pcg_solve_matrix(
    a_matvec: Callable[[np.ndarray], np.ndarray],
    m_solve: Callable[[np.ndarray], np.ndarray] | None,
    b: np.ndarray,
    x0: np.ndarray,
    tol_rel: float,
    maxit: int,
) -> tuple[np.ndarray, int, float, bool]:
    """
    Preconditioned CG in matrix form (n x r), using Frobenius inner products.

    Returns (x, iters, rel_residual, converged).
    """
    if tol_rel <= 0.0:
        raise ValueError("tol_rel must be positive")
    if maxit <= 0:
        raise ValueError("maxit must be positive")

    x = x0.copy()
    r = b - a_matvec(x)
    bnorm = max(1.0, fro_norm(b))

    z = m_solve(r) if m_solve is not None else r
    p = z.copy()
    rz = fro_inner(r, z)
    converged = False

    for k in range(maxit):
        if fro_norm(r) <= tol_rel * bnorm:
            converged = True
            return x, k, fro_norm(r) / bnorm, True

        ap = a_matvec(p)
        denom = fro_inner(p, ap)
        if denom == 0.0:
            # Should not happen for SPD A unless p is zero; treat as failure.
            return x, k, fro_norm(r) / bnorm, False

        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * ap

        z = m_solve(r) if m_solve is not None else r
        rz_new = fro_inner(r, z)
        if rz == 0.0:
            return x, k + 1, fro_norm(r) / bnorm, False
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    return x, maxit, fro_norm(r) / bnorm, converged


@dataclass
class TrialResult:
    op_sparse_vs_masked_abs: float
    op_sparse_vs_masked_rel: float
    rhs_sparse_vs_dense_abs: float
    rhs_sparse_vs_dense_rel: float
    op_masked_vs_kron_abs: float | None
    op_masked_vs_kron_rel: float | None
    solve_pcg_vs_dense_abs: float | None
    solve_pcg_vs_dense_rel: float | None
    solve_pcg_iters: int | None
    solve_pcg_relres: float | None
    solve_pcg_converged: bool | None


def trial(
    rng: np.random.Generator,
    n: int,
    m_cols: int,
    r: int,
    q: int,
    lam: float,
    allow_duplicates: bool,
    dtype: np.dtype,
    z_row: Callable[[int], np.ndarray],
    z_full: np.ndarray,
    check_kron: bool,
    check_pcg_solve: bool,
    pcg_precond: str,
    pcg_tol: float,
    pcg_maxit: int,
) -> TrialResult:
    a = rng.normal(size=(n, n)).astype(dtype)
    k_mat = a.T @ a + np.asarray(0.5, dtype=dtype) * np.eye(n, dtype=dtype)  # SPD
    x = rng.normal(size=(n, r)).astype(dtype)
    obs = sample_obs(rng, n, m_cols, q, allow_duplicates, dtype=dtype)

    op_masked = dense_masked_operator_apply(k_mat, z_full, obs, lam, x, dtype=dtype)
    op_sparse = gather_dot_scatter_apply(k_mat, z_row, obs, lam, x)
    rhs_d = rhs_dense(k_mat, z_full, obs, dtype=dtype)
    rhs_s = rhs_sparse(k_mat, z_row, obs)

    op_abs = max_abs_err(op_masked, op_sparse)
    op_rel = rel_fro_err(op_masked, op_sparse)
    rhs_abs = max_abs_err(rhs_d, rhs_s)
    rhs_rel = rel_fro_err(rhs_d, rhs_s)

    k_abs: float | None = None
    k_rel: float | None = None
    if check_kron:
        op_kron = explicit_operator_apply_kron(k_mat, z_full, obs, lam, x, dtype=dtype)
        k_abs = max_abs_err(op_kron, op_masked)
        k_rel = rel_fro_err(op_kron, op_masked)

    solve_abs: float | None = None
    solve_rel: float | None = None
    solve_iters: int | None = None
    solve_relres: float | None = None
    solve_converged: bool | None = None
    if check_pcg_solve:
        if pcg_precond not in ("blockK", "none"):
            raise ValueError("--pcg-precond must be one of: blockK, none")

        # Reference solve on the dense (nr x nr) system.
        kron_zk = np.kron(z_full, k_mat)  # shape: (n*M) x (n*r)
        counts = sampled_mask_counts_vec(n, m_cols, obs, dtype=dtype)
        a_normal = kron_zk.T @ (counts[:, None] * kron_zk)
        a_reg = np.asarray(lam, dtype=dtype) * np.kron(np.eye(r, dtype=dtype), k_mat)
        a_dense = a_normal + a_reg
        w_ref_vec = np.linalg.solve(a_dense, vec_f(rhs_d))
        w_ref = mat_f(w_ref_vec, n, r)

        # PCG solve (matrix-free matvec), with optional block-K preconditioning.
        l_mat = np.linalg.cholesky(k_mat)
        if pcg_precond == "blockK":
            m_solve = lambda rr: solve_cholesky(l_mat, rr)
        else:
            m_solve = None

        a_mv = lambda xx: gather_dot_scatter_apply(k_mat, z_row, obs, lam, xx)
        x0 = np.zeros((n, r), dtype=dtype)
        w_pcg, iters, relres, conv = pcg_solve_matrix(
            a_matvec=a_mv,
            m_solve=m_solve,
            b=rhs_d,
            x0=x0,
            tol_rel=pcg_tol,
            maxit=pcg_maxit,
        )

        solve_abs = max_abs_err(w_ref, w_pcg)
        solve_rel = rel_fro_err(w_ref, w_pcg)
        solve_iters = int(iters)
        solve_relres = float(relres)
        solve_converged = bool(conv)

    return TrialResult(
        op_sparse_vs_masked_abs=op_abs,
        op_sparse_vs_masked_rel=op_rel,
        rhs_sparse_vs_dense_abs=rhs_abs,
        rhs_sparse_vs_dense_rel=rhs_rel,
        op_masked_vs_kron_abs=k_abs,
        op_masked_vs_kron_rel=k_rel,
        solve_pcg_vs_dense_abs=solve_abs,
        solve_pcg_vs_dense_rel=solve_rel,
        solve_pcg_iters=solve_iters,
        solve_pcg_relres=solve_relres,
        solve_pcg_converged=solve_converged,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Q10 operator/RHS numerical sanity check")
    ap.add_argument("--n", type=int, default=4, help="mode-k size n")
    ap.add_argument("--M", type=int, default=7, help="other-modes product M (ignored if --other-modes is set)")
    ap.add_argument("--r", type=int, default=3, help="CP rank r")
    ap.add_argument("--q", type=int, default=9, help="number of observed entries q")
    ap.add_argument("--lam", type=float, default=0.7, help="regularization lambda")
    ap.add_argument("--trials", type=int, default=10, help="number of random trials")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--tol-abs", type=float, default=1e-10, help="absolute max-error tolerance")
    ap.add_argument("--tol-rel", type=float, default=1e-10, help="relative Frobenius-error tolerance")
    ap.add_argument("--allow-duplicates", action="store_true", help="allow duplicate observed (i,m) pairs")
    ap.add_argument(
        "--other-modes",
        type=str,
        default="",
        help="comma-separated dims for on-demand Khatri-Rao rows (e.g. '3,4,2'); infers M as product",
    )
    ap.add_argument("--cache-z-rows", action="store_true", help="cache on-demand Khatri-Rao rows")
    ap.add_argument(
        "--max-kron-entries",
        type=int,
        default=3_000_000,
        help="skip explicit Kronecker check if kron matrix would exceed this many entries",
    )
    ap.add_argument(
        "--check-pcg-solve",
        action="store_true",
        help="also solve the (nr x nr) system with PCG and compare to dense solve (small sizes only)",
    )
    ap.add_argument(
        "--pcg-precond",
        type=str,
        default="blockK",
        choices=["blockK", "none"],
        help="PCG preconditioner choice for --check-pcg-solve",
    )
    ap.add_argument("--pcg-tol", type=float, default=1e-8, help="relative residual tolerance for PCG solve check")
    ap.add_argument("--pcg-maxit", type=int, default=200, help="max iterations for PCG solve check")
    ap.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float64", "float32"],
        help="floating dtype for trials",
    )
    ap.add_argument("--verbose", action="store_true", help="print per-trial error details")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.n <= 0 or args.r <= 0 or args.q <= 0 or args.trials <= 0:
        print("n, r, q, trials must be positive")
        return 2
    if args.lam < 0:
        print("lambda must be nonnegative")
        return 2

    dtype = np.float64 if args.dtype == "float64" else np.float32
    other_modes = parse_other_modes(args.other_modes)
    rng = np.random.default_rng(args.seed)

    if other_modes:
        m_cols = prod(other_modes)
        factors = [rng.normal(size=(d, args.r)).astype(dtype) for d in other_modes]
        z_row, inferred_m = row_provider_from_factors(factors, cache_rows=args.cache_z_rows)
        if inferred_m != m_cols:
            raise RuntimeError("Internal error: inferred M mismatch")
        z_full = build_full_z(z_row, m_cols, args.r)
        z_mode = f"on-demand factors dims={other_modes}"
    else:
        m_cols = args.M
        if m_cols <= 0:
            print("M must be positive")
            return 2
        z_full = rng.normal(size=(m_cols, args.r)).astype(dtype)
        z_row = row_provider_from_table(z_full)
        z_mode = "materialized table"

    kron_rows = args.n * m_cols
    kron_cols = args.n * args.r
    kron_entries = kron_rows * kron_cols
    check_kron = kron_entries <= args.max_kron_entries
    check_pcg_solve = bool(args.check_pcg_solve)
    if check_pcg_solve and not check_kron:
        print(
            "Refusing --check-pcg-solve because it requires explicit Kronecker build for dense reference; "
            f"kron_entries={kron_entries} exceeds --max-kron-entries={args.max_kron_entries}."
        )
        return 2

    worst = TrialResult(
        op_sparse_vs_masked_abs=0.0,
        op_sparse_vs_masked_rel=0.0,
        rhs_sparse_vs_dense_abs=0.0,
        rhs_sparse_vs_dense_rel=0.0,
        op_masked_vs_kron_abs=0.0 if check_kron else None,
        op_masked_vs_kron_rel=0.0 if check_kron else None,
        solve_pcg_vs_dense_abs=0.0 if check_pcg_solve else None,
        solve_pcg_vs_dense_rel=0.0 if check_pcg_solve else None,
        solve_pcg_iters=0 if check_pcg_solve else None,
        solve_pcg_relres=0.0 if check_pcg_solve else None,
        solve_pcg_converged=True if check_pcg_solve else None,
    )
    ok = True

    for t in range(args.trials):
        res = trial(
            rng=rng,
            n=args.n,
            m_cols=m_cols,
            r=args.r,
            q=args.q,
            lam=args.lam,
            allow_duplicates=args.allow_duplicates,
            dtype=dtype,
            z_row=z_row,
            z_full=z_full,
            check_kron=check_kron,
            check_pcg_solve=check_pcg_solve,
            pcg_precond=args.pcg_precond,
            pcg_tol=args.pcg_tol,
            pcg_maxit=args.pcg_maxit,
        )
        worst.op_sparse_vs_masked_abs = max(worst.op_sparse_vs_masked_abs, res.op_sparse_vs_masked_abs)
        worst.op_sparse_vs_masked_rel = max(worst.op_sparse_vs_masked_rel, res.op_sparse_vs_masked_rel)
        worst.rhs_sparse_vs_dense_abs = max(worst.rhs_sparse_vs_dense_abs, res.rhs_sparse_vs_dense_abs)
        worst.rhs_sparse_vs_dense_rel = max(worst.rhs_sparse_vs_dense_rel, res.rhs_sparse_vs_dense_rel)
        if check_kron and res.op_masked_vs_kron_abs is not None and res.op_masked_vs_kron_rel is not None:
            worst.op_masked_vs_kron_abs = max(float(worst.op_masked_vs_kron_abs), res.op_masked_vs_kron_abs)
            worst.op_masked_vs_kron_rel = max(float(worst.op_masked_vs_kron_rel), res.op_masked_vs_kron_rel)

        if check_pcg_solve and res.solve_pcg_vs_dense_abs is not None and res.solve_pcg_vs_dense_rel is not None:
            worst.solve_pcg_vs_dense_abs = max(float(worst.solve_pcg_vs_dense_abs), res.solve_pcg_vs_dense_abs)
            worst.solve_pcg_vs_dense_rel = max(float(worst.solve_pcg_vs_dense_rel), res.solve_pcg_vs_dense_rel)
            worst.solve_pcg_iters = max(int(worst.solve_pcg_iters), int(res.solve_pcg_iters))
            worst.solve_pcg_relres = max(float(worst.solve_pcg_relres), float(res.solve_pcg_relres))
            worst.solve_pcg_converged = bool(worst.solve_pcg_converged and res.solve_pcg_converged)

        if args.verbose:
            line = (
                f"trial={t:02d} "
                f"op[sparse-vs-masked] abs={res.op_sparse_vs_masked_abs:.3e} rel={res.op_sparse_vs_masked_rel:.3e} "
                f"rhs[sparse-vs-dense] abs={res.rhs_sparse_vs_dense_abs:.3e} rel={res.rhs_sparse_vs_dense_rel:.3e}"
            )
            if check_kron and res.op_masked_vs_kron_abs is not None and res.op_masked_vs_kron_rel is not None:
                line += f" op[masked-vs-kron] abs={res.op_masked_vs_kron_abs:.3e} rel={res.op_masked_vs_kron_rel:.3e}"
            if check_pcg_solve and res.solve_pcg_vs_dense_abs is not None and res.solve_pcg_vs_dense_rel is not None:
                line += (
                    f" solve[pcg-vs-dense] abs={res.solve_pcg_vs_dense_abs:.3e} rel={res.solve_pcg_vs_dense_rel:.3e} "
                    f"iters={res.solve_pcg_iters} relres={res.solve_pcg_relres:.3e} conv={res.solve_pcg_converged}"
                )
            print(line)

        trial_ok = (
            res.op_sparse_vs_masked_abs <= args.tol_abs
            and res.op_sparse_vs_masked_rel <= args.tol_rel
            and res.rhs_sparse_vs_dense_abs <= args.tol_abs
            and res.rhs_sparse_vs_dense_rel <= args.tol_rel
        )
        if check_kron and res.op_masked_vs_kron_abs is not None and res.op_masked_vs_kron_rel is not None:
            trial_ok = trial_ok and res.op_masked_vs_kron_abs <= args.tol_abs and res.op_masked_vs_kron_rel <= args.tol_rel
        if check_pcg_solve and res.solve_pcg_vs_dense_abs is not None and res.solve_pcg_vs_dense_rel is not None:
            trial_ok = trial_ok and res.solve_pcg_converged and res.solve_pcg_vs_dense_abs <= args.tol_abs and res.solve_pcg_vs_dense_rel <= args.tol_rel
        if not trial_ok:
            ok = False

    print(
        "Q10 sanity: "
        f"trials={args.trials} n={args.n} M={m_cols} r={args.r} q={args.q} "
        f"lambda={args.lam} dtype={args.dtype} duplicates={args.allow_duplicates}"
    )
    print(f"Z mode: {z_mode}")
    print(f"kron check: {'enabled' if check_kron else 'skipped'} (entries={kron_entries}, max={args.max_kron_entries})")
    print(
        "worst op sparse-vs-masked: "
        f"abs={worst.op_sparse_vs_masked_abs:.3e} rel={worst.op_sparse_vs_masked_rel:.3e}"
    )
    print(
        "worst rhs sparse-vs-dense: "
        f"abs={worst.rhs_sparse_vs_dense_abs:.3e} rel={worst.rhs_sparse_vs_dense_rel:.3e}"
    )
    if check_kron and worst.op_masked_vs_kron_abs is not None and worst.op_masked_vs_kron_rel is not None:
        print(
            "worst op masked-vs-kron: "
            f"abs={worst.op_masked_vs_kron_abs:.3e} rel={worst.op_masked_vs_kron_rel:.3e}"
        )
    if check_pcg_solve and worst.solve_pcg_vs_dense_abs is not None and worst.solve_pcg_vs_dense_rel is not None:
        print(
            "worst solve pcg-vs-dense: "
            f"abs={worst.solve_pcg_vs_dense_abs:.3e} rel={worst.solve_pcg_vs_dense_rel:.3e} "
            f"iters={worst.solve_pcg_iters} relres={worst.solve_pcg_relres:.3e} conv={worst.solve_pcg_converged}"
        )
    print(f"tolerances: abs<={args.tol_abs:.1e}, rel<={args.tol_rel:.1e}")

    if ok:
        print("PASS")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
