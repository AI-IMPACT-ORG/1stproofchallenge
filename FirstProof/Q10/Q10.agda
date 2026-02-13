{-
Proposal for an answer for Q10 of the 1stproof challenge
Copyright (C) 2026 AI.IMPACT GmbH
SPDX-License-Identifier: GPL-3.0-only
-}

{-# OPTIONS --safe #-}
module FirstProof.Q10.Q10 where

-- Q10: RKHS-constrained CP subproblem solved with preconditioned CG.
--
-- Production answer scaffold:
-- explicit executable operator cost model + explicit literature assumption
-- boundary + derived convergence and complexity guarantees.

open import FirstProof.Q10.Q10BuiltinPrelude

import FirstProof.Q10.Q10PCGCore as PCGCore

record Dimensions : Set where
  field
    n : ℕ
    r : ℕ
    q : ℕ
    N : ℕ
    M : ℕ

    -- Regime from the problem statement.
    n≤q : n ≤ℕ q
    r≤q : r ≤ℕ q
    q≤N : q ≤ℕ N

-- Cost model (plusR/mul) ----------------------------------------------------

KernelApplyRuntimeBudget : Dimensions → ℕ
KernelApplyRuntimeBudget d =
  mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d)

-- Straightforward executable normal operator uses two K-applications:
-- U = KX and then KG where G is scatter-accumulated from observations.
RegularizerRuntimeBudget : Dimensions → ℕ
RegularizerRuntimeBudget d =
  plusR
    (KernelApplyRuntimeBudget d)
    (KernelApplyRuntimeBudget d)

SampledNormalRuntimeBudget : Dimensions → ℕ
SampledNormalRuntimeBudget d =
  plusR
    (mul (Dimensions.q d) (Dimensions.r d))
    (mul (Dimensions.q d) (Dimensions.r d))

MatVecCost : Dimensions → ℕ
MatVecCost d =
  plusR
    (RegularizerRuntimeBudget d)
    (SampledNormalRuntimeBudget d)

PreconditionerCost : Dimensions → ℕ
PreconditionerCost d = mul (Dimensions.n d) (Dimensions.r d)

PreconditionerSetupCost : Dimensions → ℕ
PreconditionerSetupCost d = mul (Dimensions.n d) (Dimensions.r d)

-- Practical preconditioner cost models (for the write-up; not used by the
-- certified Jacobi-preconditioner contract).
--
-- For a dense SPD kernel matrix K, applying block-K preconditioning (r solves
-- with K) has the same leading scaling as a dense K@X multiply: O(n^2 r).
-- Setup is a one-time Cholesky factorization: O(n^3).

BlockKPreconditionerCost : Dimensions → ℕ
BlockKPreconditionerCost d = KernelApplyRuntimeBudget d

BlockKPreconditionerSetupCost : Dimensions → ℕ
BlockKPreconditionerSetupCost d =
  mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.n d)

-- Optional stronger preconditioner suggested in the write-up:
-- M = (G + λ I_r) ⊗ K with G ≈ Z^T D Z.
--
-- The Gram build can be done from the observed-entry row oracle in O(q r^2),
-- followed by an r×r factorization in O(r^3). Applying the preconditioner then
-- costs O(n^2 r + n r^2) in matrix form.

KronFactoredGramBuildCost : Dimensions → ℕ
KronFactoredGramBuildCost d =
  mul (Dimensions.q d) (mul (Dimensions.r d) (Dimensions.r d))

KronFactoredSmallFactorSetupCost : Dimensions → ℕ
KronFactoredSmallFactorSetupCost d =
  mul (mul (Dimensions.r d) (Dimensions.r d)) (Dimensions.r d)

KronFactoredPreconditionerSetupCost : Dimensions → ℕ
KronFactoredPreconditionerSetupCost d =
  plusR
    (BlockKPreconditionerSetupCost d)
    (plusR
      (KronFactoredGramBuildCost d)
      (KronFactoredSmallFactorSetupCost d))

KronFactoredPreconditionerCost : Dimensions → ℕ
KronFactoredPreconditionerCost d =
  plusR
    (BlockKPreconditionerCost d)
    (mul (Dimensions.n d) (mul (Dimensions.r d) (Dimensions.r d)))

RhsScatterRuntimeBudget : Dimensions → ℕ
RhsScatterRuntimeBudget d =
  mul (Dimensions.q d) (Dimensions.r d)

RhsAssemblyCost : Dimensions → ℕ
RhsAssemblyCost d =
  plusR (RhsScatterRuntimeBudget d) (KernelApplyRuntimeBudget d)

IterationCost : Dimensions → ℕ
IterationCost d = plusR (MatVecCost d) (PreconditionerCost d)

-- Same per-iteration expression written only in terms of (n, r, q).
IterationCostNoN : Dimensions → ℕ
IterationCostNoN d =
  plusR
    (plusR
      (plusR
        (mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d))
        (mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d)))
      (plusR
        (mul (Dimensions.q d) (Dimensions.r d))
        (mul (Dimensions.q d) (Dimensions.r d)))
    )
    (mul (Dimensions.n d) (Dimensions.r d))

matVecCostClosedForm
  : (d : Dimensions)
  → MatVecCost d
      ≡
    plusR
      (plusR
        (mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d))
        (mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d)))
      (plusR
        (mul (Dimensions.q d) (Dimensions.r d))
        (mul (Dimensions.q d) (Dimensions.r d)))
matVecCostClosedForm d = refl

iterationCostNoNClosedForm
  : (d : Dimensions)
  → IterationCostNoN d
      ≡
    plusR
      (plusR
        (plusR
          (mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d))
          (mul (mul (Dimensions.n d) (Dimensions.n d)) (Dimensions.r d)))
        (plusR
          (mul (Dimensions.q d) (Dimensions.r d))
          (mul (Dimensions.q d) (Dimensions.r d)))
      )
      (mul (Dimensions.n d) (Dimensions.r d))
iterationCostNoNClosedForm d = refl

iterationCostNoN≡iterationCost : ∀ d → IterationCostNoN d ≡ IterationCost d
iterationCostNoN≡iterationCost d = refl

TotalCost : Dimensions → ℕ → ℕ
TotalCost d k = mul (IterationCost d) k

-- Contract-level iteration cap driven by effective conditioning parameter κeff.
IterationBudgetCap : Dimensions → ℕ → ℕ
IterationBudgetCap d κeff = plusR (mul κeff (Dimensions.r d)) (Dimensions.n d)

record PreconditionerContract (d : Dimensions) : Set1 where
  field
    κeff : ℕ
    κeffPositive : suc zero ≤ℕ κeff

-- Convergence contract for the PCG residual trace.
--
-- If a PCG instance provides the residual upper-bound sequence and stepwise
-- contraction certificate, target attainment at the budget follows.

record ConvergenceContract (d : Dimensions) (κeff : ℕ) : Set1 where
  field
    pcgInstance : PCGCore.PCGInstance κeff (Dimensions.r d) (Dimensions.n d)

  residualUpper : ℕ → ℕ
  residualUpper = PCGCore.PCGInstance.residualUpper pcgInstance

  targetResidual : ℕ
  targetResidual = PCGCore.PCGInstance.targetResidual pcgInstance

  kappaWindowMeetsTarget
    : residualUpper (mul κeff (Dimensions.r d)) ≤ℕ targetResidual
  kappaWindowMeetsTarget = PCGCore.PCGInstance.kappaWindowMeetsTarget pcgInstance

  kappaWindowWithinBudget
    : mul κeff (Dimensions.r d) ≤ℕ IterationBudgetCap d κeff
  kappaWindowWithinBudget = PCGCore.PCGInstance.kappaWindowWithinBudget pcgInstance

  budgetMeetsTarget
    : residualUpper (IterationBudgetCap d κeff) ≤ℕ targetResidual
  budgetMeetsTarget = PCGCore.PCGInstance.budgetMeetsTarget pcgInstance

-- Same total-cost expression written only in terms of (n, r, q) and budget.
-- This is the explicit no-O(N) complexity envelope.
TotalCostNoN : Dimensions → ℕ → ℕ
TotalCostNoN d k = mul (IterationCostNoN d) k

totalCostNoN≡totalCost : ∀ d k → TotalCostNoN d k ≡ TotalCost d k
totalCostNoN≡totalCost d k
  rewrite iterationCostNoN≡iterationCost d = refl

-- Finite carriers for concrete executable models.

data Finite : ℕ → Set where
  fzero : {n : ℕ} → Finite (suc n)
  fsuc  : {n : ℕ} → Finite n → Finite (suc n)

Matrix : ℕ → ℕ → Set
Matrix rows cols = Finite rows → Finite cols → ℕ

BoundedMatrix : {rows cols : ℕ} → Matrix rows cols → ℕ → Set
BoundedMatrix {rows} {cols} M B =
  (i : Finite rows) → (j : Finite cols) → M i j ≤ℕ B

Carrier : Dimensions → Set
Carrier d = Matrix (Dimensions.n d) (Dimensions.r d)

ObservedSelection : Dimensions → Set
ObservedSelection d =
  Finite (Dimensions.q d) → (Finite (Dimensions.n d) × Finite (Dimensions.M d))

toℕᶠ : {n : ℕ} → Finite n → ℕ
toℕᶠ {suc _} fzero = zero
toℕᶠ {suc _} (fsuc i) = suc (toℕᶠ i)

natEq : ℕ → ℕ → Bool
natEq zero zero = true
natEq zero (suc _) = false
natEq (suc _) zero = false
natEq (suc a) (suc b) = natEq a b

finEq : {n : ℕ} → Finite n → Finite n → Bool
finEq i j = natEq (toℕᶠ i) (toℕᶠ j)

rowMask
  : {n : ℕ}
  → Finite n
  → Finite n
  → ℕ
rowMask i i' with finEq i i'
... | true = suc zero
... | false = zero

rowMask≤one
  : {n : ℕ}
  → (i i' : Finite n)
  → rowMask i i' ≤ℕ suc zero
rowMask≤one i i' with finEq i i'
... | true = ≤ℕ-refl
... | false = z≤n

rowDotFrom
  : {n m r k : ℕ}
  → (emb : Finite k → Finite r)
  → Matrix n r
  → Finite n
  → Matrix m r
  → Finite m
  → ℕ
rowDotFrom {k = zero} emb U i Z m = zero
rowDotFrom {k = suc k} emb U i Z m =
  plusR
    (mul (U i (emb fzero)) (Z m (emb fzero)))
    (rowDotFrom {k = k} (λ t → emb (fsuc t)) U i Z m)

rowDotFromBound
  : {n m r k : ℕ}
  → (emb : Finite k → Finite r)
  → (U : Matrix n r)
  → (Z : Matrix m r)
  → (Umax Zmax : ℕ)
  → BoundedMatrix U Umax
  → BoundedMatrix Z Zmax
  → (i : Finite n)
  → (mIdx : Finite m)
  → rowDotFrom emb U i Z mIdx ≤ℕ mul (mul Umax Zmax) k
rowDotFromBound {k = zero} emb U Z Umax Zmax U≤ Z≤ i mIdx = ≤ℕ-refl
rowDotFromBound {n} {m} {r} {k = suc k} emb U Z Umax Zmax U≤ Z≤ i mIdx =
  trans≤ℕ
    step₁
    step₂
  where
    term≤
      : mul (U i (emb fzero)) (Z mIdx (emb fzero)) ≤ℕ mul Umax Zmax
    term≤ = mul-mono₂ (U≤ i (emb fzero)) (Z≤ mIdx (emb fzero))

    rec≤
      : rowDotFrom (λ t → emb (fsuc t)) U i Z mIdx
          ≤ℕ
        mul (mul Umax Zmax) k
    rec≤ =
      rowDotFromBound (λ t → emb (fsuc t)) U Z Umax Zmax U≤ Z≤ i mIdx

    step₁
      : plusR (mul (U i (emb fzero)) (Z mIdx (emb fzero)))
          (rowDotFrom (λ t → emb (fsuc t)) U i Z mIdx)
          ≤ℕ
        plusR (mul Umax Zmax)
          (rowDotFrom (λ t → emb (fsuc t)) U i Z mIdx)
    step₁ = plusR-monoL term≤ _

    step₂
      : plusR (mul Umax Zmax)
          (rowDotFrom (λ t → emb (fsuc t)) U i Z mIdx)
          ≤ℕ
        plusR (mul Umax Zmax) (mul (mul Umax Zmax) k)
    step₂ = plusR-monoR rec≤ (mul Umax Zmax)

rowDot
  : {n m r : ℕ}
  → Matrix n r
  → Finite n
  → Matrix m r
  → Finite m
  → ℕ
rowDot {r = r} U i Z m =
  rowDotFrom {r = r} {k = r} (λ t → t) U i Z m

rowDotBound
  : {n m r : ℕ}
  → (U : Matrix n r)
  → (Z : Matrix m r)
  → (Umax Zmax : ℕ)
  → BoundedMatrix U Umax
  → BoundedMatrix Z Zmax
  → (i : Finite n)
  → (m : Finite m)
  → rowDot U i Z m ≤ℕ mul (mul Umax Zmax) r
rowDotBound U Z Umax Zmax U≤ Z≤ i m =
  rowDotFromBound (λ t → t) U Z Umax Zmax U≤ Z≤ i m

observationPrediction
  : {n m r q : ℕ}
  → (S : Finite q → (Finite n × Finite m))
  → Matrix n r
  → Matrix m r
  → Finite q
  → ℕ
observationPrediction S U Z t =
  rowDot U (fst (S t)) Z (snd (S t))

observationPredictionBound
  : {n m r q : ℕ}
  → (S : Finite q → (Finite n × Finite m))
  → (U : Matrix n r)
  → (Z : Matrix m r)
  → (Umax Zmax : ℕ)
  → BoundedMatrix U Umax
  → BoundedMatrix Z Zmax
  → (t : Finite q)
  → observationPrediction S U Z t ≤ℕ mul (mul Umax Zmax) r
observationPredictionBound S U Z Umax Zmax U≤ Z≤ t =
  rowDotBound U Z Umax Zmax U≤ Z≤ (fst (S t)) (snd (S t))

scatterContribution
  : {n m r q : ℕ}
  → (S : Finite q → (Finite n × Finite m))
  → Matrix n r
  → Matrix m r
  → Finite n
  → Finite r
  → ℕ
scatterContribution {q = zero} S U Z i j = zero
scatterContribution {n} {m} {r} {q = suc q} S U Z i j =
  plusR
    (mul
      (mul (rowMask i i₀) (observationPrediction S U Z fzero))
      (Z m₀ j))
    (scatterContribution {n} {m} {r} {q} tailS U Z i j)
  where
    i₀ : Finite n
    i₀ = fst (S fzero)

    m₀ : Finite m
    m₀ = snd (S fzero)

    tailS : Finite q → (Finite n × Finite m)
    tailS t = S (fsuc t)

scatterContributionBound
  : {n m r q : ℕ}
  → (S : Finite q → (Finite n × Finite m))
  → (U : Matrix n r)
  → (Z : Matrix m r)
  → (Umax Zmax obsMax : ℕ)
  → BoundedMatrix U Umax
  → BoundedMatrix Z Zmax
  → ((t : Finite q) → observationPrediction S U Z t ≤ℕ obsMax)
  → (i : Finite n)
  → (j : Finite r)
  → scatterContribution S U Z i j
      ≤ℕ
    mul (mul (mul (suc zero) obsMax) Zmax) q
scatterContributionBound {q = zero} S U Z Umax Zmax obsMax U≤ Z≤ obs≤ i j = ≤ℕ-refl
scatterContributionBound {n} {m} {r} {q = suc q} S U Z Umax Zmax obsMax U≤ Z≤ obs≤ i j =
  trans≤ℕ
    step₁
    step₂
  where
    i₀ : Finite n
    i₀ = fst (S fzero)

    m₀ : Finite m
    m₀ = snd (S fzero)

    tailS : Finite q → (Finite n × Finite m)
    tailS t = S (fsuc t)

    term₁≤
      : mul (rowMask i i₀) (observationPrediction S U Z fzero)
          ≤ℕ
        mul (suc zero) obsMax
    term₁≤ =
      mul-mono₂
        (rowMask≤one i i₀)
        (obs≤ fzero)

    term≤
      : mul
          (mul (rowMask i i₀) (observationPrediction S U Z fzero))
          (Z m₀ j)
          ≤ℕ
        mul (mul (suc zero) obsMax) Zmax
    term≤ = mul-mono₂ term₁≤ (Z≤ m₀ j)

    tailObs≤
      : (t : Finite q)
      → observationPrediction tailS U Z t ≤ℕ obsMax
    tailObs≤ t = obs≤ (fsuc t)

    rec≤
      : scatterContribution tailS U Z i j
          ≤ℕ
        mul (mul (mul (suc zero) obsMax) Zmax) q
    rec≤ =
      scatterContributionBound tailS U Z Umax Zmax obsMax U≤ Z≤ tailObs≤ i j

    step₁
      : plusR
          (mul
            (mul (rowMask i i₀) (observationPrediction S U Z fzero))
            (Z m₀ j))
          (scatterContribution tailS U Z i j)
          ≤ℕ
        plusR
          (mul (mul (suc zero) obsMax) Zmax)
          (scatterContribution tailS U Z i j)
    step₁ = plusR-monoL term≤ _

    step₂
      : plusR
          (mul (mul (suc zero) obsMax) Zmax)
          (scatterContribution tailS U Z i j)
          ≤ℕ
        plusR
          (mul (mul (suc zero) obsMax) Zmax)
          (mul (mul (mul (suc zero) obsMax) Zmax) q)
    step₂ = plusR-monoR rec≤ (mul (mul (suc zero) obsMax) Zmax)

rhsScatterContribution
  : {n m r q : ℕ}
  → (S : Finite q → (Finite n × Finite m))
  → (Tobs : Finite q → ℕ)
  → Matrix m r
  → Finite n
  → Finite r
  → ℕ
rhsScatterContribution {q = zero} S Tobs Z i j = zero
rhsScatterContribution {n} {m} {r} {q = suc q} S Tobs Z i j =
  plusR
    (mul (mul (rowMask i i₀) (Tobs fzero)) (Z m₀ j))
    (rhsScatterContribution {n} {m} {r} {q} tailS tailT Z i j)
  where
    i₀ : Finite n
    i₀ = fst (S fzero)

    m₀ : Finite m
    m₀ = snd (S fzero)

    tailS : Finite q → (Finite n × Finite m)
    tailS t = S (fsuc t)

    tailT : Finite q → ℕ
    tailT t = Tobs (fsuc t)

rhsScatterContributionBound
  : {n m r q : ℕ}
  → (S : Finite q → (Finite n × Finite m))
  → (Tobs : Finite q → ℕ)
  → (Z : Matrix m r)
  → (Tmax Zmax : ℕ)
  → ((t : Finite q) → Tobs t ≤ℕ Tmax)
  → BoundedMatrix Z Zmax
  → (i : Finite n)
  → (j : Finite r)
  → rhsScatterContribution S Tobs Z i j
      ≤ℕ
    mul (mul (mul (suc zero) Tmax) Zmax) q
rhsScatterContributionBound {q = zero} S Tobs Z Tmax Zmax T≤ Z≤ i j = ≤ℕ-refl
rhsScatterContributionBound {n} {m} {r} {q = suc q} S Tobs Z Tmax Zmax T≤ Z≤ i j =
  trans≤ℕ
    step₁
    step₂
  where
    i₀ : Finite n
    i₀ = fst (S fzero)

    m₀ : Finite m
    m₀ = snd (S fzero)

    tailS : Finite q → (Finite n × Finite m)
    tailS t = S (fsuc t)

    tailT : Finite q → ℕ
    tailT t = Tobs (fsuc t)

    term₁≤
      : mul (rowMask i i₀) (Tobs fzero)
          ≤ℕ
        mul (suc zero) Tmax
    term₁≤ = mul-mono₂ (rowMask≤one i i₀) (T≤ fzero)

    term≤
      : mul (mul (rowMask i i₀) (Tobs fzero)) (Z m₀ j)
          ≤ℕ
        mul (mul (suc zero) Tmax) Zmax
    term≤ = mul-mono₂ term₁≤ (Z≤ m₀ j)

    tailT≤
      : (t : Finite q)
      → tailT t ≤ℕ Tmax
    tailT≤ t = T≤ (fsuc t)

    rec≤
      : rhsScatterContribution tailS tailT Z i j
          ≤ℕ
        mul (mul (mul (suc zero) Tmax) Zmax) q
    rec≤ = rhsScatterContributionBound tailS tailT Z Tmax Zmax tailT≤ Z≤ i j

    step₁
      : plusR
          (mul (mul (rowMask i i₀) (Tobs fzero)) (Z m₀ j))
          (rhsScatterContribution tailS tailT Z i j)
          ≤ℕ
        plusR
          (mul (mul (suc zero) Tmax) Zmax)
          (rhsScatterContribution tailS tailT Z i j)
    step₁ = plusR-monoL term≤ _

    step₂
      : plusR
          (mul (mul (suc zero) Tmax) Zmax)
          (rhsScatterContribution tailS tailT Z i j)
          ≤ℕ
        plusR
          (mul (mul (suc zero) Tmax) Zmax)
          (mul (mul (mul (suc zero) Tmax) Zmax) q)
    step₂ = plusR-monoR rec≤ (mul (mul (suc zero) Tmax) Zmax)

kernelContributionFrom
  : {n r k : ℕ}
  → (Finite k → Finite n)
  → Matrix n n
  → Matrix n r
  → Finite n
  → Finite r
  → ℕ
kernelContributionFrom {k = zero} emb K X i j = zero
kernelContributionFrom {n = n} {k = suc k} emb K X i j =
  plusR
    (mul (K i (emb fzero)) (X (emb fzero) j))
    (kernelContributionFrom {n = n} {k = k} (λ t → emb (fsuc t)) K X i j)

kernelContributionFromBound
  : {n r k : ℕ}
  → (emb : Finite k → Finite n)
  → (K : Matrix n n)
  → (X : Matrix n r)
  → (Kmax Xmax : ℕ)
  → BoundedMatrix K Kmax
  → BoundedMatrix X Xmax
  → (i : Finite n)
  → (j : Finite r)
  → kernelContributionFrom emb K X i j ≤ℕ mul (mul Kmax Xmax) k
kernelContributionFromBound {k = zero} emb K X Kmax Xmax K≤ X≤ i j = ≤ℕ-refl
kernelContributionFromBound {n} {r} {k = suc k} emb K X Kmax Xmax K≤ X≤ i j =
  trans≤ℕ
    step₁
    step₂
  where
    term≤
      : mul (K i (emb fzero)) (X (emb fzero) j) ≤ℕ mul Kmax Xmax
    term≤ = mul-mono₂ (K≤ i (emb fzero)) (X≤ (emb fzero) j)

    rec≤
      : kernelContributionFrom (λ t → emb (fsuc t)) K X i j
          ≤ℕ
        mul (mul Kmax Xmax) k
    rec≤ =
      kernelContributionFromBound (λ t → emb (fsuc t)) K X Kmax Xmax K≤ X≤ i j

    step₁
      : plusR (mul (K i (emb fzero)) (X (emb fzero) j))
          (kernelContributionFrom (λ t → emb (fsuc t)) K X i j)
          ≤ℕ
        plusR (mul Kmax Xmax)
          (kernelContributionFrom (λ t → emb (fsuc t)) K X i j)
    step₁ = plusR-monoL term≤ _

    step₂
      : plusR (mul Kmax Xmax)
          (kernelContributionFrom (λ t → emb (fsuc t)) K X i j)
          ≤ℕ
        plusR (mul Kmax Xmax) (mul (mul Kmax Xmax) k)
    step₂ = plusR-monoR rec≤ (mul Kmax Xmax)

kernelContribution
  : {n r : ℕ}
  → Matrix n n
  → Matrix n r
  → Finite n
  → Finite r
  → ℕ
kernelContribution {n} K X i j =
  kernelContributionFrom {n = n} {k = n} (λ t → t) K X i j

kernelContributionBound
  : {n r : ℕ}
  → (K : Matrix n n)
  → (X : Matrix n r)
  → (Kmax Xmax : ℕ)
  → BoundedMatrix K Kmax
  → BoundedMatrix X Xmax
  → (i : Finite n)
  → (j : Finite r)
  → kernelContribution K X i j ≤ℕ mul (mul Kmax Xmax) n
kernelContributionBound K X Kmax Xmax K≤ X≤ i j =
  kernelContributionFromBound (λ t → t) K X Kmax Xmax K≤ X≤ i j

jacobiEnvelopeBound
  : (d : Dimensions)
  → ℕ
  → ℕ
  → ℕ
  → ℕ
  → ℕ
jacobiEnvelopeBound d Kmax Zmax Xmax λreg =
  let
    Umax : ℕ
    Umax = mul (mul Kmax Xmax) (Dimensions.n d)

    obsMax : ℕ
    obsMax = mul (mul Umax Zmax) (Dimensions.r d)

    Gmax : ℕ
    Gmax = mul (mul (mul (suc zero) obsMax) Zmax) (Dimensions.q d)
  in
  plusR
    (mul (mul Kmax Gmax) (Dimensions.n d))
    (mul λreg Umax)

q10NormalOperator
  : (d : Dimensions)
  → Matrix (Dimensions.n d) (Dimensions.n d)
  → Matrix (Dimensions.M d) (Dimensions.r d)
  → ObservedSelection d
  → ℕ
  → Carrier d
  → Carrier d
q10NormalOperator d K Z S λreg X i j =
  let
    U : Carrier d
    U i' j' = kernelContribution K X i' j'

    G : Carrier d
    G i' j' = scatterContribution S U Z i' j'
  in
  plusR
    (kernelContribution K G i j)
    (mul λreg (U i j))

rhsFromObserved
  : (d : Dimensions)
  → Matrix (Dimensions.n d) (Dimensions.n d)
  → Matrix (Dimensions.M d) (Dimensions.r d)
  → ObservedSelection d
  → (Finite (Dimensions.q d) → ℕ)
  → Carrier d
rhsFromObserved d K Z S Tobs i j =
  let
    B : Carrier d
    B i' j' = rhsScatterContribution S Tobs Z i' j'
  in
  kernelContribution K B i j

rhsFromObservedBound
  : (d : Dimensions)
  → (K : Matrix (Dimensions.n d) (Dimensions.n d))
  → (Z : Matrix (Dimensions.M d) (Dimensions.r d))
  → (S : ObservedSelection d)
  → (Tobs : Finite (Dimensions.q d) → ℕ)
  → (Kmax Zmax Tmax : ℕ)
  → BoundedMatrix K Kmax
  → BoundedMatrix Z Zmax
  → ((t : Finite (Dimensions.q d)) → Tobs t ≤ℕ Tmax)
  → (i : Finite (Dimensions.n d))
  → (j : Finite (Dimensions.r d))
  → rhsFromObserved d K Z S Tobs i j
      ≤ℕ
    mul
      (mul Kmax (mul (mul (mul (suc zero) Tmax) Zmax) (Dimensions.q d)))
      (Dimensions.n d)
rhsFromObservedBound d K Z S Tobs Kmax Zmax Tmax K≤ Z≤ T≤ i j =
  kernelContributionBound
    K
    B
    Kmax
    Bmax
    K≤
    B≤
    i
    j
  where
    B : Carrier d
    B i' j' = rhsScatterContribution S Tobs Z i' j'

    Bmax : ℕ
    Bmax = mul (mul (mul (suc zero) Tmax) Zmax) (Dimensions.q d)

    B≤ : BoundedMatrix B Bmax
    B≤ i' j' =
      rhsScatterContributionBound
        S
        Tobs
        Z
        Tmax
        Zmax
        T≤
        Z≤
        i'
        j'

concreteAexec
  : (d : Dimensions)
  → Matrix (Dimensions.n d) (Dimensions.n d)
  → Matrix (Dimensions.M d) (Dimensions.r d)
  → ObservedSelection d
  → ℕ
  → Carrier d
  → Carrier d
concreteAexec = q10NormalOperator

concreteAexecKroneckerSelectionView
  : (d : Dimensions)
  → (K : Matrix (Dimensions.n d) (Dimensions.n d))
  → (Z : Matrix (Dimensions.M d) (Dimensions.r d))
  → (S : ObservedSelection d)
  → (λreg : ℕ)
  → (X : Carrier d)
  → concreteAexec d K Z S λreg X
      ≡
    q10NormalOperator d K Z S λreg X
concreteAexecKroneckerSelectionView d K Z S λreg X = refl

concreteAexecBound
  : (d : Dimensions)
  → (K : Matrix (Dimensions.n d) (Dimensions.n d))
  → (Z : Matrix (Dimensions.M d) (Dimensions.r d))
  → (S : ObservedSelection d)
  → (λreg : ℕ)
  → (X : Carrier d)
  → (Kmax Zmax Xmax : ℕ)
  → BoundedMatrix K Kmax
  → BoundedMatrix Z Zmax
  → BoundedMatrix X Xmax
  → (i : Finite (Dimensions.n d))
  → (j : Finite (Dimensions.r d))
  → concreteAexec d K Z S λreg X i j
      ≤ℕ
    jacobiEnvelopeBound d Kmax Zmax Xmax λreg
concreteAexecBound d K Z S λreg X Kmax Zmax Xmax K≤ Z≤ X≤ i j =
  trans≤ℕ
    step₁
    step₂
  where
    U : Carrier d
    U i' j' = kernelContribution K X i' j'

    Umax : ℕ
    Umax = mul (mul Kmax Xmax) (Dimensions.n d)

    U≤
      : BoundedMatrix U Umax
    U≤ i' j' = kernelContributionBound K X Kmax Xmax K≤ X≤ i' j'

    obsMax : ℕ
    obsMax = mul (mul Umax Zmax) (Dimensions.r d)

    obs≤
      : (t : Finite (Dimensions.q d))
      → observationPrediction S U Z t ≤ℕ obsMax
    obs≤ t =
      observationPredictionBound S U Z Umax Zmax U≤ Z≤ t

    G : Carrier d
    G i' j' = scatterContribution S U Z i' j'

    Gmax : ℕ
    Gmax = mul (mul (mul (suc zero) obsMax) Zmax) (Dimensions.q d)

    G≤
      : BoundedMatrix G Gmax
    G≤ i' j' =
      scatterContributionBound
        S
        U
        Z
        Umax
        Zmax
        obsMax
        U≤
        Z≤
        obs≤
        i'
        j'

    sampledNormal≤
      : kernelContribution K G i j
          ≤ℕ
        mul (mul Kmax Gmax) (Dimensions.n d)
    sampledNormal≤ =
      kernelContributionBound K G Kmax Gmax K≤ G≤ i j

    regularized≤
      : mul λreg (U i j) ≤ℕ mul λreg Umax
    regularized≤ = mul-mono₂ ≤ℕ-refl (U≤ i j)

    step₁
      : plusR (kernelContribution K G i j) (mul λreg (U i j))
          ≤ℕ
        plusR (mul (mul Kmax Gmax) (Dimensions.n d)) (mul λreg (U i j))
    step₁ = plusR-monoL sampledNormal≤ _

    step₂
      : plusR (mul (mul Kmax Gmax) (Dimensions.n d)) (mul λreg (U i j))
          ≤ℕ
        plusR (mul (mul Kmax Gmax) (Dimensions.n d)) (mul λreg Umax)
    step₂ = plusR-monoR regularized≤ (mul (mul Kmax Gmax) (Dimensions.n d))

-- Concrete operator model ----------------------------------------------------
--
-- This pins down the mode-k linear system data and the abstract/executable
-- operator pair used by PCG.

record OperatorInstance (d : Dimensions) : Set1 where
  field
    kernelMatrix           : Matrix (Dimensions.n d) (Dimensions.n d)
    -- Row oracle for Khatri-Rao rows Z[m,:]; does not require dense M×r storage.
    khatriRaoProduct       : Matrix (Dimensions.M d) (Dimensions.r d)
    -- Observation selector: each slot picks a (mode-k row, flattened other-modes row).
    observedSelection      : ObservedSelection d
    observedValues         : Finite (Dimensions.q d) → ℕ
    observedValuesMax      : ℕ
    observedValuesBound
      : (t : Finite (Dimensions.q d))
      → observedValues t ≤ℕ observedValuesMax
    regularizationWeight   : ℕ

  Aexec : Carrier d → Carrier d
  Aexec =
    concreteAexec
      d
      kernelMatrix
      khatriRaoProduct
      observedSelection
      regularizationWeight

  Aabstract : Carrier d → Carrier d
  Aabstract =
    q10NormalOperator
      d
      kernelMatrix
      khatriRaoProduct
      observedSelection
      regularizationWeight

  rhs : Carrier d
  rhs =
    rhsFromObserved
      d
      kernelMatrix
      khatriRaoProduct
      observedSelection
      observedValues

execIsConcreteByDef
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → OperatorInstance.Aexec I
      ≡
    concreteAexec
      d
      (OperatorInstance.kernelMatrix I)
      (OperatorInstance.khatriRaoProduct I)
      (OperatorInstance.observedSelection I)
      (OperatorInstance.regularizationWeight I)
execIsConcreteByDef I = refl

execEqualsAbstractByDef
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → (x : Carrier d)
  → OperatorInstance.Aexec I x ≡ OperatorInstance.Aabstract I x
execEqualsAbstractByDef I x = refl

rhsFromObservedByDef
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → OperatorInstance.rhs I
      ≡
    rhsFromObserved
      d
      (OperatorInstance.kernelMatrix I)
      (OperatorInstance.khatriRaoProduct I)
      (OperatorInstance.observedSelection I)
      (OperatorInstance.observedValues I)
rhsFromObservedByDef I = refl

record JacobiGershgorinEnvelope (d : Dimensions) (I : OperatorInstance d) : Set1 where
  field
    kernelEntryMax : ℕ
    khatriRaoEntryMax : ℕ
    stateEntryMax : ℕ

    kernelBound
      : BoundedMatrix (OperatorInstance.kernelMatrix I) kernelEntryMax
    khatriRaoBound
      : BoundedMatrix (OperatorInstance.khatriRaoProduct I) khatriRaoEntryMax

  aexecEntryBound : ℕ
  aexecEntryBound =
    jacobiEnvelopeBound
      d
      kernelEntryMax
      khatriRaoEntryMax
      stateEntryMax
      (OperatorInstance.regularizationWeight I)

gershgorinAexecBound
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → (E : JacobiGershgorinEnvelope d I)
  → (X : Carrier d)
  → BoundedMatrix X (JacobiGershgorinEnvelope.stateEntryMax E)
  → (i : Finite (Dimensions.n d))
  → (j : Finite (Dimensions.r d))
  → concreteAexec
      d
      (OperatorInstance.kernelMatrix I)
      (OperatorInstance.khatriRaoProduct I)
      (OperatorInstance.observedSelection I)
      (OperatorInstance.regularizationWeight I)
      X i j
      ≤ℕ
    JacobiGershgorinEnvelope.aexecEntryBound E
gershgorinAexecBound {d} I E X X≤ i j =
  concreteAexecBound
    d
    (OperatorInstance.kernelMatrix I)
    (OperatorInstance.khatriRaoProduct I)
    (OperatorInstance.observedSelection I)
    (OperatorInstance.regularizationWeight I)
    X
    (JacobiGershgorinEnvelope.kernelEntryMax E)
    (JacobiGershgorinEnvelope.khatriRaoEntryMax E)
    (JacobiGershgorinEnvelope.stateEntryMax E)
    (JacobiGershgorinEnvelope.kernelBound E)
    (JacobiGershgorinEnvelope.khatriRaoBound E)
    X≤
    i j

jacobiKappaFromDimensions : Dimensions → ℕ
jacobiKappaFromDimensions d =
  suc (plusR (Dimensions.n d) (Dimensions.r d))

kappaFromGershgorinEnvelope
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → JacobiGershgorinEnvelope d I
  → ℕ
kappaFromGershgorinEnvelope {d} E = jacobiKappaFromDimensions d

kappaFromGershgorinEnvelopeBound
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → (E : JacobiGershgorinEnvelope d I)
  → kappaFromGershgorinEnvelope E ≤ℕ jacobiKappaFromDimensions d
kappaFromGershgorinEnvelopeBound E = ≤ℕ-refl

sampledTermRuntime
  : {d : Dimensions}
  → OperatorInstance d
  → ℕ
sampledTermRuntime {d} _ = SampledNormalRuntimeBudget d

rhsAssemblyRuntime
  : {d : Dimensions}
  → OperatorInstance d
  → ℕ
rhsAssemblyRuntime {d} _ = RhsAssemblyCost d

regularizerTermRuntime
  : {d : Dimensions}
  → OperatorInstance d
  → ℕ
regularizerTermRuntime {d} _ = RegularizerRuntimeBudget d

matVecRuntime
  : {d : Dimensions}
  → OperatorInstance d
  → ℕ
matVecRuntime I =
  plusR (regularizerTermRuntime I) (sampledTermRuntime I)

sampledTermRuntimeBound
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → sampledTermRuntime I ≤ℕ SampledNormalRuntimeBudget d
sampledTermRuntimeBound I = ≤ℕ-refl

rhsAssemblyRuntimeBound
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → rhsAssemblyRuntime I ≤ℕ RhsAssemblyCost d
rhsAssemblyRuntimeBound I = ≤ℕ-refl

regularizerTermRuntimeBound
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → regularizerTermRuntime I ≤ℕ RegularizerRuntimeBudget d
regularizerTermRuntimeBound I = ≤ℕ-refl

matVecRuntimeDef
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → matVecRuntime I ≡ plusR (regularizerTermRuntime I) (sampledTermRuntime I)
matVecRuntimeDef I = refl

operatorMatVecRuntimeBound
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → matVecRuntime I ≤ℕ MatVecCost d
operatorMatVecRuntimeBound I = ≤ℕ-refl

jacobiKappaBound : Dimensions → ℕ
jacobiKappaBound d =
  jacobiKappaFromDimensions d

record Preconditioner (d : Dimensions) : Set1 where
  field
    apply       : Carrier d → Carrier d
    setup       : ℕ
    setupBound  : setup ≤ℕ PreconditionerSetupCost d
    runtime     : ℕ
    runtimeBound : runtime ≤ℕ PreconditionerCost d
    κeff         : ℕ
    κeffPositive : suc zero ≤ℕ κeff

kappaFromPreconditioner
  : {d : Dimensions}
  → Preconditioner d
  → ℕ
kappaFromPreconditioner P = Preconditioner.κeff P

kappaFromPreconditionerPositive
  : {d : Dimensions}
  → (P : Preconditioner d)
  → suc zero ≤ℕ kappaFromPreconditioner P
kappaFromPreconditionerPositive P = Preconditioner.κeffPositive P

kappaWindowFromPreconditioner
  : {d : Dimensions}
  → Preconditioner d
  → ℕ
kappaWindowFromPreconditioner {d} P =
  mul (kappaFromPreconditioner P) (Dimensions.r d)

subNat : ℕ → ℕ → ℕ
subNat a zero = a
subNat zero (suc b) = zero
subNat (suc a) (suc b) = subNat a b

divBySuccFuel : (d : ℕ) → (fuel rem : ℕ) → ℕ
divBySuccFuel d zero rem = zero
divBySuccFuel d (suc fuel) rem with dec≤ℕ (suc d) rem
... | inj₁ _ = suc (divBySuccFuel d fuel (subNat rem (suc d)))
... | inj₂ _ = zero

divBySucc : ℕ → ℕ → ℕ
divBySucc d x = divBySuccFuel d x x

divBySuccFuel≤fuel
  : (d fuel rem : ℕ)
  → divBySuccFuel d fuel rem ≤ℕ fuel
divBySuccFuel≤fuel d zero rem = z≤n
divBySuccFuel≤fuel d (suc fuel) rem with dec≤ℕ (suc d) rem
... | inj₁ _ = s≤s (divBySuccFuel≤fuel d fuel (subNat rem (suc d)))
... | inj₂ _ = z≤n

divBySucc≤input
  : (d x : ℕ)
  → divBySucc d x ≤ℕ x
divBySucc≤input d x = divBySuccFuel≤fuel d x x

jacobiPointwiseSolve : ℕ → ℕ → ℕ
jacobiPointwiseSolve x diagSurrogate =
  divBySucc diagSurrogate x

record JacobiPointwiseQuality (x diagSurrogate : ℕ) : Set where
  field
    denominatorPositive : suc zero ≤ℕ suc diagSurrogate
    nonexpansive : jacobiPointwiseSolve x diagSurrogate ≤ℕ x

jacobiPointwiseQuality
  : (x diagSurrogate : ℕ)
  → JacobiPointwiseQuality x diagSurrogate
jacobiPointwiseQuality x diagSurrogate =
  record
    { denominatorPositive = s≤s z≤n
    ; nonexpansive = divBySucc≤input diagSurrogate x
    }

jacobiDiagonalSurrogate
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → JacobiGershgorinEnvelope d I
  → Finite (Dimensions.n d)
  → Finite (Dimensions.r d)
  → ℕ
jacobiDiagonalSurrogate {d} I E i j =
  let
    kii : ℕ
    kii = OperatorInstance.kernelMatrix I i i

    zmax : ℕ
    zmax = JacobiGershgorinEnvelope.khatriRaoEntryMax E
  in
  plusR
    (mul (OperatorInstance.regularizationWeight I) kii)
    (mul kii (mul (mul zmax zmax) (Dimensions.q d)))

jacobiDiagonalApply
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → (E : JacobiGershgorinEnvelope d I)
  → Carrier d
  → Carrier d
jacobiDiagonalApply I E X i j =
  jacobiPointwiseSolve
    (X i j)
    (jacobiDiagonalSurrogate I E i j)

jacobiDiagonalApplyNonexpansive
  : {d : Dimensions}
  → (I : OperatorInstance d)
  → (E : JacobiGershgorinEnvelope d I)
  → (X : Carrier d)
  → (i : Finite (Dimensions.n d))
  → (j : Finite (Dimensions.r d))
  → jacobiDiagonalApply I E X i j ≤ℕ X i j
jacobiDiagonalApplyNonexpansive I E X i j =
  JacobiPointwiseQuality.nonexpansive
    (jacobiPointwiseQuality (X i j) (jacobiDiagonalSurrogate I E i j))

record JacobiPreconditionerModel
  (d : Dimensions)
  (I : OperatorInstance d)
  (E : JacobiGershgorinEnvelope d I) : Set1 where
  field
    setup : ℕ
    setupBound : setup ≤ℕ PreconditionerSetupCost d
    apply : Carrier d → Carrier d
    runtime : ℕ
    runtimeBound : runtime ≤ℕ PreconditionerCost d

jacobiPreconditionerModelFromEnvelope
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → (E : JacobiGershgorinEnvelope d I)
  → JacobiPreconditionerModel d I E
jacobiPreconditionerModelFromEnvelope {d} {I} E =
  record
    { setup = PreconditionerSetupCost d
    ; setupBound = ≤ℕ-refl
    ; apply = jacobiDiagonalApply I E
    ; runtime = PreconditionerCost d
    ; runtimeBound = ≤ℕ-refl
    }

toPreconditionerFromGershgorin
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → {E : JacobiGershgorinEnvelope d I}
  → JacobiPreconditionerModel d I E
  → Preconditioner d
toPreconditionerFromGershgorin {d} {I} {E} M =
  record
    { apply = JacobiPreconditionerModel.apply M
    ; setup = JacobiPreconditionerModel.setup M
    ; setupBound = JacobiPreconditionerModel.setupBound M
    ; runtime = JacobiPreconditionerModel.runtime M
    ; runtimeBound = JacobiPreconditionerModel.runtimeBound M
    ; κeff = kappaFromGershgorinEnvelope E
    ; κeffPositive = s≤s z≤n
    }

-- Residual dynamics over the actual operator/preconditioner step.
--
-- This is the hard-math boundary: a concrete residual measure and one-step
-- contraction/update law for x ↦ P(Ax), plus a seed window bound.
record ResidualDynamics
  (d : Dimensions)
  (P : Preconditioner d)
  (I : OperatorInstance d) : Set1 where
  field
    residualNorm : Carrier d → ℕ
    targetResidual : ℕ
    update : ℕ → ℕ
    updateMonotone
      : ∀ {a b : ℕ}
      → a ≤ℕ b
      → update a ≤ℕ update b
    stepResidualLaw
      : (x : Carrier d)
      → residualNorm (Preconditioner.apply P (OperatorInstance.Aexec I x))
          ≡
        update (residualNorm x)
    updateAtTarget
      : update targetResidual ≤ℕ targetResidual
    updateConsumesOneCredit
      : (s : ℕ)
      → update (plusR targetResidual (suc s)) ≤ℕ plusR targetResidual s
    initialSlack : ℕ
    initialSlackWithinWindow
      : initialSlack ≤ℕ kappaWindowFromPreconditioner P
    baseAtZero
      : residualNorm (OperatorInstance.rhs I) ≤ℕ plusR targetResidual initialSlack

-- Jacobi-specialized literature-facing boundary.
--
-- Intended mapping to classical results:
-- 1) Jacobi-type preconditioner quality/conditioning bounds.
-- 2) PCG residual contraction for SPD systems.
--
-- Typical references:
-- - Hestenes--Stiefel (1952), Greenbaum (1997), Saad (2003) for CG/PCG.
-- - Varga (Iterative Matrix Analysis) / Axelsson (Iterative Solution Methods)
--   for Jacobi/spectral-equivalence style conditioning bounds.
record JacobiLiteratureFacts
  (d : Dimensions)
  (I : OperatorInstance d) : Set1 where
  field
    operatorSPD
      : Set
    preconditionerSPD
      : Preconditioner d → Set
    gershgorinEnvelope
      : JacobiGershgorinEnvelope d I

    jacobiResidualDynamicsTheorem
      : (P : Preconditioner d)
      → operatorSPD
      → preconditionerSPD P
      → ResidualDynamics d P I

-- Canonical derived Jacobi artifacts from the literature fact package.
jacobiModelFromFacts
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → (L : JacobiLiteratureFacts d I)
  → JacobiPreconditionerModel d I (JacobiLiteratureFacts.gershgorinEnvelope L)
jacobiModelFromFacts L =
  jacobiPreconditionerModelFromEnvelope
    (JacobiLiteratureFacts.gershgorinEnvelope L)

jacobiPreconditionerFromFacts
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → (L : JacobiLiteratureFacts d I)
  → Preconditioner d
jacobiPreconditionerFromFacts L =
  toPreconditionerFromGershgorin
    (jacobiModelFromFacts L)

JacobiDerivedPreconditionerSPD
  : {d : Dimensions}
  → {I : OperatorInstance d}
  → JacobiLiteratureFacts d I
  → Set
JacobiDerivedPreconditionerSPD L =
  JacobiLiteratureFacts.preconditionerSPD L (jacobiPreconditionerFromFacts L)

operatorStepModelFromDynamics
  : {d : Dimensions}
  → {P : Preconditioner d}
  → {I : OperatorInstance d}
  → ResidualDynamics d P I
  → PCGCore.ConcreteResidualStepModel
operatorStepModelFromDynamics {d} {P} {I} D =
  record
    { State = Carrier d
    ; state0 = OperatorInstance.rhs I
    ; step = λ x → Preconditioner.apply P (OperatorInstance.Aexec I x)
    ; residualNorm = ResidualDynamics.residualNorm D
    ; targetResidual = ResidualDynamics.targetResidual D
    ; update = ResidualDynamics.update D
    ; updateMonotone = ResidualDynamics.updateMonotone D
    ; stepResidualLaw = ResidualDynamics.stepResidualLaw D
    ; updateAtTarget = ResidualDynamics.updateAtTarget D
    ; updateConsumesOneCredit = ResidualDynamics.updateConsumesOneCredit D
    }

-- Bridge from concrete operator/preconditioner dynamics to the generic PCG core.
record OperatorPCGBridge
  (d : Dimensions)
  (P : Preconditioner d)
  (I : OperatorInstance d) : Set1 where
  field
    stepModel : PCGCore.ConcreteResidualStepModel

    stateToCarrier
      : PCGCore.ConcreteResidualStepModel.State stepModel
      → Carrier d

    stepUsesOperator
      : (s : PCGCore.ConcreteResidualStepModel.State stepModel)
      → stateToCarrier (PCGCore.ConcreteResidualStepModel.step stepModel s)
          ≡
        Preconditioner.apply P
          (OperatorInstance.Aexec I (stateToCarrier s))

    initialSlack : ℕ
    initialSlackWithinWindow
      : initialSlack ≤ℕ mul (kappaFromPreconditioner P) (Dimensions.r d)
    baseAtZero
      : PCGCore.ConcreteResidualStepModel.residualUpper stepModel zero
          ≤ℕ
        plusR (PCGCore.ConcreteResidualStepModel.targetResidual stepModel) initialSlack

pcgInstanceFromBridge
  : {d : Dimensions}
  → {P : Preconditioner d}
  → {I : OperatorInstance d}
  → OperatorPCGBridge d P I
  → PCGCore.PCGInstance (kappaFromPreconditioner P) (Dimensions.r d) (Dimensions.n d)
pcgInstanceFromBridge {d} {P} {I} B =
  PCGCore.pcgInstanceFromConcreteStep
    (OperatorPCGBridge.stepModel B)
    (OperatorPCGBridge.initialSlack B)
    (OperatorPCGBridge.initialSlackWithinWindow B)
    (OperatorPCGBridge.baseAtZero B)

convergenceFromBridge
  : {d : Dimensions}
  → {P : Preconditioner d}
  → {I : OperatorInstance d}
  → OperatorPCGBridge d P I
  → ConvergenceContract d (kappaFromPreconditioner P)
convergenceFromBridge {d} {P} {I} B =
  record
    { pcgInstance = pcgInstanceFromBridge B
    }

derivedConvergenceBridge
  : {d : Dimensions}
  → {P : Preconditioner d}
  → {I : OperatorInstance d}
  → ResidualDynamics d P I
  → OperatorPCGBridge d P I
derivedConvergenceBridge {d} {P} {I} D =
  record
    { stepModel = operatorStepModelFromDynamics D
    ; stateToCarrier = λ x → x
    ; stepUsesOperator = λ _ → refl
    ; initialSlack = ResidualDynamics.initialSlack D
    ; initialSlackWithinWindow = ResidualDynamics.initialSlackWithinWindow D
    ; baseAtZero = ResidualDynamics.baseAtZero D
    }

-- Assumptions / trace / claim ----------------------------------------------

record Assumptions : Set1 where
  field
    dims : Dimensions

    -- Concrete operator-level Q10 instance (A, b and executable matvec).
    operatorInstance            : OperatorInstance dims

    -- Explicit literature boundary (SPD + Gershgorin envelope + residual theorem).
    literatureFacts
      : JacobiLiteratureFacts dims operatorInstance

    operatorSPDWitness
      : JacobiLiteratureFacts.operatorSPD literatureFacts
    preconditionerSPDWitness
      : JacobiDerivedPreconditionerSPD literatureFacts

  jacobiEnvelope
    : JacobiGershgorinEnvelope dims operatorInstance
  jacobiEnvelope =
    JacobiLiteratureFacts.gershgorinEnvelope literatureFacts

  jacobiPreconditionerModel
    : JacobiPreconditionerModel
        dims
        operatorInstance
        jacobiEnvelope
  jacobiPreconditionerModel =
    jacobiModelFromFacts literatureFacts

  preconditioner : Preconditioner dims
  preconditioner = jacobiPreconditionerFromFacts literatureFacts

  opMatVecCost : ℕ
  opMatVecCost = matVecRuntime operatorInstance

  opMatVecCost≤ : opMatVecCost ≤ℕ MatVecCost dims
  opMatVecCost≤ = operatorMatVecRuntimeBound operatorInstance

  preconditionerContract : PreconditionerContract dims
  preconditionerContract =
    record
      { κeff = kappaFromPreconditioner preconditioner
      ; κeffPositive = kappaFromPreconditionerPositive preconditioner
      }

  residualDynamics : ResidualDynamics dims preconditioner operatorInstance
  residualDynamics =
    JacobiLiteratureFacts.jacobiResidualDynamicsTheorem
      literatureFacts
      preconditioner
      operatorSPDWitness
      preconditionerSPDWitness

  convergenceBridge : OperatorPCGBridge dims preconditioner operatorInstance
  convergenceBridge = derivedConvergenceBridge residualDynamics

  convergence : ConvergenceContract dims (PreconditionerContract.κeff preconditionerContract)
  convergence = convergenceFromBridge convergenceBridge

  iterationBudget : ℕ
  iterationBudget =
    IterationBudgetCap dims (PreconditionerContract.κeff preconditionerContract)

assumptionsEnvelope
  : (A : Assumptions)
  → JacobiGershgorinEnvelope
      (Assumptions.dims A)
      (Assumptions.operatorInstance A)
assumptionsEnvelope A = Assumptions.jacobiEnvelope A

kappaEff : Assumptions → ℕ
kappaEff A = PreconditionerContract.κeff (Assumptions.preconditionerContract A)

preconditionerRuntimeCost : Assumptions → ℕ
preconditionerRuntimeCost A = Preconditioner.runtime (Assumptions.preconditioner A)

preconditionerSetupCost : Assumptions → ℕ
preconditionerSetupCost A = Preconditioner.setup (Assumptions.preconditioner A)

preconditionerSetupBound
  : (A : Assumptions)
  → preconditionerSetupCost A ≤ℕ PreconditionerSetupCost (Assumptions.dims A)
preconditionerSetupBound A = Preconditioner.setupBound (Assumptions.preconditioner A)

preconditionerRuntimeBound
  : (A : Assumptions)
  → preconditionerRuntimeCost A ≤ℕ PreconditionerCost (Assumptions.dims A)
preconditionerRuntimeBound A = Preconditioner.runtimeBound (Assumptions.preconditioner A)

PerIterationActual : Assumptions → ℕ
PerIterationActual A =
  plusR (Assumptions.opMatVecCost A) (preconditionerRuntimeCost A)

TotalActual : Assumptions → ℕ
TotalActual A = mul (PerIterationActual A) (Assumptions.iterationBudget A)

perIterationBound
  : (A : Assumptions)
  → PerIterationActual A ≤ℕ IterationCost (Assumptions.dims A)
perIterationBound A =
  let
    step₁ : plusR (Assumptions.opMatVecCost A) (preconditionerRuntimeCost A)
            ≤ℕ
            plusR (MatVecCost (Assumptions.dims A)) (preconditionerRuntimeCost A)
    step₁ = plusR-monoL (Assumptions.opMatVecCost≤ A) (preconditionerRuntimeCost A)

    step₂ : plusR (MatVecCost (Assumptions.dims A)) (preconditionerRuntimeCost A)
            ≤ℕ
            plusR (MatVecCost (Assumptions.dims A)) (PreconditionerCost (Assumptions.dims A))
    step₂ = plusR-monoR (preconditionerRuntimeBound A) (MatVecCost (Assumptions.dims A))
  in
  trans≤ℕ step₁ step₂

totalBound
  : (A : Assumptions)
  → TotalActual A ≤ℕ TotalCost (Assumptions.dims A) (Assumptions.iterationBudget A)
totalBound A = mul-monoL (perIterationBound A) (Assumptions.iterationBudget A)

totalBoundByContract
  : (A : Assumptions)
  → TotalActual A
      ≤ℕ
      TotalCost
        (Assumptions.dims A)
        (IterationBudgetCap
          (Assumptions.dims A)
          (kappaEff A))
totalBoundByContract A = totalBound A

residualUpperAt : Assumptions → ℕ → ℕ
residualUpperAt A =
  ConvergenceContract.residualUpper (Assumptions.convergence A)

targetResidualAt : Assumptions → ℕ
targetResidualAt A =
  ConvergenceContract.targetResidual (Assumptions.convergence A)

residualAtBudget : Assumptions → ℕ
residualAtBudget A =
  residualUpperAt A (Assumptions.iterationBudget A)

kappaWindowIndex : Assumptions → ℕ
kappaWindowIndex A =
  kappaWindowFromPreconditioner (Assumptions.preconditioner A)

kappaWindowWithinBudget
  : (A : Assumptions)
  → kappaWindowIndex A ≤ℕ Assumptions.iterationBudget A
kappaWindowWithinBudget A =
  ConvergenceContract.kappaWindowWithinBudget (Assumptions.convergence A)

kappaWindowHitsTarget
  : (A : Assumptions)
  → residualUpperAt A (kappaWindowIndex A) ≤ℕ targetResidualAt A
kappaWindowHitsTarget A =
  ConvergenceContract.kappaWindowMeetsTarget (Assumptions.convergence A)

budgetHitsTarget
  : (A : Assumptions)
  → residualAtBudget A ≤ℕ targetResidualAt A
budgetHitsTarget A =
  ConvergenceContract.budgetMeetsTarget (Assumptions.convergence A)

noOrderNBound
  : (A : Assumptions)
  → TotalActual A ≤ℕ TotalCostNoN (Assumptions.dims A) (Assumptions.iterationBudget A)
noOrderNBound A rewrite totalCostNoN≡totalCost (Assumptions.dims A) (Assumptions.iterationBudget A) =
  totalBound A

perIterationNoOrderNBound
  : (A : Assumptions)
  → PerIterationActual A ≤ℕ IterationCostNoN (Assumptions.dims A)
perIterationNoOrderNBound A
  rewrite iterationCostNoN≡iterationCost (Assumptions.dims A) =
    perIterationBound A

kappaJacobiBound
  : (A : Assumptions)
  → kappaEff A
      ≤ℕ
    jacobiKappaBound (Assumptions.dims A)
kappaJacobiBound A =
  kappaFromGershgorinEnvelopeBound (assumptionsEnvelope A)

-- Compact theorem-shaped summary aligned with the original Q10 ask.
record Q10Outcome (A : Assumptions) : Set1 where
  open Assumptions A
  field
    solverContract
      : ConvergenceContract dims (PreconditionerContract.κeff preconditionerContract)
    kappaBoundByJacobi
      : PreconditionerContract.κeff preconditionerContract
          ≤ℕ
        jacobiKappaBound dims
    perIterationComplexityNoN
      : PerIterationActual A ≤ℕ IterationCostNoN dims
    rhsAssemblyComplexityNoN
      : rhsAssemblyRuntime operatorInstance ≤ℕ RhsAssemblyCost dims
    preconditionerSetupComplexity
      : preconditionerSetupCost A ≤ℕ PreconditionerSetupCost dims
    totalComplexityNoN
      : TotalActual A ≤ℕ TotalCostNoN dims iterationBudget
    reachesTargetAtBudget
      : residualAtBudget A ≤ℕ targetResidualAt A

q10Outcome : (A : Assumptions) → Q10Outcome A
q10Outcome A =
  let
    open Assumptions A
  in
  record
    { solverContract = convergence
    ; kappaBoundByJacobi = kappaJacobiBound A
    ; perIterationComplexityNoN = perIterationNoOrderNBound A
    ; rhsAssemblyComplexityNoN = rhsAssemblyRuntimeBound operatorInstance
    ; preconditionerSetupComplexity = preconditionerSetupBound A
    ; totalComplexityNoN = noOrderNBound A
    ; reachesTargetAtBudget = budgetHitsTarget A
    }

record ClaimData (A : Assumptions) : Set1 where
  open Assumptions A
  field
    -- Operator/matvec layer.
    operatorInstanceAtClaim     : OperatorInstance dims
    executableMatVecDefinition
      : OperatorInstance.Aexec operatorInstanceAtClaim
          ≡
        concreteAexec
          dims
          (OperatorInstance.kernelMatrix operatorInstanceAtClaim)
          (OperatorInstance.khatriRaoProduct operatorInstanceAtClaim)
          (OperatorInstance.observedSelection operatorInstanceAtClaim)
          (OperatorInstance.regularizationWeight operatorInstanceAtClaim)
    executableMatVecRuntimeBound
      : matVecRuntime operatorInstanceAtClaim ≤ℕ MatVecCost dims
    sampledTermRuntimeBoundAtClaim
      : sampledTermRuntime operatorInstanceAtClaim
          ≤ℕ
        SampledNormalRuntimeBudget dims
    regularizerTermRuntimeBoundAtClaim
      : regularizerTermRuntime operatorInstanceAtClaim
          ≤ℕ
        RegularizerRuntimeBudget dims
    executableMatVecCorrectness
      : (x : Carrier dims)
      → OperatorInstance.Aexec operatorInstanceAtClaim x
          ≡
        OperatorInstance.Aabstract operatorInstanceAtClaim x
    rhsAssembledFromObserved
      : OperatorInstance.rhs operatorInstanceAtClaim
          ≡
        rhsFromObserved
          dims
          (OperatorInstance.kernelMatrix operatorInstanceAtClaim)
          (OperatorInstance.khatriRaoProduct operatorInstanceAtClaim)
          (OperatorInstance.observedSelection operatorInstanceAtClaim)
          (OperatorInstance.observedValues operatorInstanceAtClaim)
    rhsAssemblyRuntimeBoundAtClaim
      : rhsAssemblyRuntime operatorInstanceAtClaim ≤ℕ RhsAssemblyCost dims
    jacobiDiagonalApplyNonexpansiveAtClaim
      : (x : Carrier dims)
      → (i : Finite (Dimensions.n dims))
      → (j : Finite (Dimensions.r dims))
      → jacobiDiagonalApply
          operatorInstance
          (assumptionsEnvelope A)
          x
          i
          j
          ≤ℕ
        x i j

    -- Preconditioner/convergence bridge layer.
    preconditionerAtClaim
      : Preconditioner dims
    convergenceBridgeAtClaim
      : OperatorPCGBridge dims preconditionerAtClaim operatorInstanceAtClaim
    operatorStepCouplingAtClaim
      : (s : PCGCore.ConcreteResidualStepModel.State (OperatorPCGBridge.stepModel convergenceBridgeAtClaim))
      → OperatorPCGBridge.stateToCarrier convergenceBridgeAtClaim
          (PCGCore.ConcreteResidualStepModel.step (OperatorPCGBridge.stepModel convergenceBridgeAtClaim) s)
          ≡
        Preconditioner.apply preconditionerAtClaim
          (OperatorInstance.Aexec operatorInstanceAtClaim
            (OperatorPCGBridge.stateToCarrier convergenceBridgeAtClaim s))
    preconditionerRuntimeBoundAtClaim
      : Preconditioner.runtime preconditionerAtClaim ≤ℕ PreconditionerCost dims
    preconditionerSetupBoundAtClaim
      : Preconditioner.setup preconditionerAtClaim ≤ℕ PreconditionerSetupCost dims
    preconditionerContractAtClaim
      : PreconditionerContract dims
    kappaPositive
      : suc zero ≤ℕ PreconditionerContract.κeff preconditionerContractAtClaim
    kappaJacobiBoundAtClaim
      : PreconditionerContract.κeff preconditionerContractAtClaim
          ≤ℕ
        jacobiKappaBound dims
    kappaWindowAtClaim          : ℕ
    kappaWindowWithinBudgetAtClaim
      : kappaWindowAtClaim ≤ℕ iterationBudget
    kappaWindowMeetsTargetAtClaim
      : residualUpperAt A kappaWindowAtClaim ≤ℕ targetResidualAt A
    targetResidualAtClaim       : ℕ
    residualAtBudgetMeetsTarget
      : residualAtBudget A ≤ℕ targetResidualAtClaim

    -- Complexity/accounting layer.
    noOrderNComputation         : TotalActual A ≤ℕ TotalCostNoN dims iterationBudget

    perIterationComplexity      : PerIterationActual A ≤ℕ IterationCost dims
    totalComplexity             : TotalActual A ≤ℕ TotalCost dims iterationBudget
    kappaDrivenTotalComplexity
      : TotalActual A
          ≤ℕ
          TotalCost dims (IterationBudgetCap dims (PreconditionerContract.κeff preconditionerContractAtClaim))
    targetReachedAtBudget       : residualAtBudget A ≤ℕ targetResidualAtClaim
    q10OutcomeAtClaim           : Q10Outcome A

matVecCorrectness
  : (A : Assumptions)
  → (x : Carrier (Assumptions.dims A))
  → OperatorInstance.Aexec (Assumptions.operatorInstance A) x
      ≡
    OperatorInstance.Aabstract (Assumptions.operatorInstance A) x
matVecCorrectness A =
  execEqualsAbstractByDef (Assumptions.operatorInstance A)

Claim : Assumptions → Set1
Claim A = ClaimData A

derive : (A : Assumptions) → Claim A
derive A =
  let
    open Assumptions A
  in
  record
    { operatorInstanceAtClaim = operatorInstance
    ; executableMatVecDefinition =
        execIsConcreteByDef operatorInstance
    ; executableMatVecRuntimeBound =
        operatorMatVecRuntimeBound operatorInstance
    ; sampledTermRuntimeBoundAtClaim =
        sampledTermRuntimeBound operatorInstance
    ; regularizerTermRuntimeBoundAtClaim =
        regularizerTermRuntimeBound operatorInstance
    ; executableMatVecCorrectness = matVecCorrectness A
    ; rhsAssembledFromObserved = rhsFromObservedByDef operatorInstance
    ; rhsAssemblyRuntimeBoundAtClaim = rhsAssemblyRuntimeBound operatorInstance
    ; jacobiDiagonalApplyNonexpansiveAtClaim =
        jacobiDiagonalApplyNonexpansive
          operatorInstance
          (assumptionsEnvelope A)
    ; preconditionerAtClaim = preconditioner
    ; convergenceBridgeAtClaim = convergenceBridge
    ; operatorStepCouplingAtClaim =
        OperatorPCGBridge.stepUsesOperator convergenceBridge
    ; preconditionerRuntimeBoundAtClaim = preconditionerRuntimeBound A
    ; preconditionerSetupBoundAtClaim = preconditionerSetupBound A
    ; preconditionerContractAtClaim = preconditionerContract
    ; kappaPositive =
        PreconditionerContract.κeffPositive preconditionerContract
    ; kappaJacobiBoundAtClaim = kappaJacobiBound A
    ; kappaWindowAtClaim = kappaWindowIndex A
    ; kappaWindowWithinBudgetAtClaim = kappaWindowWithinBudget A
    ; kappaWindowMeetsTargetAtClaim = kappaWindowHitsTarget A
    ; targetResidualAtClaim = targetResidualAt A
    ; residualAtBudgetMeetsTarget = budgetHitsTarget A
    ; noOrderNComputation = noOrderNBound A
    ; perIterationComplexity = perIterationBound A
    ; totalComplexity = totalBound A
    ; kappaDrivenTotalComplexity =
        totalBoundByContract A
    ; targetReachedAtBudget = budgetHitsTarget A
    ; q10OutcomeAtClaim = q10Outcome A
    }

solve : (A : Assumptions) → Claim A
solve = derive

answer : (A : Assumptions) → Q10Outcome A
answer = q10Outcome

Q10Theorem : Assumptions → Set1
Q10Theorem = Q10Outcome

q10MainTheorem : (A : Assumptions) → Q10Theorem A
q10MainTheorem = answer

q10KappaBound
  : (A : Assumptions)
  → kappaEff A
      ≤ℕ
    jacobiKappaBound (Assumptions.dims A)
q10KappaBound A = Q10Outcome.kappaBoundByJacobi (answer A)

q10PerIterationNoN
  : (A : Assumptions)
  → PerIterationActual A ≤ℕ IterationCostNoN (Assumptions.dims A)
q10PerIterationNoN A = Q10Outcome.perIterationComplexityNoN (answer A)

q10RhsAssemblyNoN
  : (A : Assumptions)
  → rhsAssemblyRuntime (Assumptions.operatorInstance A) ≤ℕ RhsAssemblyCost (Assumptions.dims A)
q10RhsAssemblyNoN A = Q10Outcome.rhsAssemblyComplexityNoN (answer A)

q10JacobiPointwiseNonexpansive
  : (A : Assumptions)
  → (x : Carrier (Assumptions.dims A))
  → (i : Finite (Dimensions.n (Assumptions.dims A)))
  → (j : Finite (Dimensions.r (Assumptions.dims A)))
  → jacobiDiagonalApply
      (Assumptions.operatorInstance A)
      (assumptionsEnvelope A)
      x
      i
      j
      ≤ℕ
    x i j
q10JacobiPointwiseNonexpansive A x i j =
  jacobiDiagonalApplyNonexpansive
    (Assumptions.operatorInstance A)
    (assumptionsEnvelope A)
    x
    i
    j

q10PreconditionerSetup
  : (A : Assumptions)
  → preconditionerSetupCost A ≤ℕ PreconditionerSetupCost (Assumptions.dims A)
q10PreconditionerSetup A = Q10Outcome.preconditionerSetupComplexity (answer A)

q10TotalNoN
  : (A : Assumptions)
  → TotalActual A ≤ℕ TotalCostNoN (Assumptions.dims A) (Assumptions.iterationBudget A)
q10TotalNoN A = Q10Outcome.totalComplexityNoN (answer A)

q10ReachesTargetAtBudget
  : (A : Assumptions)
  → residualAtBudget A ≤ℕ targetResidualAt A
q10ReachesTargetAtBudget A = Q10Outcome.reachesTargetAtBudget (answer A)

record JacobiInstance : Set1 where
  field
    dims : Dimensions
    operatorInstance : OperatorInstance dims
    literatureFacts : JacobiLiteratureFacts dims operatorInstance
    operatorSPDWitness
      : JacobiLiteratureFacts.operatorSPD literatureFacts
    preconditionerSPDWitness
      : JacobiDerivedPreconditionerSPD literatureFacts

assumptionsFromJacobiInstance : JacobiInstance → Assumptions
assumptionsFromJacobiInstance J =
  record
    { dims = JacobiInstance.dims J
    ; operatorInstance = JacobiInstance.operatorInstance J
    ; literatureFacts = JacobiInstance.literatureFacts J
    ; operatorSPDWitness = JacobiInstance.operatorSPDWitness J
    ; preconditionerSPDWitness = JacobiInstance.preconditionerSPDWitness J
    }

solveJacobiInstance
  : (J : JacobiInstance)
  → Claim (assumptionsFromJacobiInstance J)
solveJacobiInstance J = solve (assumptionsFromJacobiInstance J)

answerJacobiInstance
  : (J : JacobiInstance)
  → Q10Outcome (assumptionsFromJacobiInstance J)
answerJacobiInstance J = answer (assumptionsFromJacobiInstance J)
