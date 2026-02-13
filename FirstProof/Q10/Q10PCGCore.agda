{-
Proposal for an answer for Q10 of the 1stproof challenge
Copyright (C) 2026 AI.IMPACT GmbH
SPDX-License-Identifier: GPL-3.0-only
-}

{-# OPTIONS --safe #-}
module FirstProof.Q10.Q10PCGCore where

-- Minimal PCG convergence core used by Q10.
--
-- The idea: certify a residual upper bound by a target plus a slack profile.
-- If the slack profile is zero at the κ-window, target attainment follows.

open import FirstProof.Q10.Q10BuiltinPrelude

iterate : {S : Set} → (S → S) → ℕ → S → S
iterate step zero s = s
iterate step k s with k
... | zero = s
... | suc k' = step (iterate step k' s)

record WindowResidualModel (κeff r : ℕ) : Set1 where
  field
    residualUpper : ℕ → ℕ
    targetResidual : ℕ
    slackProfile : ℕ → ℕ
    slackAtWindowZero : slackProfile (mul κeff r) ≡ zero
    residualBySlack
      : (k : ℕ)
      → residualUpper k ≤ℕ plusR targetResidual (slackProfile k)

-- Canonical slack profile used for contraction certificates:
-- each step decreases slack by at most one until zero.
countdown : ℕ → ℕ → ℕ
countdown zero _ = zero
countdown (suc s) zero = suc s
countdown (suc s) (suc k) = countdown s k

countdown-at-zero : (seed : ℕ) → countdown seed zero ≡ seed
countdown-at-zero zero = refl
countdown-at-zero (suc _) = refl

countdown-zero-when≤
  : {seed steps : ℕ}
  → seed ≤ℕ steps
  → countdown seed steps ≡ zero
countdown-zero-when≤ {seed = zero} {steps} _ = refl
countdown-zero-when≤ {seed = suc s} {steps = zero} ()
countdown-zero-when≤ {seed = suc s} {steps = suc k} (s≤s s≤k) =
  countdown-zero-when≤ {seed = s} {steps = k} s≤k

record SpectralContractionCertificate
  (κeff r : ℕ)
  (residualUpper : ℕ → ℕ)
  (targetResidual : ℕ) : Set1 where
  field
    initialSlack : ℕ
    initialSlackWithinWindow : initialSlack ≤ℕ mul κeff r
    residualByCountdown
      : (k : ℕ)
      → residualUpper k ≤ℕ plusR targetResidual (countdown initialSlack k)

record StepwiseContractionCertificate
  (κeff r : ℕ)
  (residualUpper : ℕ → ℕ)
  (targetResidual : ℕ) : Set1 where
  field
    initialSlack : ℕ
    initialSlackWithinWindow : initialSlack ≤ℕ mul κeff r
    baseAtZero
      : residualUpper zero ≤ℕ plusR targetResidual initialSlack
    stepContraction
      : (k : ℕ)
      → residualUpper k ≤ℕ plusR targetResidual (countdown initialSlack k)
      → residualUpper (suc k) ≤ℕ plusR targetResidual (countdown initialSlack (suc k))

record LocalContractionLaw
  (residualUpper : ℕ → ℕ)
  (targetResidual : ℕ) : Set1 where
  field
    stepAtTarget
      : (k : ℕ)
      → residualUpper k ≤ℕ targetResidual
      → residualUpper (suc k) ≤ℕ targetResidual
    stepConsumesOneCredit
      : (k s : ℕ)
      → residualUpper k ≤ℕ plusR targetResidual (suc s)
      → residualUpper (suc k) ≤ℕ plusR targetResidual s

record ResidualUpdateAlgebra
  (residualUpper : ℕ → ℕ)
  (targetResidual : ℕ) : Set1 where
  field
    update : ℕ → ℕ
    updateMonotone
      : ∀ {a b : ℕ}
      → a ≤ℕ b
      → update a ≤ℕ update b
    residualRecurrence
      : (k : ℕ)
      → residualUpper (suc k) ≡ update (residualUpper k)
    updateAtTarget
      : update targetResidual ≤ℕ targetResidual
    updateConsumesOneCredit
      : (s : ℕ)
      → update (plusR targetResidual (suc s)) ≤ℕ plusR targetResidual s

record ConcreteResidualStepModel : Set1 where
  field
    State : Set
    state0 : State
    step : State → State
    residualNorm : State → ℕ
    targetResidual : ℕ
    update : ℕ → ℕ
    updateMonotone
      : ∀ {a b : ℕ}
      → a ≤ℕ b
      → update a ≤ℕ update b
    stepResidualLaw
      : (s : State)
      → residualNorm (step s) ≡ update (residualNorm s)
    updateAtTarget
      : update targetResidual ≤ℕ targetResidual
    updateConsumesOneCredit
      : (s : ℕ)
      → update (plusR targetResidual (suc s)) ≤ℕ plusR targetResidual s

  residualUpper : ℕ → ℕ
  residualUpper k = residualNorm (iterate step k state0)

  residualRecurrence
    : (k : ℕ)
    → residualUpper (suc k) ≡ update (residualUpper k)
  residualRecurrence k
    rewrite stepResidualLaw (iterate step k state0) =
      refl

updateAlgebraFromConcrete
  : (M : ConcreteResidualStepModel)
  → ResidualUpdateAlgebra
      (ConcreteResidualStepModel.residualUpper M)
      (ConcreteResidualStepModel.targetResidual M)
updateAlgebraFromConcrete M =
  record
    { update = ConcreteResidualStepModel.update M
    ; updateMonotone = ConcreteResidualStepModel.updateMonotone M
    ; residualRecurrence = ConcreteResidualStepModel.residualRecurrence M
    ; updateAtTarget = ConcreteResidualStepModel.updateAtTarget M
    ; updateConsumesOneCredit = ConcreteResidualStepModel.updateConsumesOneCredit M
    }

localFromUpdateAlgebra
  : {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → ResidualUpdateAlgebra residualUpper targetResidual
  → LocalContractionLaw residualUpper targetResidual
localFromUpdateAlgebra {residualUpper} {targetResidual} A =
  record
    { stepAtTarget = stepAtTarget
    ; stepConsumesOneCredit = stepConsumesOneCredit
    }
  where
    stepAtTarget
      : (k : ℕ)
      → residualUpper k ≤ℕ targetResidual
      → residualUpper (suc k) ≤ℕ targetResidual
    stepAtTarget k rk≤target =
      subst
        (λ x → x ≤ℕ targetResidual)
        (sym (ResidualUpdateAlgebra.residualRecurrence A k))
        (trans≤ℕ
          (ResidualUpdateAlgebra.updateMonotone A rk≤target)
          (ResidualUpdateAlgebra.updateAtTarget A))

    stepConsumesOneCredit
      : (k s : ℕ)
      → residualUpper k ≤ℕ plusR targetResidual (suc s)
      → residualUpper (suc k) ≤ℕ plusR targetResidual s
    stepConsumesOneCredit k s rk≤credit =
      subst
        (λ x → x ≤ℕ plusR targetResidual s)
        (sym (ResidualUpdateAlgebra.residualRecurrence A k))
        (trans≤ℕ
          (ResidualUpdateAlgebra.updateMonotone A rk≤credit)
          (ResidualUpdateAlgebra.updateConsumesOneCredit A s))

countdown-zero-stable
  : {seed k : ℕ}
  → countdown seed k ≡ zero
  → countdown seed (suc k) ≡ zero
countdown-zero-stable {seed = zero} {k} _ = refl
countdown-zero-stable {seed = suc seed} {k = zero} ()
countdown-zero-stable {seed = suc seed} {k = suc k} eq =
  countdown-zero-stable {seed = seed} {k = k} eq

countdown-suc-step
  : {seed k s : ℕ}
  → countdown seed k ≡ suc s
  → countdown seed (suc k) ≡ s
countdown-suc-step {seed = zero} {k} ()
countdown-suc-step {seed = suc seed} {k = zero} eq with eq
... | refl = countdown-at-zero seed
countdown-suc-step {seed = suc seed} {k = suc k} eq =
  countdown-suc-step {seed = seed} {k = k} eq

stepContractionFromLocal
  : {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → (seed : ℕ)
  → LocalContractionLaw residualUpper targetResidual
  → (k : ℕ)
  → residualUpper k ≤ℕ plusR targetResidual (countdown seed k)
  → residualUpper (suc k) ≤ℕ plusR targetResidual (countdown seed (suc k))
stepContractionFromLocal {residualUpper} {targetResidual} seed L k p with countdown seed k in eqk
... | zero =
  subst
    (λ x → residualUpper (suc k) ≤ℕ plusR targetResidual x)
    (sym (countdown-zero-stable {seed = seed} {k = k} eqk))
    (LocalContractionLaw.stepAtTarget L k p)
... | suc s =
  subst
    (λ x → residualUpper (suc k) ≤ℕ plusR targetResidual x)
    (sym (countdown-suc-step {seed = seed} {k = k} {s = s} eqk))
    (LocalContractionLaw.stepConsumesOneCredit L k s p)

stepwiseFromLocal
  : {κeff r : ℕ}
  → {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → (seed : ℕ)
  → seed ≤ℕ mul κeff r
  → residualUpper zero ≤ℕ plusR targetResidual seed
  → LocalContractionLaw residualUpper targetResidual
  → StepwiseContractionCertificate κeff r residualUpper targetResidual
stepwiseFromLocal seed seedWithin base L =
  record
    { initialSlack = seed
    ; initialSlackWithinWindow = seedWithin
    ; baseAtZero = base
    ; stepContraction = stepContractionFromLocal seed L
    }

residualByCountdownFromStepwise
  : {κeff r : ℕ}
  → {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → (C : StepwiseContractionCertificate κeff r residualUpper targetResidual)
  → (k : ℕ)
  → residualUpper k
      ≤ℕ
    plusR targetResidual (countdown (StepwiseContractionCertificate.initialSlack C) k)
residualByCountdownFromStepwise C zero
  rewrite countdown-at-zero (StepwiseContractionCertificate.initialSlack C) =
    StepwiseContractionCertificate.baseAtZero C
residualByCountdownFromStepwise C (suc k) =
  StepwiseContractionCertificate.stepContraction C k (residualByCountdownFromStepwise C k)

spectralFromStepwise
  : {κeff r : ℕ}
  → {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → StepwiseContractionCertificate κeff r residualUpper targetResidual
  → SpectralContractionCertificate κeff r residualUpper targetResidual
spectralFromStepwise C =
  record
    { initialSlack = StepwiseContractionCertificate.initialSlack C
    ; initialSlackWithinWindow = StepwiseContractionCertificate.initialSlackWithinWindow C
    ; residualByCountdown = residualByCountdownFromStepwise C
    }

budgetTargetReachedFromStepwise
  : {κeff r n : ℕ}
  → {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → (C : StepwiseContractionCertificate κeff r residualUpper targetResidual)
  → residualUpper (plusR (mul κeff r) n) ≤ℕ targetResidual
budgetTargetReachedFromStepwise {κeff} {r} {n} {residualUpper} {targetResidual} C =
  subst
    (λ x → residualUpper budget ≤ℕ x)
    toTarget
    (SpectralContractionCertificate.residualByCountdown S budget)
  where
    S : SpectralContractionCertificate κeff r residualUpper targetResidual
    S = spectralFromStepwise C

    budget : ℕ
    budget = plusR (mul κeff r) n

    seedWithinBudget
      : SpectralContractionCertificate.initialSlack S ≤ℕ budget
    seedWithinBudget =
      trans≤ℕ
        (SpectralContractionCertificate.initialSlackWithinWindow S)
        (lePlusR (mul κeff r) n)

    seedZeroAtBudget
      : countdown (SpectralContractionCertificate.initialSlack S) budget ≡ zero
    seedZeroAtBudget = countdown-zero-when≤ seedWithinBudget

    toTarget
      : plusR
          targetResidual
          (countdown (SpectralContractionCertificate.initialSlack S) budget)
          ≡
        targetResidual
    toTarget rewrite seedZeroAtBudget = refl

windowModelFromSpectral
  : {κeff r : ℕ}
  → {residualUpper : ℕ → ℕ}
  → {targetResidual : ℕ}
  → SpectralContractionCertificate κeff r residualUpper targetResidual
  → WindowResidualModel κeff r
windowModelFromSpectral {κeff} {r} {residualUpper} {targetResidual} C =
  record
    { residualUpper = residualUpper
    ; targetResidual = targetResidual
    ; slackProfile = countdown (SpectralContractionCertificate.initialSlack C)
    ; slackAtWindowZero =
        countdown-zero-when≤
          (SpectralContractionCertificate.initialSlackWithinWindow C)
    ; residualBySlack = SpectralContractionCertificate.residualByCountdown C
    }

windowTargetReached
  : {κeff r : ℕ}
  → (M : WindowResidualModel κeff r)
  → WindowResidualModel.residualUpper M (mul κeff r)
      ≤ℕ
    WindowResidualModel.targetResidual M
windowTargetReached {κeff} {r} M =
  subst
    (λ x →
      WindowResidualModel.residualUpper M (mul κeff r)
        ≤ℕ
      x)
    toTarget
    (WindowResidualModel.residualBySlack M (mul κeff r))
  where
    toTarget
      : plusR
          (WindowResidualModel.targetResidual M)
          (WindowResidualModel.slackProfile M (mul κeff r))
          ≡
        WindowResidualModel.targetResidual M
    toTarget rewrite WindowResidualModel.slackAtWindowZero M = refl

-- End-to-end generic PCG convergence package.
record PCGInstance (κeff r n : ℕ) : Set1 where
  field
    residualUpper : ℕ → ℕ
    targetResidual : ℕ
    initialSlack : ℕ
    initialSlackWithinWindow : initialSlack ≤ℕ mul κeff r
    baseAtZero : residualUpper zero ≤ℕ plusR targetResidual initialSlack
    updateAlgebra : ResidualUpdateAlgebra residualUpper targetResidual

  localContraction : LocalContractionLaw residualUpper targetResidual
  localContraction = localFromUpdateAlgebra updateAlgebra

  stepwiseCertificate : StepwiseContractionCertificate κeff r residualUpper targetResidual
  stepwiseCertificate =
    stepwiseFromLocal
      initialSlack
      initialSlackWithinWindow
      baseAtZero
      localContraction

  spectralCertificate : SpectralContractionCertificate κeff r residualUpper targetResidual
  spectralCertificate = spectralFromStepwise stepwiseCertificate

  windowModel : WindowResidualModel κeff r
  windowModel = windowModelFromSpectral spectralCertificate

  kappaWindowIndex : ℕ
  kappaWindowIndex = mul κeff r

  iterationBudget : ℕ
  iterationBudget = plusR (mul κeff r) n

  kappaWindowMeetsTarget : residualUpper kappaWindowIndex ≤ℕ targetResidual
  kappaWindowMeetsTarget = windowTargetReached windowModel

  kappaWindowWithinBudget : kappaWindowIndex ≤ℕ iterationBudget
  kappaWindowWithinBudget = lePlusR (mul κeff r) n

  budgetMeetsTarget : residualUpper iterationBudget ≤ℕ targetResidual
  budgetMeetsTarget = budgetTargetReachedFromStepwise {n = n} stepwiseCertificate

pcgInstanceFromConcreteStep
  : {κeff r n : ℕ}
  → (M : ConcreteResidualStepModel)
  → (initialSlack : ℕ)
  → initialSlack ≤ℕ mul κeff r
  → ConcreteResidualStepModel.residualUpper M zero
      ≤ℕ
    plusR (ConcreteResidualStepModel.targetResidual M) initialSlack
  → PCGInstance κeff r n
pcgInstanceFromConcreteStep {κeff} {r} {n} M initialSlack slackWithin baseAtZero =
  record
    { residualUpper = ConcreteResidualStepModel.residualUpper M
    ; targetResidual = ConcreteResidualStepModel.targetResidual M
    ; initialSlack = initialSlack
    ; initialSlackWithinWindow = slackWithin
    ; baseAtZero = baseAtZero
    ; updateAlgebra = updateAlgebraFromConcrete M
    }
