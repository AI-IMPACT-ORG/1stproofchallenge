{-
Proposal for an answer for Q10 of the 1stproof challenge
Copyright (C) 2026 AI.IMPACT GmbH
SPDX-License-Identifier: GPL-3.0-only
-}

{-# OPTIONS --safe #-}
module FirstProof.Q10.Q10BuiltinPrelude where

open import Agda.Primitive public using (Level; lzero; _⊔_)
open import Agda.Builtin.Nat public using (Nat; zero; suc)
open import Agda.Builtin.Bool public using (Bool; true; false)
open import Agda.Builtin.Equality public using (_≡_; refl)
open import Agda.Builtin.Sigma public using (Σ; _,_; fst; snd)
open import Agda.Builtin.Unit public using (⊤; tt)

------------------------------------------------------------------------
-- Minimal Σ-based products and sums

infixr 4 _⊎_
data _⊎_ {a b : Level} (A : Set a) (B : Set b) : Set (a ⊔ b) where
  inj₁ : A → A ⊎ B
  inj₂ : B → A ⊎ B

infixr 2 _×_
_×_ : ∀ {a b : Level} → Set a → Set b → Set (a ⊔ b)
A × B = Σ A (λ _ → B)

proj₁ : ∀ {a b : Level} {A : Set a} {B : A → Set b} → Σ A B → A
proj₁ = fst

proj₂ : ∀ {a b : Level} {A : Set a} {B : A → Set b} → (p : Σ A B) → B (proj₁ p)
proj₂ = snd

------------------------------------------------------------------------
-- Core alias used throughout Q10

ℕ = Nat

------------------------------------------------------------------------
-- Equality helpers

sym : ∀ {a : Level} {A : Set a} {x y : A} → x ≡ y → y ≡ x
sym refl = refl

subst
  : ∀ {a b : Level}
  → {A : Set a}
  → (P : A → Set b)
  → {x y : A}
  → x ≡ y
  → P x
  → P y
subst P refl px = px

------------------------------------------------------------------------
-- Nat order

infix 4 _≤ℕ_
data _≤ℕ_ : ℕ → ℕ → Set where
  z≤n : ∀ {n} → zero ≤ℕ n
  s≤s : ∀ {m n} → m ≤ℕ n → suc m ≤ℕ suc n

≤ℕ-refl : ∀ {n} → n ≤ℕ n
≤ℕ-refl {zero} = z≤n
≤ℕ-refl {suc n} = s≤s ≤ℕ-refl

trans≤ℕ : ∀ {a b c} → a ≤ℕ b → b ≤ℕ c → a ≤ℕ c
trans≤ℕ z≤n _ = z≤n
trans≤ℕ (s≤s ab) (s≤s bc) = s≤s (trans≤ℕ ab bc)

dec≤ℕ : (a b : ℕ) → (a ≤ℕ b) ⊎ ⊤
dec≤ℕ zero b = inj₁ z≤n
dec≤ℕ (suc a) zero = inj₂ tt
dec≤ℕ (suc a) (suc b) with dec≤ℕ a b
... | inj₁ a≤b = inj₁ (s≤s a≤b)
... | inj₂ _ = inj₂ tt

------------------------------------------------------------------------
-- Nat arithmetic and monotonicity lemmas used by Q10

plusR : ℕ → ℕ → ℕ
plusR n zero = n
plusR n (suc m) = suc (plusR n m)

mul : ℕ → ℕ → ℕ
mul n zero = zero
mul n (suc m) = plusR n (mul n m)

≤ℕ-step : ∀ {a b} → a ≤ℕ b → a ≤ℕ suc b
≤ℕ-step z≤n = z≤n
≤ℕ-step (s≤s a≤b) = s≤s (≤ℕ-step a≤b)

lePlusR : (a b : ℕ) → a ≤ℕ plusR a b
lePlusR a zero = ≤ℕ-refl
lePlusR a (suc b) = ≤ℕ-step (lePlusR a b)

plusR-monoL : ∀ {a b} → a ≤ℕ b → (c : ℕ) → plusR a c ≤ℕ plusR b c
plusR-monoL a≤b zero = a≤b
plusR-monoL a≤b (suc c) = s≤s (plusR-monoL a≤b c)

plusR-monoR : ∀ {b c} → b ≤ℕ c → (a : ℕ) → plusR a b ≤ℕ plusR a c
plusR-monoR z≤n a = lePlusR a _
plusR-monoR (s≤s b≤c) a = s≤s (plusR-monoR b≤c a)

plusR-mono₂
  : ∀ {a b c d}
  → a ≤ℕ b
  → c ≤ℕ d
  → plusR a c ≤ℕ plusR b d
plusR-mono₂ {a} {b} {c} {d} a≤b c≤d =
  trans≤ℕ
    (plusR-monoL a≤b c)
    (plusR-monoR c≤d b)

mul-monoL : ∀ {a b} → a ≤ℕ b → (c : ℕ) → mul a c ≤ℕ mul b c
mul-monoL a≤b zero = z≤n
mul-monoL a≤b (suc c) = plusR-mono₂ a≤b (mul-monoL a≤b c)

mul-monoR : ∀ {a b} → a ≤ℕ b → (c : ℕ) → mul c a ≤ℕ mul c b
mul-monoR z≤n c = z≤n
mul-monoR (s≤s a≤b) c = plusR-monoR (mul-monoR a≤b c) c

mul-mono₂
  : ∀ {a b c d}
  → a ≤ℕ b
  → c ≤ℕ d
  → mul a c ≤ℕ mul b d
mul-mono₂ {a} {b} {c} {d} a≤b c≤d =
  trans≤ℕ
    (mul-monoL a≤b c)
    (mul-monoR c≤d b)
