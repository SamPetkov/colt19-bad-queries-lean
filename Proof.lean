import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Real.Archimedean
import Mathlib.Data.ENNReal.Basic
import Mathlib.Data.ENNReal.Inv
import Mathlib.Data.ENNReal.Operations
import Mathlib.Data.ENNReal.Real
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Symmetric
import Mathlib.Analysis.Convex.Function
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Linear
import Mathlib.Analysis.Calculus.FDeriv.Pow
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Topology.Compactness.Compact
import Mathlib.Topology.MetricSpace.ProperSpace.Real
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.NormNum

/-!
# Do Good Algorithms Necessarily Query Bad Points? (COLT 2019 / SolveAll)

Formalization and complete proof for:
R. Ge, P. Jain, S. M. Kakade, R. Kidambi, D. M. Nagaraj, P. Netrapalli,
"Open Problem: Do Good Algorithms Necessarily Query Bad Points?", COLT 2019, PMLR 99:3190-3193,
matching the authoritative SolveAll specification
`colt-2019-do-good-algorithms-necessarily-query-bad-points.md`.

## Main Results

On the unconstrained closed convex domain `W = ℝ^d` (`d ≥ 1`, where `Π_W = id`), for the
canonical stochastic least-squares / quadratic SCO class `InLSClass d μ L D σ` (all
orthogonally diagonalizable symmetric positive-definite Hessians `μ I ≼ H ≼ L I`, `H ≻ 0`,
`‖w*‖₂ ≤ D`, unbiased additive-noise stochastic gradient oracle satisfying Ge et al.'s
Assumption (3) covariance bound `𝔼[⟨∇f(w*; ξ), v⟩²] ≤ σ² ⟨v, H v⟩`):

1. **Unbounded Anytime Query Sub-optimality (Claim (I) & Claim (II), smooth convex `μ = 0`):**
   For every non-adaptive affine algorithm `w_t = b_t + ∑_{j<t} A_{t,j} g_j` (arbitrary
   deterministic vectors `b_t ∈ ℝ^d` and matrices `A_{t,j} ∈ ℝ^{d×d}`), every `C ∈ ℝ`, and
   every `T₀ ∈ ℕ`, there exists `t ≥ T₀` (`t ≥ 1`) such that
   `sup_{P ∈ P_LS(0,L)} 𝔼[F(w_t) - F(w*)] > C · R_t*`,
   and equivalently `limsup_{t→∞} (sup 𝔼[F(w_t) - F(w*)] / R_t*) = ∞ > 1`, where `0 < R_t* < ∞`
   is the information-theoretic minimax rate over all (possibly adaptive, randomized) `t`-query
   first-order algorithms.

2. **Strict `> 1` Separation & Growing-in-`κ` Lower Bound (strongly convex `0 < μ < L`):**
   For every `0 < μ < L` (`κ = L/μ > 1`) and every non-adaptive algorithm:
   - Elementary dimension-free trace bound:
     `limsup_{t→∞} (sup 𝔼[F(w_t) - F(w*)] / R_t*) ≥ 1 + (1 - μ / L)² / 36 > 1`.
   - Hadamard three-lines bound: whenever `limsup < V` (`V ≥ 1`),
     `L / μ ≤ 2 · (2 V d)^(4 V d - 1)`.

3. **Sharpness at the Boundary `κ = 1` (`μ = L`):**
   When `μ = L`, the explicit non-adaptive algorithm `w_t = -(1/L) ∑_{j<t} (1/j) g_j` achieves
   exact variance `σ² d / (2(t-1))` and zero bias for all `t ≥ 2`.
-/

open scoped BigOperators Matrix
open Filter

namespace SolveAll.NonAdaptiveAlgorithmsQueryBadPoints

/-! ## Section 0: Basic Vector and Matrix Helpers -/

/-- Squared Euclidean norm on `Fin d → ℝ`. -/
def normSq {d : ℕ} (v : Fin d → ℝ) : ℝ := ∑ i : Fin d, (v i) ^ 2

/-- Squared Frobenius norm on `Matrix (Fin d) (Fin d) ℝ`. -/
def frobSq {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, (A i j) ^ 2

/-- Continuous linear map `h ↦ ∑ i, g i * h i` representing the Euclidean inner product with `g`. -/
noncomputable def dotCLM {d : ℕ} (g : Fin d → ℝ) : (Fin d → ℝ) →L[ℝ] ℝ :=
  ∑ i : Fin d, g i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i

lemma dotCLM_apply {d : ℕ} (g h : Fin d → ℝ) :
    dotCLM g h = dotProduct g h := by
  simp [dotCLM, dotProduct]

lemma normSq_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ normSq v :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma frobSq_nonneg {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) : 0 ≤ frobSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma normSq_eq_dotProduct {d : ℕ} (v : Fin d → ℝ) : normSq v = dotProduct v v := by
  simp [normSq, dotProduct, sq]

lemma normSq_neg {d : ℕ} (v : Fin d → ℝ) : normSq (-v) = normSq v := by
  simp [normSq]

lemma normSq_smul {d : ℕ} (c : ℝ) (v : Fin d → ℝ) : normSq (c • v) = c ^ 2 * normSq v := by
  simp only [normSq, Pi.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]

lemma normSq_add_normSq_sub {d : ℕ} (a b : Fin d → ℝ) :
    normSq (a - b) + normSq (a + b) = 2 * normSq a + 2 * normSq b := by
  simp only [normSq, Pi.sub_apply, Pi.add_apply, ← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

lemma normSq_single {d : ℕ} (r : Fin d) (c : ℝ) :
    normSq (Pi.single r c : Fin d → ℝ) = c ^ 2 := by
  simp [normSq, Pi.single_apply]

lemma frobSq_eq_sum_col_normSq {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    frobSq A = ∑ r : Fin d, normSq (A *ᵥ Pi.single r (1 : ℝ)) := by
  unfold frobSq normSq
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun i _ => ?_
  simp

/-- Standard Rademacher sign `{false ↦ -1, true ↦ +1}`. -/
def radSign (b : Bool) : ℝ := if b then 1 else -1

lemma radSign_sq (b : Bool) : (radSign b) ^ 2 = 1 := by
  cases b <;> norm_num [radSign]

lemma sum_bool_radSign : ∑ b : Bool, radSign b = 0 := by
  simp [radSign]

/-- Canonical `HasFDerivAt` for the isotropic quadratic plus linear perturbation
`v ↦ (λ / 2) ∑ i (v i - w* i)^2 - ∑ i a i * v i`. -/
lemma hasFDerivAt_quad_sub_linear {d : ℕ} (lam : ℝ) (w_star a : Fin d → ℝ) (w : Fin d → ℝ) :
    HasFDerivAt
      (fun v : Fin d → ℝ => (lam / 2) * ∑ i : Fin d, (v i - w_star i) ^ 2 - ∑ i : Fin d, a i * v i)
      (dotCLM (fun i : Fin d => lam * (w i - w_star i) - a i)) w := by
  have h1 : ∀ i : Fin d,
      HasFDerivAt (fun v : Fin d → ℝ => (lam / 2) * (v i - w_star i) ^ 2 - a i * v i)
        ((lam * (w i - w_star i) - a i) •
          ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i) w := by
    intro i
    have hproj : HasFDerivAt (fun v : Fin d → ℝ => v i)
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i) w :=
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i).hasFDerivAt
    have hsub := hproj.sub_const (w_star i)
    have hpow := hsub.pow 2
    have hmul1 := hpow.const_mul (lam / 2)
    have hmul2 := hproj.const_mul (a i)
    have hdiff := hmul1.sub hmul2
    convert hdiff using 1
    ext h
    simp only [ContinuousLinearMap.sub_apply, ContinuousLinearMap.smul_apply,
      ContinuousLinearMap.proj_apply, smul_eq_mul]
    ring
  have hsum := HasFDerivAt.fun_sum (u := Finset.univ) fun i _ => h1 i
  have hfun : (fun v : Fin d → ℝ =>
      (lam / 2) * ∑ i : Fin d, (v i - w_star i) ^ 2 - ∑ i : Fin d, a i * v i) =
      (fun v : Fin d → ℝ => ∑ i : Fin d, ((lam / 2) * (v i - w_star i) ^ 2 - a i * v i)) := by
    ext v
    rw [Finset.mul_sum, Finset.sum_sub_distrib]
  rw [hfun]
  exact hsum

/-- Convexity of the shifted isotropic quadratic `v ↦ (lam / 2) * normSq (v - w_star) + c`
when `0 ≤ lam`. -/
lemma convexOn_iso_quad {d : ℕ} {lam : ℝ} (hlam : 0 ≤ lam) (w_star : Fin d → ℝ) (c : ℝ) :
    ConvexOn ℝ Set.univ (fun v : Fin d → ℝ => (lam / 2) * normSq (v - w_star) + c) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  simp only [smul_eq_mul, normSq, Pi.add_apply, Pi.sub_apply, Pi.smul_apply]
  have hpt : ∀ i : Fin d,
      (a * x i + b * y i - w_star i) ^ 2 ≤
        a * (x i - w_star i) ^ 2 + b * (y i - w_star i) ^ 2 := by
    intro i
    have hdiff :
        a * (x i - w_star i) ^ 2 + b * (y i - w_star i) ^ 2 -
          (a * x i + b * y i - w_star i) ^ 2 = a * b * (x i - y i) ^ 2 := by
      have : a * x i + b * y i - w_star i =
          a * (x i - w_star i) + b * (y i - w_star i) := by
        calc
          a * x i + b * y i - w_star i = a * x i + b * y i - (a + b) * w_star i := by
            rw [hab, one_mul]
          _ = a * (x i - w_star i) + b * (y i - w_star i) := by ring
      rw [this]
      have h1 : a - a ^ 2 = a * b := by nlinarith
      have h2 : b - b ^ 2 = a * b := by nlinarith
      nlinarith
    have hnn : 0 ≤ a * b * (x i - y i) ^ 2 := by positivity
    linarith
  have hsum : ∑ i : Fin d, (a * x i + b * y i - w_star i) ^ 2 ≤
      a * (∑ i : Fin d, (x i - w_star i) ^ 2) + b * (∑ i : Fin d, (y i - w_star i) ^ 2) := by
    calc
      ∑ i : Fin d, (a * x i + b * y i - w_star i) ^ 2
        ≤ ∑ i : Fin d, (a * (x i - w_star i) ^ 2 + b * (y i - w_star i) ^ 2) :=
          Finset.sum_le_sum fun i _ => hpt i
      _ = a * (∑ i : Fin d, (x i - w_star i) ^ 2) +
          b * (∑ i : Fin d, (y i - w_star i) ^ 2) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have hmul : (lam / 2) * ∑ i : Fin d, (a * x i + b * y i - w_star i) ^ 2 ≤
      (lam / 2) * (a * (∑ i : Fin d, (x i - w_star i) ^ 2) +
        b * (∑ i : Fin d, (y i - w_star i) ^ 2)) :=
    mul_le_mul_of_nonneg_left hsum (by linarith)
  have hc : a * c + b * c = c := by rw [← add_mul, hab, one_mul]
  linarith

/-! ## Section 1: Authoritative Problem Formulation -/

/-- A stochastic convex optimization instance `(F, D)` on `ℝ^d` with finite-support oracle
distribution `D` over `Xi`, sample loss `f(w; ξ)`, genuine sample gradient `∇f(w; ξ)`,
convex expected objective `F(w) = 𝔼_{ξ∼D}[f(w; ξ)]`, and global minimizer `w*`. -/
structure StochConvexProblem (d : ℕ) where
  Xi : Type
  [instFintype : Fintype Xi]
  prob : Xi → ℝ
  prob_nonneg : ∀ ξ, 0 ≤ prob ξ
  prob_sum : ∑ ξ, prob ξ = 1
  f : (Fin d → ℝ) → Xi → ℝ
  grad_f : (Fin d → ℝ) → Xi → (Fin d → ℝ)
  hasFDeriv_f : ∀ ξ w, HasFDerivAt (fun v => f v ξ) (dotCLM (grad_f w ξ)) w
  w_star : Fin d → ℝ
  convex_F : ConvexOn ℝ Set.univ (fun w => ∑ ξ, prob ξ * f w ξ)
  is_minimizer : ∀ w, (∑ ξ, prob ξ * f w_star ξ) ≤ (∑ ξ, prob ξ * f w ξ)

attribute [instance] StochConvexProblem.instFintype

/-- Expected objective `F(w) = 𝔼_{ξ∼D}[f(w; ξ)]`. -/
def StochConvexProblem.F {d : ℕ} (P : StochConvexProblem d) (w : Fin d → ℝ) : ℝ :=
  ∑ ξ : P.Xi, P.prob ξ * P.f w ξ

/-- Expected excess risk `F(w) - F(w*) ≥ 0`. -/
def StochConvexProblem.excess {d : ℕ} (P : StochConvexProblem d) (w : Fin d → ℝ) : ℝ :=
  P.F w - P.F P.w_star

lemma StochConvexProblem.excess_nonneg {d : ℕ} (P : StochConvexProblem d) (w : Fin d → ℝ) :
    0 ≤ P.excess w :=
  sub_nonneg.mpr (P.is_minimizer w)

/-- Expected gradient `∇F(w) = 𝔼_{ξ∼D}[∇f(w; ξ)]`. -/
def StochConvexProblem.grad_F {d : ℕ} (P : StochConvexProblem d) (w : Fin d → ℝ) : Fin d → ℝ :=
  fun i => ∑ ξ : P.Xi, P.prob ξ * P.grad_f w ξ i

/-- Canonical stochastic least-squares / quadratic SCO problem class `P_LS(μ, L, D, σ)`
(Ge et al. COLT 2019, Assumption (3)) on `ℝ^d`:
all orthogonally diagonalizable symmetric positive-definite Hessians `H = Qᵀ diag(eig) Q`
with `0 < eig_i`, `μ ≤ eig_i ≤ L`, minimizer `‖w*‖₂ ≤ D`, and unbiased additive-noise
stochastic gradient `∇f(w; ξ) = H (w - w*) - ε(ξ)` with `𝔼[ε] = 0` and
`𝔼[⟨ε, v⟩²] ≤ σ² ⟨v, H v⟩` for all `v ∈ ℝ^d`. -/
def InLSClass (d : ℕ) (μ L D σ : ℝ) (P : StochConvexProblem d) : Prop :=
  ∃ (H Q : Matrix (Fin d) (Fin d) ℝ) (eig : Fin d → ℝ) (eps : P.Xi → Fin d → ℝ),
    Q.transpose * Q = 1 ∧
    Q * Q.transpose = 1 ∧
    (∀ i, 0 < eig i ∧ μ ≤ eig i ∧ eig i ≤ L) ∧
    H = Q.transpose * Matrix.diagonal eig * Q ∧
    normSq P.w_star ≤ D ^ 2 ∧
    (∀ w, P.excess w = (1 / 2) * dotProduct (w - P.w_star) (H *ᵥ (w - P.w_star))) ∧
    (∀ w ξ, P.grad_f w ξ = H *ᵥ (w - P.w_star) - eps ξ) ∧
    (∀ i, ∑ ξ : P.Xi, P.prob ξ * eps ξ i = 0) ∧
    (∀ v : Fin d → ℝ,
      ∑ ξ : P.Xi, P.prob ξ * (dotProduct (eps ξ) v) ^ 2 ≤ σ ^ 2 * dotProduct v (H *ᵥ v))

/-- Probability of an i.i.d. `t`-step oracle trajectory `ξs : Fin t → P.Xi`. -/
def trajProb {d : ℕ} (P : StochConvexProblem d) (t : ℕ) (ξs : Fin t → P.Xi) : ℝ :=
  ∏ j : Fin t, P.prob (ξs j)

lemma trajProb_nonneg {d : ℕ} (P : StochConvexProblem d) (t : ℕ) (ξs : Fin t → P.Xi) :
    0 ≤ trajProb P t ξs :=
  Finset.prod_nonneg fun j _ => P.prob_nonneg (ξs j)

lemma sum_trajProb {d : ℕ} (P : StochConvexProblem d) (t : ℕ) :
    ∑ ξs : Fin t → P.Xi, trajProb P t ξs = 1 := by
  unfold trajProb
  rw [← Fintype.prod_sum]
  simp [P.prob_sum]

/-- A deterministic adaptive first-order algorithm making `t` oracle queries in `ℝ^d`
and outputting an `F_t`-measurable point `ŵ_t ∈ ℝ^d`. -/
structure FirstOrderAlgorithm (d t : ℕ) where
  query : ∀ k : Fin t, (Fin k.1 → Fin d → ℝ) → (Fin d → ℝ)
  output : (Fin t → Fin d → ℝ) → (Fin d → ℝ)

/-- Observed gradients up to step `n ≤ t` when running `A` on `P` along trajectory `ξs`. -/
def execGrads {d t : ℕ} (A : FirstOrderAlgorithm d t) (P : StochConvexProblem d)
    (ξs : Fin t → P.Xi) : ∀ n : ℕ, n ≤ t → (Fin n → Fin d → ℝ)
  | 0, _ => Fin.elim0
  | n + 1, hn =>
      let prev := execGrads A P ξs n (Nat.le_of_succ_le hn)
      let k : Fin t := ⟨n, hn⟩
      let w_k := A.query k prev
      let g_k := P.grad_f w_k (ξs k)
      Fin.snoc prev g_k

/-- Output `ŵ_t` produced by deterministic algorithm `A` on `P` along trajectory `ξs`. -/
def execOutput {d t : ℕ} (A : FirstOrderAlgorithm d t) (P : StochConvexProblem d)
    (ξs : Fin t → P.Xi) : Fin d → ℝ :=
  A.output (execGrads A P ξs t le_rfl)

/-- Expected excess risk `𝔼[F(ŵ_t) - F(w*)]` of deterministic `t`-query algorithm `A` on `P`. -/
def detAlgoRisk {d t : ℕ} (A : FirstOrderAlgorithm d t) (P : StochConvexProblem d) : ℝ :=
  ∑ ξs : Fin t → P.Xi, trajProb P t ξs * P.excess (execOutput A P ξs)

lemma detAlgoRisk_nonneg {d t : ℕ} (A : FirstOrderAlgorithm d t) (P : StochConvexProblem d) :
    0 ≤ detAlgoRisk A P :=
  Finset.sum_nonneg fun ξs _ => mul_nonneg (trajProb_nonneg P t ξs) (P.excess_nonneg _)

/-- A randomized adaptive `t`-query first-order algorithm (arbitrary countable/discrete
probability mixture of deterministic adaptive `t`-query algorithms). -/
structure RandFirstOrderAlgorithm (d t : ℕ) where
  Seed : Type
  weight : Seed → ENNReal
  weight_sum : ∑' s : Seed, weight s = 1
  algo : Seed → FirstOrderAlgorithm d t

/-- Expected excess risk of a randomized `t`-query algorithm `A` on `P` in `ℝ≥0∞`. -/
noncomputable def randAlgoRisk {d t : ℕ} (A : RandFirstOrderAlgorithm d t)
    (P : StochConvexProblem d) : ENNReal :=
  ∑' s : A.Seed, A.weight s * ENNReal.ofReal (detAlgoRisk (A.algo s) P)

/-- Deterministic embedding of a `FirstOrderAlgorithm` as a `RandFirstOrderAlgorithm`. -/
def FirstOrderAlgorithm.toRand {d t : ℕ} (A : FirstOrderAlgorithm d t) :
    RandFirstOrderAlgorithm d t where
  Seed := Unit
  weight := fun _ => 1
  weight_sum := by simp
  algo := fun _ => A

lemma randAlgoRisk_toRand {d t : ℕ} (A : FirstOrderAlgorithm d t) (P : StochConvexProblem d) :
    randAlgoRisk A.toRand P = ENNReal.ofReal (detAlgoRisk A P) := by
  simp [randAlgoRisk, FirstOrderAlgorithm.toRand]

/-- Minimax expected excess-risk rate `R_t* := inf_A sup_{P ∈ C} 𝔼[F(ŵ_t) - F(w*)]`
after `t` oracle calls, over all randomized adaptive `t`-query algorithms. -/
noncomputable def minimaxRate (d : ℕ) (C : StochConvexProblem d → Prop) (t : ℕ) : ENNReal :=
  ⨅ A : RandFirstOrderAlgorithm d t, ⨆ (P : StochConvexProblem d) (_ : C P), randAlgoRisk A P

/-- A non-adaptive first-order algorithm on `W = ℝ^d`: deterministic vectors `b_k ∈ ℝ^d` and
deterministic matrices `A_{k, j} ∈ ℝ^{d×d}` such that the `(k+1)`-th query is
`w_k = b_k + ∑_{j < k} A_{k, j} g_j`. -/
structure NonAdaptiveAlgorithm (d : ℕ) where
  b : ℕ → Fin d → ℝ
  A : ℕ → ℕ → Matrix (Fin d) (Fin d) ℝ

/-- Query point `w_k` (0-based, i.e., the `(k+1)`-th query) of a non-adaptive algorithm on `P`
given past noise realizations `ξs : ℕ → P.Xi`. -/
def nonAdaptiveQuery {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    (ξs : ℕ → P.Xi) : ℕ → Fin d → ℝ
  | k =>
      alg.b k + ∑ j : Fin k,
        alg.A k j.1 *ᵥ P.grad_f (nonAdaptiveQuery alg P ξs j.1) (ξs j.1)
termination_by k => k

lemma nonAdaptiveQuery_eq {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    (ξs : ℕ → P.Xi) (k : ℕ) :
    nonAdaptiveQuery alg P ξs k =
      alg.b k + ∑ j ∈ Finset.range k,
        alg.A k j *ᵥ P.grad_f (nonAdaptiveQuery alg P ξs j) (ξs j) := by
  rw [nonAdaptiveQuery]
  congr 1
  rw [Fin.sum_univ_eq_sum_range (fun j =>
    alg.A k j *ᵥ P.grad_f (nonAdaptiveQuery alg P ξs j) (ξs j))]

/-- `nonAdaptiveQuery alg P ξs k` depends only on `ξs j` for `j < k`. -/
lemma nonAdaptiveQuery_congr {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    {ξs₁ ξs₂ : ℕ → P.Xi} :
    ∀ k : ℕ, (∀ j < k, ξs₁ j = ξs₂ j) →
      nonAdaptiveQuery alg P ξs₁ k = nonAdaptiveQuery alg P ξs₂ k := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
      intro hξ
      rw [nonAdaptiveQuery_eq, nonAdaptiveQuery_eq]
      congr 1
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjk : j < k := Finset.mem_range.mp hj
      rw [hξ j hjk, ih j hjk (fun i hi => hξ i (lt_trans hi hjk))]

/-- Extend a finite trajectory `ξs : Fin k → α` to `ℕ → α` using a default element when `k > 0`,
or directly compute `nonAdaptiveQuery` using `Fin k → P.Xi`. -/
def nonAdaptiveQueryFin {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    {k : ℕ} (ξs : Fin k → P.Xi) : ∀ m : ℕ, m ≤ k → Fin d → ℝ
  | m, hm =>
      alg.b m + ∑ j : Fin m,
        alg.A m j.1 *ᵥ P.grad_f
          (nonAdaptiveQueryFin alg P ξs j.1 (le_trans (Nat.le_of_lt j.2) hm))
          (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩)
termination_by m => m

lemma nonAdaptiveQueryFin_eq {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    {k : ℕ} (ξs : Fin k → P.Xi) (m : ℕ) (hm : m ≤ k) :
    nonAdaptiveQueryFin alg P ξs m hm =
      alg.b m + ∑ j : Fin m,
        alg.A m j.1 *ᵥ P.grad_f
          (nonAdaptiveQueryFin alg P ξs j.1 (le_trans (Nat.le_of_lt j.2) hm))
          (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) := by
  rw [nonAdaptiveQueryFin]

lemma nonAdaptiveQueryFin_eq_inf {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    {k : ℕ} (ξs : ℕ → P.Xi) :
    ∀ (m : ℕ) (hm : m ≤ k),
      nonAdaptiveQueryFin alg P (fun j : Fin k => ξs j.1) m hm =
        nonAdaptiveQuery alg P ξs m := by
  intro m
  induction m using Nat.strong_induction_on with
  | h m ih =>
      intro hm
      rw [nonAdaptiveQueryFin_eq, nonAdaptiveQuery]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [ih j.1 j.2 (le_trans (Nat.le_of_lt j.2) hm)]

/-- Expected excess risk `𝔼[F(w_t) - F(w*)]` of the `t`-th query (`t ≥ 1`, index `t - 1`)
of a non-adaptive algorithm `alg` on `P`. -/
def nonAdaptiveQueryRisk {d : ℕ} (alg : NonAdaptiveAlgorithm d) (P : StochConvexProblem d)
    (t : ℕ) : ℝ :=
  ∑ ξs : Fin (t - 1) → P.Xi,
    trajProb P (t - 1) ξs * P.excess (nonAdaptiveQueryFin alg P ξs (t - 1) le_rfl)

lemma nonAdaptiveQueryRisk_nonneg {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    (P : StochConvexProblem d) (t : ℕ) : 0 ≤ nonAdaptiveQueryRisk alg P t :=
  Finset.sum_nonneg fun ξs _ => mul_nonneg (trajProb_nonneg P (t - 1) ξs) (P.excess_nonneg _)

/-- Worst-case expected excess risk `sup_{P ∈ C} 𝔼[F(w_t) - F(w*)]` in `ℝ≥0∞`. -/
noncomputable def supNonAdaptiveRisk {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    (C : StochConvexProblem d → Prop) (t : ℕ) : ENNReal :=
  ⨆ (P : StochConvexProblem d) (_ : C P), ENNReal.ofReal (nonAdaptiveQueryRisk alg P t)

/-! ## Section 2: Concrete Test Instances in `InLSClass` -/

/-- Helper: uniform probability over `Fin d → Bool` sums to `1`. -/
lemma sum_uniform_bool_vec (d : ℕ) :
    ∑ _ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) = 1 := by
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
  have hpos : (2 : ℝ) ^ d ≠ 0 := pow_ne_zero d two_ne_zero
  field_simp

/-- Expectation of `radSign (ξ i)` under uniform distribution on `Fin d → Bool` is `0`. -/
lemma sum_uniform_radSign (d : ℕ) (i : Fin d) :
    ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ i) = 0 := by
  rw [← Finset.mul_sum]
  suffices h : ∑ ξ : Fin d → Bool, radSign (ξ i) = 0 by rw [h, mul_zero]
  let e : (Fin d → Bool) ≃ (Fin d → Bool) :=
    { toFun := fun ξ => Function.update ξ i (!(ξ i))
      invFun := fun ξ => Function.update ξ i (!(ξ i))
      left_inv := fun ξ => by ext j; by_cases hj : j = i <;> simp [Function.update_apply, hj]
      right_inv := fun ξ => by ext j; by_cases hj : j = i <;> simp [Function.update_apply, hj] }
  have hbij : ∑ ξ : Fin d → Bool, radSign ((e ξ) i) = ∑ ξ : Fin d → Bool, radSign (ξ i) :=
    Equiv.sum_comp e (fun ξ => radSign (ξ i))
  have hneg : ∀ ξ : Fin d → Bool, radSign ((e ξ) i) = -radSign (ξ i) := by
    intro ξ
    simp only [e, Equiv.coe_fn_mk, Function.update_self]
    cases ξ i <;> norm_num [radSign]
  simp_rw [hneg, Finset.sum_neg_distrib] at hbij
  linarith

/-- Cross-coordinate orthogonality of Rademacher signs on `Fin d → Bool`. -/
lemma sum_uniform_radSign_mul (d : ℕ) (i j : Fin d) :
    ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * (radSign (ξ i) * radSign (ξ j)) =
      if i = j then 1 else 0 := by
  by_cases hij : i = j
  · subst hij
    simp only [↓reduceIte, ← sq, radSign_sq, mul_one]
    exact sum_uniform_bool_vec d
  · simp only [hij, ↓reduceIte]
    rw [← Finset.mul_sum]
    suffices h : ∑ ξ : Fin d → Bool, radSign (ξ i) * radSign (ξ j) = 0 by rw [h, mul_zero]
    let e : (Fin d → Bool) ≃ (Fin d → Bool) :=
      { toFun := fun ξ => Function.update ξ i (!(ξ i))
        invFun := fun ξ => Function.update ξ i (!(ξ i))
        left_inv := fun ξ => by ext k; by_cases hk : k = i <;> simp [Function.update_apply, hk]
        right_inv := fun ξ => by ext k; by_cases hk : k = i <;> simp [Function.update_apply, hk] }
    have hbij : ∑ ξ : Fin d → Bool, radSign ((e ξ) i) * radSign ((e ξ) j) =
        ∑ ξ : Fin d → Bool, radSign (ξ i) * radSign (ξ j) :=
      Equiv.sum_comp e (fun ξ => radSign (ξ i) * radSign (ξ j))
    have hneg : ∀ ξ : Fin d → Bool,
        radSign ((e ξ) i) * radSign ((e ξ) j) = -(radSign (ξ i) * radSign (ξ j)) := by
      intro ξ
      have hji : j ≠ i := Ne.symm hij
      simp only [e, Equiv.coe_fn_mk, Function.update_self, Function.update_of_ne hji]
      cases ξ i <;> cases ξ j <;> norm_num [radSign]
    simp_rw [hneg, Finset.sum_neg_distrib] at hbij
    linarith

/-- Concrete Rademacher additive-noise isotropic quadratic instance in `InLSClass`:
`f(w; ξ) = (λ/2) ‖w - w*‖² - ∑_i σ √λ radSign(ξ_i) w_i` with uniform `ξ ∈ {false, true}^d`. -/
noncomputable def rademacherLSInstance (d : ℕ) {lam : ℝ} (hlam : 0 < lam)
    (w_star : Fin d → ℝ) (σ : ℝ) : StochConvexProblem d where
  Xi := Fin d → Bool
  prob := fun _ => 1 / (2 : ℝ) ^ d
  prob_nonneg := fun _ => by positivity
  prob_sum := sum_uniform_bool_vec d
  f := fun w ξ =>
    (lam / 2) * normSq (w - w_star) - ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * w i
  grad_f := fun w ξ i =>
    lam * (w i - w_star i) - σ * Real.sqrt lam * radSign (ξ i)
  hasFDeriv_f := fun ξ w => by
    simpa [normSq] using hasFDerivAt_quad_sub_linear lam w_star
      (fun i => σ * Real.sqrt lam * radSign (ξ i)) w
  w_star := w_star
  convex_F := by
    have hF : (fun w : Fin d → ℝ =>
        ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
          ((lam / 2) * normSq (w - w_star) -
            ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * w i)) =
        (fun w : Fin d → ℝ => (lam / 2) * normSq (w - w_star) + 0) := by
      ext w
      simp only [mul_sub, Finset.sum_sub_distrib, add_zero]
      have h1 : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * ((lam / 2) * normSq (w - w_star)) =
          (lam / 2) * normSq (w - w_star) := by
        rw [← Finset.sum_mul, sum_uniform_bool_vec, one_mul]
      have h2 : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
          ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * w i = 0 := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_eq_zero fun i _ => ?_
        have : ∑ ξ : Fin d → Bool,
            (1 / (2 : ℝ) ^ d) * ((σ * Real.sqrt lam * radSign (ξ i)) * w i) =
            (σ * Real.sqrt lam * w i) *
              ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ i) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun ξ _ => ?_
          ring
        rw [this, sum_uniform_radSign, mul_zero]
      rw [h1, h2, sub_zero]
    rw [hF]
    exact convexOn_iso_quad (le_of_lt hlam) w_star 0
  is_minimizer := by
    intro w
    have hF : ∀ v : Fin d → ℝ,
        ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
          ((lam / 2) * normSq (v - w_star) -
            ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i) =
        (lam / 2) * normSq (v - w_star) := by
      intro v
      simp only [mul_sub, Finset.sum_sub_distrib]
      have h1 : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * ((lam / 2) * normSq (v - w_star)) =
          (lam / 2) * normSq (v - w_star) := by
        rw [← Finset.sum_mul, sum_uniform_bool_vec, one_mul]
      have h2 : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
          ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i = 0 := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_eq_zero fun i _ => ?_
        have : ∑ ξ : Fin d → Bool,
            (1 / (2 : ℝ) ^ d) * ((σ * Real.sqrt lam * radSign (ξ i)) * v i) =
            (σ * Real.sqrt lam * v i) *
              ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ i) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun ξ _ => ?_
          ring
        rw [this, sum_uniform_radSign, mul_zero]
      rw [h1, h2, sub_zero]
    rw [hF w_star, hF w]
    have h0 : normSq (w_star - w_star) = 0 := by simp [normSq]
    rw [h0, mul_zero]
    exact mul_nonneg (by linarith) (normSq_nonneg _)

lemma rademacherLSInstance_excess {d : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (w_star : Fin d → ℝ) (σ : ℝ) (w : Fin d → ℝ) :
    (rademacherLSInstance d hlam w_star σ).excess w = (lam / 2) * normSq (w - w_star) := by
  unfold StochConvexProblem.excess StochConvexProblem.F rademacherLSInstance
  dsimp only
  have hF : ∀ v : Fin d → ℝ,
      ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
        ((lam / 2) * normSq (v - w_star) -
          ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i) =
      (lam / 2) * normSq (v - w_star) := by
    intro v
    simp only [mul_sub, Finset.sum_sub_distrib]
    have h1 : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * ((lam / 2) * normSq (v - w_star)) =
        (lam / 2) * normSq (v - w_star) := by
      rw [← Finset.sum_mul, sum_uniform_bool_vec, one_mul]
    have h2 : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
        ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i = 0 := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun i _ => ?_
      have : ∑ ξ : Fin d → Bool,
          (1 / (2 : ℝ) ^ d) * ((σ * Real.sqrt lam * radSign (ξ i)) * v i) =
          (σ * Real.sqrt lam * v i) *
            ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ i) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ξ _ => ?_
        ring
      rw [this, sum_uniform_radSign, mul_zero]
    rw [h1, h2, sub_zero]
  rw [hF w, hF w_star]
  simp [normSq]

lemma rademacherLSInstance_inLSClass {d : ℕ} {μ L D σ lam : ℝ}
    (hlam : 0 < lam) (hμ : μ ≤ lam) (hL : lam ≤ L)
    {w_star : Fin d → ℝ} (hw : normSq w_star ≤ D ^ 2) :
    InLSClass d μ L D σ (rademacherLSInstance d hlam w_star σ) := by
  refine ⟨Matrix.diagonal (fun _ => lam), 1, (fun _ => lam),
    (fun ξ i => σ * Real.sqrt lam * radSign (ξ i)), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp
  · simp
  · intro _; exact ⟨hlam, hμ, hL⟩
  · simp
  · exact hw
  · intro w
    rw [rademacherLSInstance_excess]
    simp only [rademacherLSInstance, Matrix.mulVec_diagonal, dotProduct, normSq, sq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  · intro w ξ
    ext i
    simp [rademacherLSInstance]
  · intro i
    dsimp only [rademacherLSInstance]
    have : ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * (σ * Real.sqrt lam * radSign (ξ i)) =
        (σ * Real.sqrt lam) * ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ i) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ξ _ => ?_
      ring
    rw [this, sum_uniform_radSign, mul_zero]
  · intro v
    dsimp only [rademacherLSInstance]
    have hexp : ∑ ξ : Fin d → Bool,
        (1 / (2 : ℝ) ^ d) * (dotProduct (fun i => σ * Real.sqrt lam * radSign (ξ i)) v) ^ 2 =
        σ ^ 2 * lam * dotProduct v v := by
      have hsq : ∀ ξ : Fin d → Bool,
          (dotProduct (fun i => σ * Real.sqrt lam * radSign (ξ i)) v) ^ 2 =
          (σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d,
            (v i * v j) * (radSign (ξ i) * radSign (ξ j)) := by
        intro ξ
        simp only [dotProduct, sq, Finset.mul_sum, Finset.sum_mul]
        have hsqrt : Real.sqrt lam * Real.sqrt lam = lam := Real.mul_self_sqrt (le_of_lt hlam)
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        calc
          σ * Real.sqrt lam * radSign (ξ j) * v j * (σ * Real.sqrt lam * radSign (ξ i) * v i)
            = σ * σ * (Real.sqrt lam * Real.sqrt lam) *
                (v i * v j * (radSign (ξ i) * radSign (ξ j))) := by ring
          _ = σ * σ * lam * (v i * v j * (radSign (ξ i) * radSign (ξ j))) := by rw [hsqrt]
      simp_rw [hsq]
      calc
        ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) *
            ((σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d,
              (v i * v j) * (radSign (ξ i) * radSign (ξ j)))
          = (σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d, (v i * v j) *
              ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * (radSign (ξ i) * radSign (ξ j)) := by
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun ξ _ => ?_
            ring
        _ = (σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d, (v i * v j) * (if i = j then 1 else 0) := by
            congr 1; refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [sum_uniform_radSign_mul]
        _ = σ ^ 2 * lam * dotProduct v v := by
            simp [dotProduct]
    rw [hexp]
    have hdot : dotProduct v (Matrix.diagonal (fun _ : Fin d => lam) *ᵥ v) =
        lam * dotProduct v v := by
      simp only [Matrix.mulVec_diagonal, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [hdot]
    linarith

/-- Single-bit Bernoulli probability weight for mean `2 u ∈ [-1, 1]`:
`p(true) = 1/2 + u`, `p(false) = 1/2 - u`. -/
noncomputable def bernBitProb (u : ℝ) (b : Bool) : ℝ :=
  if b then 1 / 2 + u else 1 / 2 - u

lemma bernBitProb_nonneg {u : ℝ} (hu : |u| ≤ 1 / 2) (b : Bool) : 0 ≤ bernBitProb u b := by
  have h1 : -(1 / 2) ≤ u ∧ u ≤ 1 / 2 := abs_le.mp hu
  cases b <;> simp only [bernBitProb, ↓reduceIte, Bool.false_eq_true] <;> linarith

lemma sum_bernBitProb (u : ℝ) : ∑ b : Bool, bernBitProb u b = 1 := by
  simp [bernBitProb]
  ring

lemma sum_bernBitProb_radSign (u : ℝ) : ∑ b : Bool, bernBitProb u b * radSign b = 2 * u := by
  simp [bernBitProb, radSign]
  ring

/-- Product Bernoulli probability on `Fin d → Bool` with coordinate means `2 u_i`. -/
noncomputable def bernVecProb {d : ℕ} (u : Fin d → ℝ) (ξ : Fin d → Bool) : ℝ :=
  ∏ i : Fin d, bernBitProb (u i) (ξ i)

lemma bernVecProb_nonneg {d : ℕ} {u : Fin d → ℝ} (hu : ∀ i, |u i| ≤ 1 / 2)
    (ξ : Fin d → Bool) : 0 ≤ bernVecProb u ξ :=
  Finset.prod_nonneg fun i _ => bernBitProb_nonneg (hu i) (ξ i)

lemma sum_bernVecProb {d : ℕ} (u : Fin d → ℝ) :
    ∑ ξ : Fin d → Bool, bernVecProb u ξ = 1 := by
  unfold bernVecProb
  rw [← Fintype.prod_sum (fun i b => bernBitProb (u i) b)]
  refine Finset.prod_eq_one fun i _ => sum_bernBitProb (u i)

lemma sum_bernVecProb_coord {d : ℕ} (u : Fin d → ℝ) (i : Fin d) (g : Bool → ℝ) :
    ∑ ξ : Fin d → Bool, bernVecProb u ξ * g (ξ i) =
      ∑ b : Bool, bernBitProb (u i) b * g b := by
  have hfact : ∀ ξ : Fin d → Bool,
      bernVecProb u ξ * g (ξ i) =
        ∏ j : Fin d, (if j = i then bernBitProb (u j) (ξ j) * g (ξ j)
          else bernBitProb (u j) (ξ j)) := by
    intro ξ
    unfold bernVecProb
    rw [← Finset.mul_prod_erase Finset.univ (fun j => bernBitProb (u j) (ξ j)) (Finset.mem_univ i)]
    rw [← Finset.mul_prod_erase Finset.univ
      (fun j => if j = i then bernBitProb (u j) (ξ j) * g (ξ j) else bernBitProb (u j) (ξ j))
      (Finset.mem_univ i)]
    simp only [↓reduceIte]
    have hrest :
        ∏ j ∈ Finset.univ.erase i,
          (if j = i then bernBitProb (u j) (ξ j) * g (ξ j) else bernBitProb (u j) (ξ j)) =
        ∏ j ∈ Finset.univ.erase i, bernBitProb (u j) (ξ j) := by
      refine Finset.prod_congr rfl fun j hj => ?_
      simp [Finset.ne_of_mem_erase hj]
    rw [hrest]
    ring
  simp_rw [hfact]
  rw [← Fintype.prod_sum (fun j b =>
    if j = i then bernBitProb (u j) b * g b else bernBitProb (u j) b)]
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
  simp only [↓reduceIte]
  have hrest :
      ∏ j ∈ Finset.univ.erase i,
        ∑ b : Bool, (if j = i then bernBitProb (u j) b * g b else bernBitProb (u j) b) = 1 := by
    refine Finset.prod_eq_one fun j hj => ?_
    simp [Finset.ne_of_mem_erase hj, bernBitProb]
    ring
  rw [hrest, mul_one]

lemma sum_bernVecProb_two_coords {d : ℕ} (u : Fin d → ℝ) {i j : Fin d} (hij : i ≠ j)
    (g₁ g₂ : Bool → ℝ) :
    ∑ ξ : Fin d → Bool, bernVecProb u ξ * (g₁ (ξ i) * g₂ (ξ j)) =
      (∑ b : Bool, bernBitProb (u i) b * g₁ b) * (∑ b : Bool, bernBitProb (u j) b * g₂ b) := by
  have hfact : ∀ ξ : Fin d → Bool,
      bernVecProb u ξ * (g₁ (ξ i) * g₂ (ξ j)) =
        ∏ k : Fin d,
          (if k = i then bernBitProb (u k) (ξ k) * g₁ (ξ k)
            else if k = j then bernBitProb (u k) (ξ k) * g₂ (ξ k)
            else bernBitProb (u k) (ξ k)) := by
    intro ξ
    unfold bernVecProb
    let F : Fin d → ℝ := fun k =>
      if k = i then bernBitProb (u k) (ξ k) * g₁ (ξ k)
      else if k = j then bernBitProb (u k) (ξ k) * g₂ (ξ k)
      else bernBitProb (u k) (ξ k)
    have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
    rw [← Finset.mul_prod_erase Finset.univ (fun k => bernBitProb (u k) (ξ k)) (Finset.mem_univ i)]
    rw [← Finset.mul_prod_erase (Finset.univ.erase i) (fun k => bernBitProb (u k) (ξ k)) hj_mem]
    rw [← Finset.mul_prod_erase Finset.univ F (Finset.mem_univ i)]
    rw [← Finset.mul_prod_erase (Finset.univ.erase i) F hj_mem]
    have hFi : F i = bernBitProb (u i) (ξ i) * g₁ (ξ i) := by simp [F]
    have hFj : F j = bernBitProb (u j) (ξ j) * g₂ (ξ j) := by simp [F, hij.symm]
    have hrest :
        ∏ k ∈ (Finset.univ.erase i).erase j, F k =
        ∏ k ∈ (Finset.univ.erase i).erase j, bernBitProb (u k) (ξ k) := by
      refine Finset.prod_congr rfl fun k hk => ?_
      have hkj : k ≠ j := Finset.ne_of_mem_erase hk
      have hki : k ≠ i := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hk)
      simp [F, hki, hkj]
    rw [hFi, hFj, hrest]
    ring
  simp_rw [hfact]
  rw [← Fintype.prod_sum (fun k b =>
    if k = i then bernBitProb (u k) b * g₁ b
    else if k = j then bernBitProb (u k) b * g₂ b
    else bernBitProb (u k) b)]
  let G : Fin d → ℝ := fun k =>
    ∑ b : Bool,
      (if k = i then bernBitProb (u k) b * g₁ b
        else if k = j then bernBitProb (u k) b * g₂ b
        else bernBitProb (u k) b)
  have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
  rw [← Finset.mul_prod_erase Finset.univ G (Finset.mem_univ i)]
  rw [← Finset.mul_prod_erase (Finset.univ.erase i) G hj_mem]
  have hGi : G i = ∑ b : Bool, bernBitProb (u i) b * g₁ b := by simp [G]
  have hGj : G j = ∑ b : Bool, bernBitProb (u j) b * g₂ b := by simp [G, hij.symm]
  have hrest : ∏ k ∈ (Finset.univ.erase i).erase j, G k = 1 := by
    refine Finset.prod_eq_one fun k hk => ?_
    have hkj : k ≠ j := Finset.ne_of_mem_erase hk
    have hki : k ≠ i := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hk)
    simp [G, hki, hkj, bernBitProb]
    ring
  rw [hGi, hGj, hrest, mul_one]

/-- Fixed-support Bernoulli isotropic quadratic instance used for the minimax lower bound:
`f(w; ξ) = (λ/2) ‖w‖² - ∑_i σ √λ radSign(ξ_i) w_i`, where `ξ_i ∼ Bern(1/2 + u_i)` and
`w*_i = (2 σ / √λ) u_i`. Crucially, `grad_f w ξ` does NOT depend on `u`! -/
noncomputable def bernoulliLSInstance (d : ℕ) {lam : ℝ} (hlam : 0 < lam)
    (σ : ℝ) {u : Fin d → ℝ} (hu : ∀ i, |u i| ≤ 1 / 2) : StochConvexProblem d where
  Xi := Fin d → Bool
  prob := bernVecProb u
  prob_nonneg := bernVecProb_nonneg hu
  prob_sum := sum_bernVecProb u
  f := fun w ξ =>
    (lam / 2) * normSq w - ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * w i
  grad_f := fun w ξ i =>
    lam * w i - σ * Real.sqrt lam * radSign (ξ i)
  hasFDeriv_f := fun ξ w => by
    simpa [normSq] using hasFDerivAt_quad_sub_linear lam 0
      (fun i => σ * Real.sqrt lam * radSign (ξ i)) w
  w_star := fun i => (2 * σ / Real.sqrt lam) * u i
  convex_F := by
    let w_st : Fin d → ℝ := fun i => (2 * σ / Real.sqrt lam) * u i
    have hF : (fun w : Fin d → ℝ =>
        ∑ ξ : Fin d → Bool, bernVecProb u ξ *
          ((lam / 2) * normSq w - ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * w i)) =
        (fun w : Fin d → ℝ => (lam / 2) * normSq (w - w_st) + (-(lam / 2) * normSq w_st)) := by
      ext w
      simp only [mul_sub, Finset.sum_sub_distrib]
      have h1 : ∑ ξ : Fin d → Bool, bernVecProb u ξ * ((lam / 2) * normSq w) =
          (lam / 2) * normSq w := by
        rw [← Finset.sum_mul, sum_bernVecProb, one_mul]
      have h2 : ∑ ξ : Fin d → Bool, bernVecProb u ξ *
          ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * w i =
          ∑ i : Fin d, lam * w_st i * w i := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hstep : ∑ ξ : Fin d → Bool,
            bernVecProb u ξ * ((σ * Real.sqrt lam * radSign (ξ i)) * w i) =
            (σ * Real.sqrt lam * w i) *
              ∑ ξ : Fin d → Bool, bernVecProb u ξ * radSign (ξ i) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun ξ _ => ?_
          ring
        rw [hstep, sum_bernVecProb_coord u i radSign, sum_bernBitProb_radSign]
        have hsq : Real.sqrt lam ≠ 0 := (Real.sqrt_pos.mpr hlam).ne'
        have hsqrt : Real.sqrt lam ^ 2 = lam := Real.sq_sqrt (le_of_lt hlam)
        dsimp only [w_st]
        field_simp
        rw [hsqrt]
        ring
      rw [h1, h2]
      simp only [normSq, Pi.sub_apply, Finset.mul_sum]
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [hF]
    exact convexOn_iso_quad (le_of_lt hlam) w_st (-(lam / 2) * normSq w_st)
  is_minimizer := by
    intro w
    let w_st : Fin d → ℝ := fun i => (2 * σ / Real.sqrt lam) * u i
    have hF : ∀ v : Fin d → ℝ,
        ∑ ξ : Fin d → Bool, bernVecProb u ξ *
          ((lam / 2) * normSq v - ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i) =
        (lam / 2) * normSq (v - w_st) - (lam / 2) * normSq w_st := by
      intro v
      simp only [mul_sub, Finset.sum_sub_distrib]
      have h1 : ∑ ξ : Fin d → Bool, bernVecProb u ξ * ((lam / 2) * normSq v) =
          (lam / 2) * normSq v := by
        rw [← Finset.sum_mul, sum_bernVecProb, one_mul]
      have h2 : ∑ ξ : Fin d → Bool, bernVecProb u ξ *
          ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i =
          ∑ i : Fin d, lam * w_st i * v i := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hstep : ∑ ξ : Fin d → Bool,
            bernVecProb u ξ * ((σ * Real.sqrt lam * radSign (ξ i)) * v i) =
            (σ * Real.sqrt lam * v i) *
              ∑ ξ : Fin d → Bool, bernVecProb u ξ * radSign (ξ i) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun ξ _ => ?_
          ring
        rw [hstep, sum_bernVecProb_coord u i radSign, sum_bernBitProb_radSign]
        have hsq : Real.sqrt lam ≠ 0 := (Real.sqrt_pos.mpr hlam).ne'
        have hsqrt : Real.sqrt lam ^ 2 = lam := Real.sq_sqrt (le_of_lt hlam)
        dsimp only [w_st]
        field_simp
        rw [hsqrt]
        ring
      rw [h1, h2]
      simp only [normSq, Pi.sub_apply, Finset.mul_sum]
      rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [hF w_st, hF w]
    have h0 : normSq (w_st - w_st) = 0 := by simp [normSq]
    rw [h0, mul_zero]
    have hnn : 0 ≤ (lam / 2) * normSq (w - w_st) := mul_nonneg (by linarith) (normSq_nonneg _)
    linarith

lemma bernoulliLSInstance_excess {d : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (σ : ℝ) {u : Fin d → ℝ} (hu : ∀ i, |u i| ≤ 1 / 2) (w : Fin d → ℝ) :
    (bernoulliLSInstance d hlam σ hu).excess w =
      (lam / 2) * normSq (w - fun i => (2 * σ / Real.sqrt lam) * u i) := by
  unfold StochConvexProblem.excess StochConvexProblem.F bernoulliLSInstance
  dsimp only
  let w_st : Fin d → ℝ := fun i => (2 * σ / Real.sqrt lam) * u i
  have hF : ∀ v : Fin d → ℝ,
      ∑ ξ : Fin d → Bool, bernVecProb u ξ *
        ((lam / 2) * normSq v - ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i) =
      (lam / 2) * normSq (v - w_st) - (lam / 2) * normSq w_st := by
    intro v
    simp only [mul_sub, Finset.sum_sub_distrib]
    have h1 : ∑ ξ : Fin d → Bool, bernVecProb u ξ * ((lam / 2) * normSq v) =
        (lam / 2) * normSq v := by
      rw [← Finset.sum_mul, sum_bernVecProb, one_mul]
    have h2 : ∑ ξ : Fin d → Bool, bernVecProb u ξ *
        ∑ i : Fin d, (σ * Real.sqrt lam * radSign (ξ i)) * v i =
        ∑ i : Fin d, lam * w_st i * v i := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hstep : ∑ ξ : Fin d → Bool,
          bernVecProb u ξ * ((σ * Real.sqrt lam * radSign (ξ i)) * v i) =
          (σ * Real.sqrt lam * v i) *
            ∑ ξ : Fin d → Bool, bernVecProb u ξ * radSign (ξ i) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ξ _ => ?_
        ring
      rw [hstep, sum_bernVecProb_coord u i radSign, sum_bernBitProb_radSign]
      have hsq : Real.sqrt lam ≠ 0 := (Real.sqrt_pos.mpr hlam).ne'
      have hsqrt : Real.sqrt lam ^ 2 = lam := Real.sq_sqrt (le_of_lt hlam)
      dsimp only [w_st]
      field_simp
      rw [hsqrt]
      ring
    rw [h1, h2]
    simp only [normSq, Pi.sub_apply, Finset.mul_sum]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  rw [hF w, hF w_st]
  have h0 : normSq (w_st - w_st) = 0 := by simp [normSq]
  rw [h0, mul_zero]
  ring

lemma bernoulliLSInstance_inLSClass {d : ℕ} {μ L D σ lam : ℝ}
    (hlam : 0 < lam) (hμ : μ ≤ lam) (hL : lam ≤ L)
    {u : Fin d → ℝ} (hu : ∀ i, |u i| ≤ 1 / 2)
    (hw : normSq (fun i => (2 * σ / Real.sqrt lam) * u i) ≤ D ^ 2) :
    InLSClass d μ L D σ (bernoulliLSInstance d hlam σ hu) := by
  let eps : (Fin d → Bool) → Fin d → ℝ :=
    fun ξ i => σ * Real.sqrt lam * (radSign (ξ i) - 2 * u i)
  refine ⟨Matrix.diagonal (fun _ => lam), 1, (fun _ => lam), eps,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp
  · simp
  · intro _; exact ⟨hlam, hμ, hL⟩
  · simp
  · exact hw
  · intro w
    rw [bernoulliLSInstance_excess]
    simp only [bernoulliLSInstance, Matrix.mulVec_diagonal, dotProduct, normSq, sq, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  · intro w ξ
    ext i
    simp only [bernoulliLSInstance, Matrix.mulVec_diagonal, Pi.sub_apply, eps]
    have hsq : Real.sqrt lam ≠ 0 := (Real.sqrt_pos.mpr hlam).ne'
    have hsqrt : Real.sqrt lam ^ 2 = lam := Real.sq_sqrt (le_of_lt hlam)
    field_simp
    ring_nf
    rw [hsqrt]
    ring
  · intro i
    dsimp only [bernoulliLSInstance, eps]
    have hstep : ∑ ξ : Fin d → Bool,
        bernVecProb u ξ * (σ * Real.sqrt lam * (radSign (ξ i) - 2 * u i)) =
        (σ * Real.sqrt lam) *
          ∑ ξ : Fin d → Bool, bernVecProb u ξ * (radSign (ξ i) - 2 * u i) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun ξ _ => ?_
      ring
    rw [hstep, sum_bernVecProb_coord u i (fun b => radSign b - 2 * u i)]
    have hz : ∑ b : Bool, bernBitProb (u i) b * (radSign b - 2 * u i) = 0 := by
      simp [bernBitProb, radSign]; ring
    rw [hz, mul_zero]
  · intro v
    dsimp only [bernoulliLSInstance, eps]
    have hcov : ∑ ξ : Fin d → Bool,
        bernVecProb u ξ * (dotProduct (fun i => σ * Real.sqrt lam * (radSign (ξ i) - 2 * u i)) v) ^ 2 =
        σ ^ 2 * lam * ∑ i : Fin d, (1 - 4 * (u i) ^ 2) * (v i) ^ 2 := by
      have hsq : ∀ ξ : Fin d → Bool,
          (dotProduct (fun i => σ * Real.sqrt lam * (radSign (ξ i) - 2 * u i)) v) ^ 2 =
          (σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d,
            (v i * v j) * ((radSign (ξ i) - 2 * u i) * (radSign (ξ j) - 2 * u j)) := by
        intro ξ
        simp only [dotProduct, sq, Finset.mul_sum, Finset.sum_mul]
        have hsqrt : Real.sqrt lam * Real.sqrt lam = lam := Real.mul_self_sqrt (le_of_lt hlam)
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        calc
          σ * Real.sqrt lam * (radSign (ξ j) - 2 * u j) * v j *
              (σ * Real.sqrt lam * (radSign (ξ i) - 2 * u i) * v i)
            = σ * σ * (Real.sqrt lam * Real.sqrt lam) *
                (v i * v j * ((radSign (ξ i) - 2 * u i) * (radSign (ξ j) - 2 * u j))) := by ring
          _ = σ * σ * lam *
                (v i * v j * ((radSign (ξ i) - 2 * u i) * (radSign (ξ j) - 2 * u j))) := by
                rw [hsqrt]
      simp_rw [hsq]
      calc
        ∑ ξ : Fin d → Bool, bernVecProb u ξ *
            ((σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d,
              (v i * v j) * ((radSign (ξ i) - 2 * u i) * (radSign (ξ j) - 2 * u j)))
          = (σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d, (v i * v j) *
              ∑ ξ : Fin d → Bool, bernVecProb u ξ *
                ((radSign (ξ i) - 2 * u i) * (radSign (ξ j) - 2 * u j)) := by
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun ξ _ => ?_
            ring
        _ = (σ ^ 2 * lam) * ∑ i : Fin d, ∑ j : Fin d,
              (v i * v j) * (if i = j then 1 - 4 * (u i) ^ 2 else 0) := by
            congr 1
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            congr 1
            by_cases hij : i = j
            · subst hij
              simp only [↓reduceIte]
              rw [sum_bernVecProb_coord u i (fun b => (radSign b - 2 * u i) * (radSign b - 2 * u i))]
              simp [bernBitProb, radSign]
              ring
            · simp only [hij, ↓reduceIte]
              rw [sum_bernVecProb_two_coords u hij
                (fun b => radSign b - 2 * u i) (fun b => radSign b - 2 * u j)]
              have hz : ∑ b : Bool, bernBitProb (u i) b * (radSign b - 2 * u i) = 0 := by
                simp [bernBitProb, radSign]; ring
              rw [hz, zero_mul]
        _ = σ ^ 2 * lam * ∑ i : Fin d, (1 - 4 * (u i) ^ 2) * (v i) ^ 2 := by
            congr 1
            refine Finset.sum_congr rfl fun i _ => ?_
            simp [sq, mul_comm]
    rw [hcov]
    have hdot : dotProduct v (Matrix.diagonal (fun _ : Fin d => lam) *ᵥ v) =
        lam * ∑ i : Fin d, (v i) ^ 2 := by
      simp only [Matrix.mulVec_diagonal, dotProduct, Finset.mul_sum, sq]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [hdot]
    have hle : ∑ i : Fin d, (1 - 4 * (u i) ^ 2) * (v i) ^ 2 ≤ ∑ i : Fin d, (v i) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      nlinarith [sq_nonneg (u i), sq_nonneg (v i)]
    have hnn : 0 ≤ σ ^ 2 * lam := by positivity
    nlinarith

/-! ## Section 3: Minimax Rate Bounds (Polyak-Ruppert Upper Bound & Le Cam Lower Bound) -/

/-- Bernoulli's inequality `(1 - x)^n ≥ 1 - n * x` for `0 ≤ x ≤ 1`. -/
lemma one_sub_mul_le_pow_self {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    ∀ n : ℕ, 1 - (n : ℝ) * x ≤ (1 - x) ^ n
  | 0 => by simp
  | n + 1 => by
      have ih := one_sub_mul_le_pow_self hx0 hx1 n
      have h1 : 0 ≤ 1 - x := by linarith
      have hmul : (1 - (n : ℝ) * x) * (1 - x) ≤ (1 - x) ^ n * (1 - x) :=
        mul_le_mul_of_nonneg_right ih h1
      have hsq : 0 ≤ (n : ℝ) * x ^ 2 := by positivity
      push_cast
      rw [pow_succ]
      nlinarith

/-- Finite geometric sum identity `(1 - q) * ∑_{k < n} q^k = 1 - q^n`. -/
lemma one_sub_mul_geom_sum (q : ℝ) :
    ∀ n : ℕ, (1 - q) * ∑ k ∈ Finset.range n, q ^ k = 1 - q ^ n
  | 0 => by simp
  | n + 1 => by
      rw [Finset.sum_range_succ, mul_add, one_sub_mul_geom_sum q n, pow_succ]
      ring

/-- Expectation of a single coordinate function `g (ξs j)` under `trajProb P t`. -/
lemma sum_trajProb_coord {d : ℕ} (P : StochConvexProblem d) (t : ℕ) (j : Fin t)
    (g : P.Xi → ℝ) :
    ∑ ξs : Fin t → P.Xi, trajProb P t ξs * g (ξs j) = ∑ ξ : P.Xi, P.prob ξ * g ξ := by
  have hfact : ∀ ξs : Fin t → P.Xi,
      trajProb P t ξs * g (ξs j) =
        ∏ k : Fin t, (if k = j then P.prob (ξs k) * g (ξs k) else P.prob (ξs k)) := by
    intro ξs
    unfold trajProb
    rw [← Finset.mul_prod_erase Finset.univ (fun k => P.prob (ξs k)) (Finset.mem_univ j)]
    rw [← Finset.mul_prod_erase Finset.univ
      (fun k => if k = j then P.prob (ξs k) * g (ξs k) else P.prob (ξs k)) (Finset.mem_univ j)]
    simp only [↓reduceIte]
    have hrest :
        ∏ k ∈ Finset.univ.erase j,
          (if k = j then P.prob (ξs k) * g (ξs k) else P.prob (ξs k)) =
        ∏ k ∈ Finset.univ.erase j, P.prob (ξs k) :=
      Finset.prod_congr rfl fun k hk => by simp [Finset.ne_of_mem_erase hk]
    rw [hrest]
    ring
  simp_rw [hfact]
  rw [← Fintype.prod_sum (fun k ξ => if k = j then P.prob ξ * g ξ else P.prob ξ)]
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ j)]
  simp only [↓reduceIte]
  have hrest :
      ∏ k ∈ Finset.univ.erase j,
        ∑ ξ : P.Xi, (if k = j then P.prob ξ * g ξ else P.prob ξ) = 1 :=
    Finset.prod_eq_one fun k hk => by simp [Finset.ne_of_mem_erase hk, P.prob_sum]
  rw [hrest, mul_one]

/-- Expectation of a product at two distinct times `j₁ ≠ j₂` under `trajProb P t`. -/
lemma sum_trajProb_two_coords {d : ℕ} (P : StochConvexProblem d) (t : ℕ)
    {j₁ j₂ : Fin t} (hj : j₁ ≠ j₂) (g₁ g₂ : P.Xi → ℝ) :
    ∑ ξs : Fin t → P.Xi, trajProb P t ξs * (g₁ (ξs j₁) * g₂ (ξs j₂)) =
      (∑ ξ : P.Xi, P.prob ξ * g₁ ξ) * (∑ ξ : P.Xi, P.prob ξ * g₂ ξ) := by
  have hfact : ∀ ξs : Fin t → P.Xi,
      trajProb P t ξs * (g₁ (ξs j₁) * g₂ (ξs j₂)) =
        ∏ k : Fin t,
          (if k = j₁ then P.prob (ξs k) * g₁ (ξs k)
            else if k = j₂ then P.prob (ξs k) * g₂ (ξs k)
            else P.prob (ξs k)) := by
    intro ξs
    unfold trajProb
    let F : Fin t → ℝ := fun k =>
      if k = j₁ then P.prob (ξs k) * g₁ (ξs k)
      else if k = j₂ then P.prob (ξs k) * g₂ (ξs k)
      else P.prob (ξs k)
    have hj₂_mem : j₂ ∈ Finset.univ.erase j₁ := Finset.mem_erase.mpr ⟨hj.symm, Finset.mem_univ j₂⟩
    rw [← Finset.mul_prod_erase Finset.univ (fun k => P.prob (ξs k)) (Finset.mem_univ j₁)]
    rw [← Finset.mul_prod_erase (Finset.univ.erase j₁) (fun k => P.prob (ξs k)) hj₂_mem]
    rw [← Finset.mul_prod_erase Finset.univ F (Finset.mem_univ j₁)]
    rw [← Finset.mul_prod_erase (Finset.univ.erase j₁) F hj₂_mem]
    have hF1 : F j₁ = P.prob (ξs j₁) * g₁ (ξs j₁) := by simp [F]
    have hF2 : F j₂ = P.prob (ξs j₂) * g₂ (ξs j₂) := by simp [F, hj.symm]
    have hrest :
        ∏ k ∈ (Finset.univ.erase j₁).erase j₂, F k =
        ∏ k ∈ (Finset.univ.erase j₁).erase j₂, P.prob (ξs k) := by
      refine Finset.prod_congr rfl fun k hk => ?_
      have hk2 : k ≠ j₂ := Finset.ne_of_mem_erase hk
      have hk1 : k ≠ j₁ := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hk)
      simp [F, hk1, hk2]
    rw [hF1, hF2, hrest]
    ring
  simp_rw [hfact]
  rw [← Fintype.prod_sum (fun k ξ =>
    if k = j₁ then P.prob ξ * g₁ ξ
    else if k = j₂ then P.prob ξ * g₂ ξ
    else P.prob ξ)]
  let G : Fin t → ℝ := fun k =>
    ∑ ξ : P.Xi,
      (if k = j₁ then P.prob ξ * g₁ ξ
        else if k = j₂ then P.prob ξ * g₂ ξ
        else P.prob ξ)
  have hj₂_mem : j₂ ∈ Finset.univ.erase j₁ := Finset.mem_erase.mpr ⟨hj.symm, Finset.mem_univ j₂⟩
  rw [← Finset.mul_prod_erase Finset.univ G (Finset.mem_univ j₁)]
  rw [← Finset.mul_prod_erase (Finset.univ.erase j₁) G hj₂_mem]
  have hG1 : G j₁ = ∑ ξ : P.Xi, P.prob ξ * g₁ ξ := by simp [G]
  have hG2 : G j₂ = ∑ ξ : P.Xi, P.prob ξ * g₂ ξ := by simp [G, hj.symm]
  have hrest : ∏ k ∈ (Finset.univ.erase j₁).erase j₂, G k = 1 := by
    refine Finset.prod_eq_one fun k hk => ?_
    have hk2 : k ≠ j₂ := Finset.ne_of_mem_erase hk
    have hk1 : k ≠ j₁ := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hk)
    simp [G, hk1, hk2, P.prob_sum]
  rw [hG1, hG2, hrest, mul_one]

/-- Exact bias-variance orthogonality for an affine function of i.i.d. zero-mean variables
under `trajProb P t`. -/
lemma sum_trajProb_affine_sq {d : ℕ} (P : StochConvexProblem d) (t : ℕ)
    (a0 : ℝ) (f : Fin t → P.Xi → ℝ)
    (hmean : ∀ j : Fin t, ∑ ξ : P.Xi, P.prob ξ * f j ξ = 0) :
    ∑ ξs : Fin t → P.Xi, trajProb P t ξs * (a0 + ∑ j : Fin t, f j (ξs j)) ^ 2 =
      a0 ^ 2 + ∑ j : Fin t, ∑ ξ : P.Xi, P.prob ξ * (f j ξ) ^ 2 := by
  have hexp : ∀ ξs : Fin t → P.Xi,
      (a0 + ∑ j : Fin t, f j (ξs j)) ^ 2 =
        a0 ^ 2 + 2 * a0 * (∑ j : Fin t, f j (ξs j)) +
          ∑ j₁ : Fin t, ∑ j₂ : Fin t, f j₁ (ξs j₁) * f j₂ (ξs j₂) := by
    intro ξs
    rw [add_sq, sq (∑ j : Fin t, f j (ξs j)), Finset.sum_mul]
    simp_rw [Finset.mul_sum]
  simp_rw [hexp, mul_add, Finset.sum_add_distrib]
  have h1 : ∑ ξs : Fin t → P.Xi, trajProb P t ξs * a0 ^ 2 = a0 ^ 2 := by
    rw [← Finset.sum_mul, sum_trajProb, one_mul]
  have h2 : ∑ ξs : Fin t → P.Xi, trajProb P t ξs * (2 * a0 * ∑ j : Fin t, f j (ξs j)) = 0 := by
    have hrw : ∀ ξs : Fin t → P.Xi,
        trajProb P t ξs * (2 * a0 * ∑ j : Fin t, f j (ξs j)) =
          ∑ j : Fin t, (2 * a0) * (trajProb P t ξs * f j (ξs j)) := by
      intro ξs; rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    simp_rw [hrw]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [← Finset.mul_sum, sum_trajProb_coord P t j (f j), hmean j, mul_zero]
  have h3 : ∑ ξs : Fin t → P.Xi,
      trajProb P t ξs * ∑ j₁ : Fin t, ∑ j₂ : Fin t, f j₁ (ξs j₁) * f j₂ (ξs j₂) =
      ∑ j : Fin t, ∑ ξ : P.Xi, P.prob ξ * (f j ξ) ^ 2 := by
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j₁ _ => ?_
    rw [Finset.sum_comm]
    have hinner : ∀ j₂ : Fin t,
        ∑ ξs : Fin t → P.Xi, trajProb P t ξs * (f j₁ (ξs j₁) * f j₂ (ξs j₂)) =
          if j₂ = j₁ then ∑ ξ : P.Xi, P.prob ξ * (f j₁ ξ) ^ 2 else 0 := by
      intro j₂
      by_cases hjj : j₂ = j₁
      · subst hjj
        simp only [↓reduceIte, ← sq]
        exact sum_trajProb_coord P t j₂ (fun ξ => (f j₂ ξ) ^ 2)
      · simp only [hjj, ↓reduceIte]
        rw [sum_trajProb_two_coords P t (Ne.symm hjj) (f j₁) (f j₂), hmean j₁, zero_mul]
    simp_rw [hinner]
    simp
  rw [h1, h2, h3, add_zero]

/-- Constant-step Polyak-Ruppert averaged SGD with stepsize `η = 1 / L`:
queries `z_k = -(1/L) ∑_{j < k} g_j` and outputs `ŵ_t = (1/t) ∑_{m=1}^t z_m`. -/
noncomputable def polyakRuppertSGD (d t : ℕ) (L : ℝ) : FirstOrderAlgorithm d t where
  query := fun k grads i => -(1 / L) * ∑ j : Fin k.1, grads j i
  output := fun grads i =>
    -(1 / (L * (t : ℝ))) * ∑ j : Fin t, (((t - j.1 : ℕ) : ℝ) * grads j i)

/-- Auxiliary SGD iterate sequence `z_0 = 0`, `z_{m+1} = z_m - (1/L) * g_m` along `ξs`. -/
noncomputable def prIter {d t : ℕ} (L : ℝ) (P : StochConvexProblem d)
    (ξs : Fin t → P.Xi) : ∀ m : ℕ, m ≤ t → Fin d → ℝ
  | 0, _ => 0
  | m + 1, hm =>
      let z_m := prIter L P ξs m (Nat.le_of_succ_le hm)
      let g_m := P.grad_f z_m (ξs ⟨m, hm⟩)
      fun i => z_m i - (1 / L) * g_m i

/-- The gradients observed by `polyakRuppertSGD` match `prIter`. -/
lemma execGrads_polyakRuppertSGD {d t : ℕ} (L : ℝ) (P : StochConvexProblem d)
    (ξs : Fin t → P.Xi) :
    ∀ (n : ℕ) (hn : n ≤ t),
      (∀ j : Fin n,
        execGrads (polyakRuppertSGD d t L) P ξs n hn j =
          P.grad_f (prIter L P ξs j.1 (le_trans (Nat.le_of_lt j.2) hn))
            (ξs ⟨j.1, lt_of_lt_of_le j.2 hn⟩)) ∧
      (∀ i : Fin d,
        prIter L P ξs n hn i =
          -(1 / L) * ∑ j : Fin n, execGrads (polyakRuppertSGD d t L) P ξs n hn j i) := by
  intro n
  induction n with
  | zero =>
      intro hn
      refine ⟨fun j => Fin.elim0 j, fun i => ?_⟩
      simp [prIter]
  | succ n ih =>
      intro hn
      have hn' : n ≤ t := Nat.le_of_succ_le hn
      obtain ⟨ih_g, ih_z⟩ := ih hn'
      have hquery : (polyakRuppertSGD d t L).query ⟨n, hn⟩
          (execGrads (polyakRuppertSGD d t L) P ξs n hn') = prIter L P ξs n hn' := by
        ext i
        exact (ih_z i).symm
      have hg_step : ∀ j : Fin (n + 1),
          execGrads (polyakRuppertSGD d t L) P ξs (n + 1) hn j =
            P.grad_f (prIter L P ξs j.1 (le_trans (Nat.le_of_lt j.2) hn))
              (ξs ⟨j.1, lt_of_lt_of_le j.2 hn⟩) := by
        intro j
        unfold execGrads
        dsimp only
        refine Fin.lastCases ?_ ?_ j
        · simp only [Fin.snoc_last, Fin.val_last, hquery]
        · intro j0
          simp only [Fin.snoc_castSucc, Fin.val_castSucc]
          exact ih_g j0
      refine ⟨hg_step, fun i => ?_⟩
      rw [Fin.sum_univ_castSucc]
      simp only [prIter, mul_add]
      have hprev : -(1 / L) * ∑ j : Fin n,
          execGrads (polyakRuppertSGD d t L) P ξs (n + 1) hn j.castSucc i =
          prIter L P ξs n hn' i := by
        rw [ih_z i]
        congr 1
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [hg_step j.castSucc, ih_g j]
        rfl
      have hlast : execGrads (polyakRuppertSGD d t L) P ξs (n + 1) hn (Fin.last n) i =
          P.grad_f (prIter L P ξs n hn') (ξs ⟨n, hn⟩) i := by
        simpa using congrFun (hg_step (Fin.last n)) i
      rw [hprev, hlast]
      ring

/-- The output of `polyakRuppertSGD` equals the average `(1/t) ∑_{m=0}^{t-1} z_{m+1}`. -/
lemma execOutput_polyakRuppertSGD {d t : ℕ} {L : ℝ} (ht : 0 < t) (P : StochConvexProblem d)
    (ξs : Fin t → P.Xi) (i : Fin d) :
    execOutput (polyakRuppertSGD d t L) P ξs i =
      (1 / (t : ℝ)) * ∑ m : Fin t, prIter L P ξs (m.1 + 1) m.2 i := by
  have ⟨hg_all, _⟩ := execGrads_polyakRuppertSGD L P ξs t le_rfl
  have hz_sum : ∀ m : Fin t,
      prIter L P ξs (m.1 + 1) m.2 i =
        -(1 / L) * ∑ j : Fin t, if j.1 ≤ m.1 then
          execGrads (polyakRuppertSGD d t L) P ξs t le_rfl j i else 0 := by
    intro m
    have ⟨hg_m, hz_m⟩ := execGrads_polyakRuppertSGD L P ξs (m.1 + 1) m.2
    rw [hz_m i]
    congr 1
    have hmatch : ∀ j : Fin (m.1 + 1),
        execGrads (polyakRuppertSGD d t L) P ξs (m.1 + 1) m.2 j i =
          execGrads (polyakRuppertSGD d t L) P ξs t le_rfl
            ⟨j.1, lt_of_lt_of_le j.2 m.2⟩ i := by
      intro j
      rw [hg_m j, hg_all ⟨j.1, lt_of_lt_of_le j.2 m.2⟩]
    rw [← Finset.sum_filter]
    symm
    refine Finset.sum_bij (fun (j : Fin t) (hj : j ∈ Finset.univ.filter (fun j : Fin t => j.1 ≤ m.1)) =>
        (⟨j.1, Nat.lt_succ_of_le (Finset.mem_filter.mp hj).2⟩ : Fin (m.1 + 1))) ?_ ?_ ?_ ?_
    · intro j _; exact Finset.mem_univ _
    · intro j₁ _ j₂ _ h
      exact Fin.ext (by simpa using congrArg Fin.val h)
    · intro k _
      refine ⟨⟨k.1, lt_of_lt_of_le k.2 m.2⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.le_of_lt_succ k.2⟩, by simp⟩
    · intro j hj
      exact (hmatch ⟨j.1, Nat.lt_succ_of_le (Finset.mem_filter.mp hj).2⟩).symm
  simp_rw [hz_sum]
  rw [← Finset.mul_sum, Finset.sum_comm]
  have hcount : ∀ j : Fin t,
      (∑ m : Fin t, if j.1 ≤ m.1 then
        execGrads (polyakRuppertSGD d t L) P ξs t le_rfl j i else 0) =
      ((t - j.1 : ℕ) : ℝ) * execGrads (polyakRuppertSGD d t L) P ξs t le_rfl j i := by
    intro j
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    congr 1
    have hcard : (Finset.univ.filter (fun m : Fin t => j.1 ≤ m.1)).card = t - j.1 := by
      have hbij : (Finset.univ.filter (fun m : Fin t => j.1 ≤ m.1)).card =
          (Finset.Ico j.1 t).card := by
        refine Finset.card_bij (fun (m : Fin t) _ => m.1) ?_ ?_ ?_
        · intro m hm
          exact Finset.mem_Ico.mpr ⟨(Finset.mem_filter.mp hm).2, m.2⟩
        · intro m₁ _ m₂ _ h; exact Fin.ext h
        · intro k hk
          rcases Finset.mem_Ico.mp hk with ⟨h1, h2⟩
          exact ⟨⟨k, h2⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1⟩, rfl⟩
      rw [hbij, Nat.card_Ico]
    rw [hcard]
  simp_rw [hcount]
  unfold execOutput
  change -(1 / (L * (t : ℝ))) * ∑ j : Fin t, (((t - j.1 : ℕ) : ℝ) *
      execGrads (polyakRuppertSGD d t L) P ξs t le_rfl j i) =
    1 / (t : ℝ) * (-(1 / L) * ∑ j : Fin t, (((t - j.1 : ℕ) : ℝ) *
      execGrads (polyakRuppertSGD d t L) P ξs t le_rfl j i))
  have ht0 : (t : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr ht.ne'
  rw [← mul_assoc]
  congr 1
  field_simp

/-- Closed-form eigenbasis coordinates of `prIter` on any `InLSClass` instance. -/
lemma prIter_eigen_formula {d t : ℕ} {L : ℝ} (P : StochConvexProblem d)
    (H Q : Matrix (Fin d) (Fin d) ℝ) (eig : Fin d → ℝ) (eps : P.Xi → Fin d → ℝ)
    (hQQT : Q * Q.transpose = 1)
    (hH : H = Q.transpose * Matrix.diagonal eig * Q)
    (hgrad : ∀ w ξ, P.grad_f w ξ = H *ᵥ (w - P.w_star) - eps ξ)
    (ξs : Fin t → P.Xi) (r : Fin d) :
    ∀ (m : ℕ) (hm : m ≤ t),
      (Q *ᵥ (prIter L P ξs m hm - P.w_star)) r =
        (1 - eig r / L) ^ m * (Q *ᵥ (-P.w_star)) r +
          (1 / L) * ∑ j ∈ Finset.range m,
            (1 - eig r / L) ^ (m - 1 - j) *
              (if hj : j < t then (Q *ᵥ eps (ξs ⟨j, hj⟩)) r else 0) := by
  intro m
  induction m with
  | zero =>
      intro hm
      simp [prIter]
  | succ m ih =>
      intro hm
      have hm' : m ≤ t := Nat.le_of_succ_le hm
      have hrec : prIter L P ξs (m + 1) hm - P.w_star =
          (prIter L P ξs m hm' - P.w_star) -
            (1 / L) • (H *ᵥ (prIter L P ξs m hm' - P.w_star)) +
            (1 / L) • eps (ξs ⟨m, hm⟩) := by
        ext i
        simp only [prIter, hgrad, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        ring
      have hQH : Q * H = Matrix.diagonal eig * Q := by
        rw [hH, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hQQT, Matrix.one_mul]
      have hstep : (Q *ᵥ (prIter L P ξs (m + 1) hm - P.w_star)) r =
          (1 - eig r / L) * (Q *ᵥ (prIter L P ξs m hm' - P.w_star)) r +
            (1 / L) * (Q *ᵥ eps (ξs ⟨m, hm⟩)) r := by
        rw [hrec, Matrix.mulVec_add, Matrix.mulVec_sub, Matrix.mulVec_smul, Matrix.mulVec_smul,
          Matrix.mulVec_mulVec, hQH, ← Matrix.mulVec_mulVec]
        simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec_diagonal]
        ring
      have hm_lt : m < t := Nat.lt_of_succ_le hm
      rw [hstep, ih hm', Finset.sum_range_succ]
      simp only [hm_lt, ↓reduceDIte, Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
      have hshift :
          (1 - eig r / L) * ((1 / L) * ∑ j ∈ Finset.range m,
            (1 - eig r / L) ^ (m - 1 - j) *
              (if hj : j < t then (Q *ᵥ eps (ξs ⟨j, hj⟩)) r else 0)) =
          (1 / L) * ∑ j ∈ Finset.range m,
            (1 - eig r / L) ^ (m - j) *
              (if hj : j < t then (Q *ᵥ eps (ξs ⟨j, hj⟩)) r else 0) := by
        rw [mul_left_comm, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun j hj => ?_
        have hjm : j < m := Finset.mem_range.mp hj
        have hpow : m - j = (m - 1 - j) + 1 := by omega
        rw [hpow, pow_succ]
        ring
      rw [mul_add, hshift]
      rw [pow_succ']
      ring

/-- Unified risk bound for `polyakRuppertSGD d t L` on any instance `P ∈ InLSClass d μ L D σ`:
returns both the uniform `μ = 0` bound `(L D² + σ² d) / (2 t)` and (when `0 < μ`)
the strongly convex bound `σ² d / (2 t) + L² D² / (2 μ t²)`. -/
theorem polyakRuppertSGD_risk_bound {d t : ℕ} {μ L D σ : ℝ}
    (ht : 0 < t) (hL : 0 < L)
    {P : StochConvexProblem d} (hP : InLSClass d μ L D σ P) :
    detAlgoRisk (polyakRuppertSGD d t L) P ≤ (L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (2 * (t : ℝ)) ∧
    (0 < μ → detAlgoRisk (polyakRuppertSGD d t L) P ≤
      σ ^ 2 * (d : ℝ) / (2 * (t : ℝ)) + L ^ 2 * D ^ 2 / (2 * μ * (t : ℝ) ^ 2)) := by
  rcases hP with ⟨H, Q, eig, eps, hQTQ, hQQT, heig, hH, hwstar, hexcess, hgrad, hmean, hcov⟩
  have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht
  -- Express `Q *ᵥ (execOutput - w*)` coordinate-wise via geometric sums
  let q : Fin d → ℝ := fun r => 1 - eig r / L
  let bcoef : Fin d → ℝ := fun r => (1 / (t : ℝ)) * ∑ m ∈ Finset.range t, (q r) ^ (m + 1)
  let ccoef : Fin d → Fin t → ℝ := fun r j =>
    (1 / (L * (t : ℝ))) * ∑ k ∈ Finset.range (t - j.1), (q r) ^ k
  have hout_coord : ∀ (ξs : Fin t → P.Xi) (r : Fin d),
      (Q *ᵥ (execOutput (polyakRuppertSGD d t L) P ξs - P.w_star)) r =
        bcoef r * (Q *ᵥ (-P.w_star)) r +
          ∑ j : Fin t, ccoef r j * (Q *ᵥ eps (ξs j)) r := by
    intro ξs r
    have havg : execOutput (polyakRuppertSGD d t L) P ξs - P.w_star =
        (1 / (t : ℝ)) • ∑ m : Fin t, (prIter L P ξs (m.1 + 1) m.2 - P.w_star) := by
      ext i
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply,
        execOutput_polyakRuppertSGD ht P ξs i, Finset.sum_sub_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [ht_pos.ne']
      simp [Pi.mul_apply]
    rw [havg, Matrix.mulVec_smul]
    have hlin : (Q *ᵥ ∑ m : Fin t, (prIter L P ξs (m.1 + 1) m.2 - P.w_star)) r =
        ∑ m : Fin t, (Q *ᵥ (prIter L P ξs (m.1 + 1) m.2 - P.w_star)) r := by
      simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Finset.mul_sum]
      rw [Finset.sum_comm]
    simp only [Pi.smul_apply, smul_eq_mul, hlin]
    have hform : ∀ m : Fin t,
        (Q *ᵥ (prIter L P ξs (m.1 + 1) m.2 - P.w_star)) r =
          (q r) ^ (m.1 + 1) * (Q *ᵥ (-P.w_star)) r +
            (1 / L) * ∑ j : Fin t,
              if j.1 ≤ m.1 then (q r) ^ (m.1 - j.1) * (Q *ᵥ eps (ξs j)) r else 0 := by
      intro m
      rw [prIter_eigen_formula P H Q eig eps hQQT hH hgrad ξs r (m.1 + 1) m.2]
      congr 1
      congr 1
      symm
      rw [← Finset.sum_filter]
      refine Finset.sum_bij (fun (j : Fin t) _ => j.1) ?_ ?_ ?_ ?_
      · intro j hj
        exact Finset.mem_range.mpr (Nat.lt_succ_of_le (Finset.mem_filter.mp hj).2)
      · intro j₁ _ j₂ _ h; exact Fin.ext h
      · intro k hk
        have hkm : k ≤ m.1 := Nat.le_of_lt_succ (Finset.mem_range.mp hk)
        exact ⟨⟨k, lt_of_le_of_lt hkm m.2⟩,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, hkm⟩, rfl⟩
      · intro j _
        simp only [q, Nat.add_sub_cancel, j.2, ↓reduceDIte, Fin.eta]
    simp_rw [hform, Finset.sum_add_distrib]
    rw [mul_add]
    congr 1
    · rw [← Finset.sum_mul, Fin.sum_univ_eq_sum_range (fun m => (q r) ^ (m + 1))]
      simp only [bcoef]
      ring
    · rw [← Finset.mul_sum, Finset.sum_comm]
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hgeom : (∑ m : Fin t, if j.1 ≤ m.1 then (q r) ^ (m.1 - j.1) * (Q *ᵥ eps (ξs j)) r else 0) =
          (∑ k ∈ Finset.range (t - j.1), (q r) ^ k) * (Q *ᵥ eps (ξs j)) r := by
        rw [← Finset.sum_filter, Finset.sum_mul]
        refine Finset.sum_bij (fun (m : Fin t) _ => m.1 - j.1) ?_ ?_ ?_ ?_
        · intro m hm
          have hjm : j.1 ≤ m.1 := (Finset.mem_filter.mp hm).2
          dsimp only
          exact Finset.mem_range.mpr (by omega)
        · intro m₁ hm₁ m₂ hm₂ h
          have h1 : j.1 ≤ m₁.1 := (Finset.mem_filter.mp hm₁).2
          have h2 : j.1 ≤ m₂.1 := (Finset.mem_filter.mp hm₂).2
          dsimp only at h
          exact Fin.ext (by omega)
        · intro k hk
          have hk' : k < t - j.1 := Finset.mem_range.mp hk
          exact ⟨⟨j.1 + k, by omega⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.le_add_right _ _⟩,
            by simp⟩
        · intro m _; rfl
      rw [hgeom]
      simp only [ccoef]
      field_simp [hL.ne', ht_pos.ne']
  -- Excess risk in eigenbasis: `(1/2) ∑ r, eig r * ((Q *ᵥ e) r) ^ 2`
  have hexcess_eig : ∀ v : Fin d → ℝ,
      (1 / 2) * dotProduct v (H *ᵥ v) = (1 / 2) * ∑ r : Fin d, eig r * ((Q *ᵥ v) r) ^ 2 := by
    intro v
    congr 1
    rw [hH, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
      Matrix.vecMul_transpose]
    simp only [Matrix.mulVec_diagonal, dotProduct, sq]
    refine Finset.sum_congr rfl fun r _ => by ring
  -- Mean and variance of `η_r(ξ) = (Q *ᵥ eps ξ) r`
  have hη_mean : ∀ r : Fin d, ∑ ξ : P.Xi, P.prob ξ * (Q *ᵥ eps ξ) r = 0 := by
    intro r
    simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun i _ => ?_
    have : ∑ ξ : P.Xi, P.prob ξ * (Q r i * eps ξ i) =
        Q r i * ∑ ξ : P.Xi, P.prob ξ * eps ξ i := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ξ _ => by ring
    rw [this, hmean i, mul_zero]
  have hη_var : ∀ r : Fin d,
      ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2 ≤ σ ^ 2 * eig r := by
    intro r
    let v : Fin d → ℝ := Q.transpose *ᵥ Pi.single r 1
    have hdot_eps : ∀ ξ : P.Xi, (Q *ᵥ eps ξ) r = dotProduct (eps ξ) v := by
      intro ξ
      simp only [v, Matrix.mulVec, dotProduct, Matrix.transpose_apply, Pi.single_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [mul_comm]
    have hQv : Q *ᵥ v = Pi.single r 1 := by
      dsimp only [v]
      rw [Matrix.mulVec_mulVec, hQQT, Matrix.one_mulVec]
    have hvHv : dotProduct v (H *ᵥ v) = eig r := by
      rw [hH, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
        Matrix.vecMul_transpose, hQv]
      simp [Matrix.mulVec_diagonal, dotProduct, Pi.single_apply]
    have hc := hcov v
    rw [hvHv] at hc
    simpa [hdot_eps] using hc
  -- Compute exact `detAlgoRisk`
  have hdet_eq : detAlgoRisk (polyakRuppertSGD d t L) P =
      (1 / 2) * ∑ r : Fin d, eig r *
        ((bcoef r * (Q *ᵥ (-P.w_star)) r) ^ 2 +
          ∑ j : Fin t, (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2) := by
    unfold detAlgoRisk
    simp_rw [hexcess, hexcess_eig, hout_coord]
    have hrw : ∀ ξs : Fin t → P.Xi,
        trajProb P t ξs * ((1 / 2) * ∑ r : Fin d, eig r *
          (bcoef r * (Q *ᵥ (-P.w_star)) r + ∑ j : Fin t, ccoef r j * (Q *ᵥ eps (ξs j)) r) ^ 2) =
        ∑ r : Fin d, ((1 / 2) * eig r) *
          (trajProb P t ξs *
            (bcoef r * (Q *ᵥ (-P.w_star)) r + ∑ j : Fin t, ccoef r j * (Q *ᵥ eps (ξs j)) r) ^ 2) := by
      intro ξs
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun r _ => by ring
    simp_rw [hrw]
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [← Finset.mul_sum]
    have horth := sum_trajProb_affine_sq P t
      (bcoef r * (Q *ᵥ (-P.w_star)) r)
      (fun j ξ => ccoef r j * (Q *ᵥ eps ξ) r)
      (fun j => by
        have : ∑ ξ : P.Xi, P.prob ξ * (ccoef r j * (Q *ᵥ eps ξ) r) =
            ccoef r j * ∑ ξ : P.Xi, P.prob ξ * (Q *ᵥ eps ξ) r := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ξ _ => by ring
        rw [this, hη_mean r, mul_zero])
    rw [horth]
    have hsq_pull : ∀ j : Fin t,
        ∑ ξ : P.Xi, P.prob ξ * (ccoef r j * (Q *ᵥ eps ξ) r) ^ 2 =
          (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2 := by
      intro j; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ξ _ => by ring
    simp_rw [hsq_pull]
    ring
  -- Bound variance term and bias term per coordinate `r`
  have hvar_r : ∀ r : Fin d,
      (1 / 2) * eig r * (∑ j : Fin t, (ccoef r j) ^ 2 *
        ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2) ≤ σ ^ 2 / (2 * (t : ℝ)) := by
    intro r
    rcases heig r with ⟨heig_pos, _, heig_le⟩
    have hq0 : 0 ≤ q r := by simp only [q]; rw [sub_nonneg, div_le_one hL]; exact heig_le
    have hq1 : q r < 1 := by simp only [q]; linarith [div_pos heig_pos hL]
    have hccoef_le : ∀ j : Fin t, (ccoef r j) ^ 2 ≤ 1 / (eig r * (t : ℝ)) ^ 2 := by
      intro j
      have hc_nn : 0 ≤ ccoef r j := by
        unfold ccoef
        refine mul_nonneg (by positivity) (Finset.sum_nonneg fun k _ => pow_nonneg hq0 k)
      have hgeom := one_sub_mul_geom_sum (q r) (t - j.1)
      have h1mq : 1 - q r = eig r / L := by simp [q]
      rw [h1mq] at hgeom
      have hsum_le : ∑ k ∈ Finset.range (t - j.1), (q r) ^ k ≤ L / eig r := by
        have hpow_nn : 0 ≤ (q r) ^ (t - j.1) := pow_nonneg hq0 _
        have h1 : (eig r / L) * ∑ k ∈ Finset.range (t - j.1), (q r) ^ k ≤ 1 := by linarith
        have hpos : 0 < eig r / L := div_pos heig_pos hL
        calc
          ∑ k ∈ Finset.range (t - j.1), (q r) ^ k
            = (L / eig r) * ((eig r / L) * ∑ k ∈ Finset.range (t - j.1), (q r) ^ k) := by
                field_simp [hL.ne', heig_pos.ne']
          _ ≤ (L / eig r) * 1 := mul_le_mul_of_nonneg_left h1 (by positivity)
          _ = L / eig r := mul_one _
      have hc_le : ccoef r j ≤ 1 / (eig r * (t : ℝ)) := by
        calc
          ccoef r j ≤ (1 / (L * (t : ℝ))) * (L / eig r) :=
            mul_le_mul_of_nonneg_left hsum_le (by positivity)
          _ = 1 / (eig r * (t : ℝ)) := by field_simp [hL.ne', heig_pos.ne', ht_pos.ne']
      have hsq := mul_self_le_mul_self hc_nn hc_le
      simpa [sq] using hsq
    have hsum_var : ∑ j : Fin t, (ccoef r j) ^ 2 *
        ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2 ≤
        (t : ℝ) * (1 / (eig r * (t : ℝ)) ^ 2 * (σ ^ 2 * eig r)) := by
      have hterm : ∀ j : Fin t,
          (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2 ≤
            1 / (eig r * (t : ℝ)) ^ 2 * (σ ^ 2 * eig r) := by
        intro j
        refine mul_le_mul (hccoef_le j) (hη_var r)
          (Finset.sum_nonneg fun ξ _ => mul_nonneg (P.prob_nonneg ξ) (sq_nonneg _))
          (by positivity)
      calc
        ∑ j : Fin t, (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2
          ≤ ∑ _j : Fin t, (1 / (eig r * (t : ℝ)) ^ 2 * (σ ^ 2 * eig r)) :=
            Finset.sum_le_sum fun j _ => hterm j
        _ = (t : ℝ) * (1 / (eig r * (t : ℝ)) ^ 2 * (σ ^ 2 * eig r)) := by
            simp [Finset.sum_const, nsmul_eq_mul]
    calc
      (1 / 2) * eig r * ∑ j : Fin t, (ccoef r j) ^ 2 *
          ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2
        ≤ (1 / 2) * eig r * ((t : ℝ) * (1 / (eig r * (t : ℝ)) ^ 2 * (σ ^ 2 * eig r))) :=
          mul_le_mul_of_nonneg_left hsum_var (by positivity)
      _ = σ ^ 2 / (2 * (t : ℝ)) := by field_simp [heig_pos.ne', ht_pos.ne']
  have hbias_r : ∀ r : Fin d,
      (1 / 2) * eig r * (bcoef r) ^ 2 ≤ L / (2 * (t : ℝ)) ∧
      (1 / 2) * eig r * (bcoef r) ^ 2 ≤ L ^ 2 / (2 * eig r * (t : ℝ) ^ 2) := by
    intro r
    rcases heig r with ⟨heig_pos, _, heig_le⟩
    have hq0 : 0 ≤ q r := by simp only [q]; rw [sub_nonneg, div_le_one hL]; exact heig_le
    have hq1 : q r ≤ 1 := by simp only [q]; linarith [div_pos heig_pos hL]
    have hgeom := one_sub_mul_geom_sum (q r) t
    have h1mq : 1 - q r = eig r / L := by simp [q]
    rw [h1mq] at hgeom
    have hsum_le1 : ∑ m ∈ Finset.range t, (q r) ^ (m + 1) ≤ (t : ℝ) := by
      calc
        ∑ m ∈ Finset.range t, (q r) ^ (m + 1) ≤ ∑ _m ∈ Finset.range t, (1 : ℝ) :=
          Finset.sum_le_sum fun m _ => pow_le_one₀ hq0 hq1
        _ = (t : ℝ) := by simp
    have hsum_le2 : ∑ m ∈ Finset.range t, (q r) ^ (m + 1) ≤ L / eig r := by
      have hfactor : ∑ m ∈ Finset.range t, (q r) ^ (m + 1) =
          q r * ∑ m ∈ Finset.range t, (q r) ^ m := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun m _ => pow_succ' _ _
      rw [hfactor]
      have hpow_nn : 0 ≤ (q r) ^ t := pow_nonneg hq0 t
      have hS_le : ∑ m ∈ Finset.range t, (q r) ^ m ≤ L / eig r := by
        have h1 : (eig r / L) * ∑ m ∈ Finset.range t, (q r) ^ m ≤ 1 := by linarith
        calc
          ∑ m ∈ Finset.range t, (q r) ^ m
            = (L / eig r) * ((eig r / L) * ∑ m ∈ Finset.range t, (q r) ^ m) := by
                field_simp [hL.ne', heig_pos.ne']
          _ ≤ (L / eig r) * 1 := mul_le_mul_of_nonneg_left h1 (by positivity)
          _ = L / eig r := mul_one _
      calc
        q r * ∑ m ∈ Finset.range t, (q r) ^ m ≤ 1 * (L / eig r) :=
          mul_le_mul hq1 hS_le (Finset.sum_nonneg fun m _ => pow_nonneg hq0 m) zero_le_one
        _ = L / eig r := one_mul _
    have hb_nn : 0 ≤ bcoef r :=
      mul_nonneg (by positivity) (Finset.sum_nonneg fun m _ => pow_nonneg hq0 _)
    have hb_le1 : bcoef r ≤ 1 := by
      calc
        bcoef r ≤ (1 / (t : ℝ)) * (t : ℝ) := mul_le_mul_of_nonneg_left hsum_le1 (by positivity)
        _ = 1 := by field_simp [ht_pos.ne']
    have hb_le2 : bcoef r ≤ L / (eig r * (t : ℝ)) := by
      calc
        bcoef r ≤ (1 / (t : ℝ)) * (L / eig r) := mul_le_mul_of_nonneg_left hsum_le2 (by positivity)
        _ = L / (eig r * (t : ℝ)) := by field_simp [heig_pos.ne', ht_pos.ne']
    constructor
    · have hbsq : (bcoef r) ^ 2 ≤ 1 * (L / (eig r * (t : ℝ))) := by
        rw [sq]; exact mul_le_mul hb_le1 hb_le2 hb_nn zero_le_one
      calc
        (1 / 2) * eig r * (bcoef r) ^ 2
          ≤ (1 / 2) * eig r * (1 * (L / (eig r * (t : ℝ)))) :=
            mul_le_mul_of_nonneg_left hbsq (by positivity)
        _ = L / (2 * (t : ℝ)) := by field_simp [heig_pos.ne', ht_pos.ne']
    · have hbsq : (bcoef r) ^ 2 ≤ (L / (eig r * (t : ℝ))) ^ 2 := by
        rw [sq, sq]; exact mul_self_le_mul_self hb_nn hb_le2
      calc
        (1 / 2) * eig r * (bcoef r) ^ 2
          ≤ (1 / 2) * eig r * (L / (eig r * (t : ℝ))) ^ 2 :=
            mul_le_mul_of_nonneg_left hbsq (by positivity)
        _ = L ^ 2 / (2 * eig r * (t : ℝ) ^ 2) := by field_simp [heig_pos.ne', ht_pos.ne']
  -- Norm preservation `∑ r, (Q *ᵥ (-w*)) r ^ 2 = normSq w* ≤ D ^ 2`
  have hQnorm : ∑ r : Fin d, ((Q *ᵥ (-P.w_star)) r) ^ 2 ≤ D ^ 2 := by
    have heq : ∑ r : Fin d, ((Q *ᵥ (-P.w_star)) r) ^ 2 = normSq P.w_star := by
      rw [normSq_eq_dotProduct]
      calc
        ∑ r : Fin d, ((Q *ᵥ (-P.w_star)) r) ^ 2
          = dotProduct (Q *ᵥ (-P.w_star)) (Q *ᵥ (-P.w_star)) := by simp [dotProduct, sq]
        _ = dotProduct ((Q *ᵥ (-P.w_star)) ᵥ* Q) (-P.w_star) := Matrix.dotProduct_mulVec _ _ _
        _ = dotProduct (Q.transpose *ᵥ (Q *ᵥ (-P.w_star))) (-P.w_star) := by
            rw [← Matrix.mulVec_transpose]
        _ = dotProduct ((Q.transpose * Q) *ᵥ (-P.w_star)) (-P.w_star) := by
            rw [Matrix.mulVec_mulVec]
        _ = dotProduct (-P.w_star) (-P.w_star) := by rw [hQTQ, Matrix.one_mulVec]
        _ = dotProduct P.w_star P.w_star := by simp [dotProduct]
    rw [heq]
    exact hwstar
  -- Assemble both bounds
  rw [hdet_eq]
  have hsplit : (1 / 2) * ∑ r : Fin d, eig r *
      ((bcoef r * (Q *ᵥ (-P.w_star)) r) ^ 2 +
        ∑ j : Fin t, (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2) =
      (∑ r : Fin d, ((1 / 2) * eig r * (bcoef r) ^ 2) * ((Q *ᵥ (-P.w_star)) r) ^ 2) +
      (∑ r : Fin d, (1 / 2) * eig r *
        ∑ j : Fin t, (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => by ring
  rw [hsplit]
  have hvar_sum : ∑ r : Fin d, (1 / 2) * eig r *
      ∑ j : Fin t, (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2 ≤
      σ ^ 2 * (d : ℝ) / (2 * (t : ℝ)) := by
    calc
      ∑ r : Fin d, (1 / 2) * eig r *
          ∑ j : Fin t, (ccoef r j) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * ((Q *ᵥ eps ξ) r) ^ 2
        ≤ ∑ _r : Fin d, (σ ^ 2 / (2 * (t : ℝ))) := Finset.sum_le_sum fun r _ => hvar_r r
      _ = σ ^ 2 * (d : ℝ) / (2 * (t : ℝ)) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  constructor
  · have hbias_sum : ∑ r : Fin d, ((1 / 2) * eig r * (bcoef r) ^ 2) * ((Q *ᵥ (-P.w_star)) r) ^ 2 ≤
        L * D ^ 2 / (2 * (t : ℝ)) := by
      calc
        ∑ r : Fin d, ((1 / 2) * eig r * (bcoef r) ^ 2) * ((Q *ᵥ (-P.w_star)) r) ^ 2
          ≤ ∑ r : Fin d, (L / (2 * (t : ℝ))) * ((Q *ᵥ (-P.w_star)) r) ^ 2 :=
            Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_right (hbias_r r).1 (sq_nonneg _)
        _ = (L / (2 * (t : ℝ))) * ∑ r : Fin d, ((Q *ᵥ (-P.w_star)) r) ^ 2 := by
            rw [← Finset.mul_sum]
        _ ≤ (L / (2 * (t : ℝ))) * D ^ 2 := mul_le_mul_of_nonneg_left hQnorm (by positivity)
        _ = L * D ^ 2 / (2 * (t : ℝ)) := by ring
    linarith [hbias_sum, hvar_sum, show L * D ^ 2 / (2 * (t : ℝ)) + σ ^ 2 * (d : ℝ) / (2 * (t : ℝ)) =
      (L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (2 * (t : ℝ)) by ring]
  · intro hμ
    have hbias_sum : ∑ r : Fin d, ((1 / 2) * eig r * (bcoef r) ^ 2) * ((Q *ᵥ (-P.w_star)) r) ^ 2 ≤
        L ^ 2 * D ^ 2 / (2 * μ * (t : ℝ) ^ 2) := by
      calc
        ∑ r : Fin d, ((1 / 2) * eig r * (bcoef r) ^ 2) * ((Q *ᵥ (-P.w_star)) r) ^ 2
          ≤ ∑ r : Fin d, (L ^ 2 / (2 * μ * (t : ℝ) ^ 2)) * ((Q *ᵥ (-P.w_star)) r) ^ 2 := by
            refine Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
            rcases heig r with ⟨heig_pos, hμ_le, _⟩
            calc
              (1 / 2) * eig r * (bcoef r) ^ 2 ≤ L ^ 2 / (2 * eig r * (t : ℝ) ^ 2) := (hbias_r r).2
              _ ≤ L ^ 2 / (2 * μ * (t : ℝ) ^ 2) := by
                gcongr
        _ = (L ^ 2 / (2 * μ * (t : ℝ) ^ 2)) * ∑ r : Fin d, ((Q *ᵥ (-P.w_star)) r) ^ 2 := by
            rw [← Finset.mul_sum]
        _ ≤ (L ^ 2 / (2 * μ * (t : ℝ) ^ 2)) * D ^ 2 :=
            mul_le_mul_of_nonneg_left hQnorm (by positivity)
        _ = L ^ 2 * D ^ 2 / (2 * μ * (t : ℝ) ^ 2) := by ring
    linarith

lemma minimaxRate_le_smooth {d t : ℕ} {L D σ : ℝ} (ht : 0 < t) (hL : 0 < L) :
    minimaxRate d (InLSClass d 0 L D σ) t ≤
      ENNReal.ofReal ((L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (2 * (t : ℝ))) := by
  refine iInf_le_of_le (polyakRuppertSGD d t L).toRand ?_
  refine iSup₂_le fun P hP => ?_
  rw [randAlgoRisk_toRand]
  exact ENNReal.ofReal_le_ofReal (polyakRuppertSGD_risk_bound ht hL hP).1

lemma minimaxRate_le_stronglyConvex {d t : ℕ} {μ L D σ : ℝ}
    (ht : 0 < t) (hμ : 0 < μ) (hL : 0 < L) :
    minimaxRate d (InLSClass d μ L D σ) t ≤
      ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * (t : ℝ)) + L ^ 2 * D ^ 2 / (2 * μ * (t : ℝ) ^ 2)) := by
  refine iInf_le_of_le (polyakRuppertSGD d t L).toRand ?_
  refine iSup₂_le fun P hP => ?_
  rw [randAlgoRisk_toRand]
  exact ENNReal.ofReal_le_ofReal ((polyakRuppertSGD_risk_bound ht hL hP).2 hμ)

/-! ### Section 3B: Elementary 2-Point Bernoulli Le Cam Lower Bound on `minimaxRate` -/

/-- Elementary pointwise Le Cam completing-the-square inequality:
`(a - δ)² p₊ + (a + δ)² p₋ ≥ 4 δ² p₊ p₋ / (p₊ + p₋)` for `p₊, p₋ > 0`. -/
lemma leCam_pointwise (a δ p_pos p_neg : ℝ) (hpos : 0 < p_pos) (hneg : 0 < p_neg) :
    4 * δ ^ 2 * (p_pos * p_neg / (p_pos + p_neg)) ≤
      (a - δ) ^ 2 * p_pos + (a + δ) ^ 2 * p_neg := by
  have hsum : 0 < p_pos + p_neg := by linarith
  have hsq : 0 ≤ ((p_pos + p_neg) * a - (p_pos - p_neg) * δ) ^ 2 := sq_nonneg _
  have hid : (p_pos + p_neg) * ((a - δ) ^ 2 * p_pos + (a + δ) ^ 2 * p_neg) -
      4 * δ ^ 2 * (p_pos * p_neg) =
      ((p_pos + p_neg) * a - (p_pos - p_neg) * δ) ^ 2 := by ring
  have hmul : 4 * δ ^ 2 * (p_pos * p_neg) ≤
      (p_pos + p_neg) * ((a - δ) ^ 2 * p_pos + (a + δ) ^ 2 * p_neg) := by linarith
  have hdiv := (div_le_iff₀ hsum).mpr (by linarith :
    4 * δ ^ 2 * (p_pos * p_neg) ≤ ((a - δ) ^ 2 * p_pos + (a + δ) ^ 2 * p_neg) * (p_pos + p_neg))
  simpa [mul_div_assoc] using hdiv

/-- 1D two-point Bernoulli Le Cam lower bound over `t` i.i.d. bits:
for any estimator `a : (Fin t → Bool) → ℝ` and `0 < δ < 1/2`,
`(1/2) ∑_x (P_{+δ}(x) (a x - δ)² + P_{-δ}(x) (a x + δ)²) ≥ δ² (1 - 4 δ²)^t`. -/
lemma leCam_1d_bernoulli {t : ℕ} {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ < 1 / 2)
    (a : (Fin t → Bool) → ℝ) :
    δ ^ 2 * (1 - 4 * δ ^ 2) ^ t ≤
      (1 / 2) * ∑ x : Fin t → Bool,
        ((∏ j : Fin t, bernBitProb δ (x j)) * (a x - δ) ^ 2 +
         (∏ j : Fin t, bernBitProb (-δ) (x j)) * (a x + δ) ^ 2) := by
  let pPos : (Fin t → Bool) → ℝ := fun x => ∏ j : Fin t, bernBitProb δ (x j)
  let pNeg : (Fin t → Bool) → ℝ := fun x => ∏ j : Fin t, bernBitProb (-δ) (x j)
  have hpPos_pos : ∀ x, 0 < pPos x := fun x =>
    Finset.prod_pos fun j _ => by cases x j <;> simp [bernBitProb] <;> linarith
  have hpNeg_pos : ∀ x, 0 < pNeg x := fun x =>
    Finset.prod_pos fun j _ => by cases x j <;> simp [bernBitProb] <;> linarith
  have hsum_pos : ∑ x : Fin t → Bool, pPos x = 1 := by
    unfold pPos
    rw [← Fintype.prod_sum (fun (_ : Fin t) b => bernBitProb δ b)]
    refine Finset.prod_eq_one fun _ _ => sum_bernBitProb δ
  have hsum_neg : ∑ x : Fin t → Bool, pNeg x = 1 := by
    unfold pNeg
    rw [← Fintype.prod_sum (fun (_ : Fin t) b => bernBitProb (-δ) b)]
    refine Finset.prod_eq_one fun _ _ => sum_bernBitProb (-δ)
  -- Affinity `∑_x √(pPos x * pNeg x) = (√(1 - 4 δ²))^t`
  have h1m4 : 0 ≤ 1 - 4 * δ ^ 2 := by nlinarith
  have haff : ∑ x : Fin t → Bool, Real.sqrt (pPos x * pNeg x) =
      (Real.sqrt (1 - 4 * δ ^ 2)) ^ t := by
    have hprod_sqrt : ∀ x : Fin t → Bool,
        Real.sqrt (pPos x * pNeg x) =
          ∏ j : Fin t, Real.sqrt (bernBitProb δ (x j) * bernBitProb (-δ) (x j)) := by
      intro x
      unfold pPos pNeg
      rw [← Finset.prod_mul_distrib]
      rw [Real.sqrt_prod Finset.univ (fun j _ => mul_nonneg
        (by cases x j <;> simp [bernBitProb] <;> linarith)
        (by cases x j <;> simp [bernBitProb] <;> linarith))]
    simp_rw [hprod_sqrt]
    rw [← Fintype.prod_sum (fun (_ : Fin t) b =>
      Real.sqrt (bernBitProb δ b * bernBitProb (-δ) b))]
    have hstep :
        ∑ b : Bool, Real.sqrt (bernBitProb δ b * bernBitProb (-δ) b) =
          Real.sqrt (1 - 4 * δ ^ 2) := by
      simp only [Fintype.sum_bool, bernBitProb, ↓reduceIte, Bool.false_eq_true]
      have hprod_eq : (1 / 2 + δ) * (1 / 2 + -δ) = (1 - 4 * δ ^ 2) / 4 := by ring
      have hprod_eq2 : (1 / 2 - δ) * (1 / 2 - -δ) = (1 - 4 * δ ^ 2) / 4 := by ring
      rw [hprod_eq, hprod_eq2, Real.sqrt_div h1m4, show Real.sqrt 4 = 2 by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
      ring
    rw [Finset.prod_congr rfl fun _ _ => hstep]
    simp
  -- Cauchy-Schwarz: `(∑ √(pPos * pNeg))² ≤ (∑ pPos*pNeg/(pPos+pNeg)) * (∑ (pPos+pNeg))`
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun x : Fin t → Bool => Real.sqrt (pPos x * pNeg x / (pPos x + pNeg x)))
    (fun x : Fin t → Bool => Real.sqrt (pPos x + pNeg x))
  have hlhs_cs : (∑ x : Fin t → Bool,
      Real.sqrt (pPos x * pNeg x / (pPos x + pNeg x)) * Real.sqrt (pPos x + pNeg x)) =
      ∑ x : Fin t → Bool, Real.sqrt (pPos x * pNeg x) := by
    refine Finset.sum_congr rfl fun x _ => ?_
    have hp : 0 < pPos x + pNeg x := add_pos (hpPos_pos x) (hpNeg_pos x)
    have hnn : 0 ≤ pPos x * pNeg x / (pPos x + pNeg x) :=
      div_nonneg (mul_nonneg (hpPos_pos x).le (hpNeg_pos x).le) hp.le
    rw [← Real.sqrt_mul hnn, div_mul_cancel₀ _ hp.ne']
  have hrhs1_cs : (∑ x : Fin t → Bool,
      Real.sqrt (pPos x * pNeg x / (pPos x + pNeg x)) ^ 2) =
      ∑ x : Fin t → Bool, pPos x * pNeg x / (pPos x + pNeg x) := by
    refine Finset.sum_congr rfl fun x _ => ?_
    have hp : 0 < pPos x + pNeg x := add_pos (hpPos_pos x) (hpNeg_pos x)
    exact Real.sq_sqrt (div_nonneg (mul_nonneg (hpPos_pos x).le (hpNeg_pos x).le) hp.le)
  have hrhs2_cs : (∑ x : Fin t → Bool, Real.sqrt (pPos x + pNeg x) ^ 2) = 2 := by
    have h1 : (∑ x : Fin t → Bool, Real.sqrt (pPos x + pNeg x) ^ 2) =
        ∑ x : Fin t → Bool, (pPos x + pNeg x) :=
      Finset.sum_congr rfl fun x _ =>
        Real.sq_sqrt (add_pos (hpPos_pos x) (hpNeg_pos x)).le
    rw [h1, Finset.sum_add_distrib, hsum_pos, hsum_neg]
    norm_num
  rw [hlhs_cs, hrhs1_cs, hrhs2_cs, haff, ← pow_mul, mul_comm t 2, pow_mul,
    Real.sq_sqrt h1m4] at hcs
  have hpoint : ∑ x : Fin t → Bool, 4 * δ ^ 2 * (pPos x * pNeg x / (pPos x + pNeg x)) ≤
      ∑ x : Fin t → Bool, (pPos x * (a x - δ) ^ 2 + pNeg x * (a x + δ) ^ 2) := by
    refine Finset.sum_le_sum fun x _ => ?_
    have hpt := leCam_pointwise (a x) δ (pPos x) (pNeg x) (hpPos_pos x) (hpNeg_pos x)
    linarith
  rw [← Finset.mul_sum] at hpoint
  have hδsq : 0 ≤ δ ^ 2 := sq_nonneg δ
  nlinarith

/-- Splitting a tuple `Fin d → α` at a single coordinate `i : Fin d`. -/
def splitCoordEquiv {d : ℕ} {α : Type*} (i : Fin d) :
    (Fin d → α) ≃ α × ({r : Fin d // r ≠ i} → α) where
  toFun := fun f => (f i, fun r => f r.1)
  invFun := fun p r => if h : r = i then p.1 else p.2 ⟨r, h⟩
  left_inv := fun f => by ext r; by_cases h : r = i <;> simp [h]
  right_inv := fun ⟨a, f⟩ => by
    apply Prod.ext
    · simp
    · funext ⟨r, hr⟩
      simp [hr]

/-- `execGrads` on `bernoulliLSInstance` does NOT depend on the bias vector `u`
(because `grad_f` is independent of `u`). -/
lemma execOutput_bernoulli_indep {d t : ℕ} {lam : ℝ} (hlam : 0 < lam) (σ : ℝ)
    {u₁ u₂ : Fin d → ℝ} (hu₁ : ∀ i, |u₁ i| ≤ 1 / 2) (hu₂ : ∀ i, |u₂ i| ≤ 1 / 2)
    (A : FirstOrderAlgorithm d t) (ξs : Fin t → Fin d → Bool) :
    execOutput A (bernoulliLSInstance d hlam σ hu₁) ξs =
      execOutput A (bernoulliLSInstance d hlam σ hu₂) ξs := by
  have hgrads : ∀ (n : ℕ) (hn : n ≤ t),
      execGrads A (bernoulliLSInstance d hlam σ hu₁) ξs n hn =
        execGrads A (bernoulliLSInstance d hlam σ hu₂) ξs n hn := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
        intro hn
        unfold execGrads
        dsimp only
        rw [ih (Nat.le_of_succ_le hn)]
        rfl
  unfold execOutput
  rw [hgrads t le_rfl]

/-- Deterministic `d`-dimensional Le Cam lower bound on `InLSClass d μ L D σ` for every
`t ≥ 1`, `d ≥ 1`, `0 < L`, `μ ≤ L`, `0 < D`, `0 < σ`. -/
theorem det_minimax_lower_bound {d t : ℕ} {μ L D σ : ℝ}
    (hd : 0 < d) (ht : 0 < t) (hL : 0 < L) (hμL : μ ≤ L) (hD : 0 < D) (hσ : 0 < σ) :
    ∃ (δ : ℝ) (hu : ∀ s : Fin d → Bool, ∀ i : Fin d, |radSign (s i) * δ| ≤ 1 / 2),
      0 < δ ∧
      (∀ s : Fin d → Bool,
        InLSClass d μ L D σ (bernoulliLSInstance d hL σ (hu s))) ∧
      ∀ A : FirstOrderAlgorithm d t,
        σ ^ 2 * (d : ℝ) * δ ^ 2 ≤
          (1 / (2 : ℝ) ^ d) * ∑ s : Fin d → Bool,
            detAlgoRisk A (bernoulliLSInstance d hL σ (hu s)) := by
  let δ : ℝ := min (1 / (2 * Real.sqrt (2 * (t : ℝ))))
    (Real.sqrt L * D / (2 * σ * Real.sqrt (d : ℝ)))
  have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hδ_pos : 0 < δ := lt_min (by positivity) (by positivity)
  have hδ_le1 : δ ≤ 1 / (2 * Real.sqrt (2 * (t : ℝ))) := min_le_left _ _
  have hδ_le2 : δ ≤ Real.sqrt L * D / (2 * σ * Real.sqrt (d : ℝ)) := min_le_right _ _
  have h4δ2_le : 4 * δ ^ 2 ≤ 1 / (2 * (t : ℝ)) := by
    have hsq : δ ^ 2 ≤ (1 / (2 * Real.sqrt (2 * (t : ℝ)))) ^ 2 :=
      pow_le_pow_left₀ hδ_pos.le hδ_le1 2
    have hsqrt2t : Real.sqrt (2 * (t : ℝ)) ^ 2 = 2 * (t : ℝ) := Real.sq_sqrt (by positivity)
    have h1 : (1 / (2 * Real.sqrt (2 * (t : ℝ)))) ^ 2 = 1 / (8 * (t : ℝ)) := by
      rw [div_pow, one_pow, mul_pow, hsqrt2t]; ring
    rw [h1] at hsq
    calc
      4 * δ ^ 2 ≤ 4 * (1 / (8 * (t : ℝ))) := by linarith
      _ = 1 / (2 * (t : ℝ)) := by ring
  have hδ_lt_half : δ < 1 / 2 := by
    have ht1 : (1 : ℝ) ≤ (t : ℝ) := Nat.one_le_cast.mpr ht
    have h4 : 4 * δ ^ 2 ≤ 1 / 2 := by
      calc
        4 * δ ^ 2 ≤ 1 / (2 * (t : ℝ)) := h4δ2_le
        _ ≤ 1 / (2 * 1) := by gcongr
        _ = 1 / 2 := by norm_num
    nlinarith
  have hu_bound : ∀ s : Fin d → Bool, ∀ i : Fin d, |radSign (s i) * δ| ≤ 1 / 2 := by
    intro s i
    rw [abs_mul, show |radSign (s i)| = 1 by cases s i <;> simp [radSign],
      one_mul, abs_of_pos hδ_pos]
    exact hδ_lt_half.le
  have hw_bound : ∀ s : Fin d → Bool,
      normSq (fun i => (2 * σ / Real.sqrt L) * (radSign (s i) * δ)) ≤ D ^ 2 := by
    intro s
    unfold normSq
    have hterm : ∀ i : Fin d,
        ((2 * σ / Real.sqrt L) * (radSign (s i) * δ)) ^ 2 = (4 * σ ^ 2 / L) * δ ^ 2 := by
      intro i
      have hsqL : Real.sqrt L ^ 2 = L := Real.sq_sqrt hL.le
      have hrad : (radSign (s i)) ^ 2 = 1 := radSign_sq (s i)
      calc
        ((2 * σ / Real.sqrt L) * (radSign (s i) * δ)) ^ 2
          = (4 * σ ^ 2 / Real.sqrt L ^ 2) * (radSign (s i)) ^ 2 * δ ^ 2 := by ring
        _ = (4 * σ ^ 2 / L) * 1 * δ ^ 2 := by rw [hsqL, hrad]
        _ = (4 * σ ^ 2 / L) * δ ^ 2 := by ring
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hδsq2 : δ ^ 2 ≤ L * D ^ 2 / (4 * σ ^ 2 * (d : ℝ)) := by
      have hsq := pow_le_pow_left₀ hδ_pos.le hδ_le2 2
      have hsqL : Real.sqrt L ^ 2 = L := Real.sq_sqrt hL.le
      have hsqd : Real.sqrt (d : ℝ) ^ 2 = (d : ℝ) := Real.sq_sqrt hd_pos.le
      have hrw : (Real.sqrt L * D / (2 * σ * Real.sqrt (d : ℝ))) ^ 2 =
          L * D ^ 2 / (4 * σ ^ 2 * (d : ℝ)) := by
        rw [div_pow, mul_pow, mul_pow, mul_pow, hsqL, hsqd]
        ring
      rwa [hrw] at hsq
    calc
      (d : ℝ) * (4 * σ ^ 2 / L * δ ^ 2)
        ≤ (d : ℝ) * (4 * σ ^ 2 / L * (L * D ^ 2 / (4 * σ ^ 2 * (d : ℝ)))) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hδsq2 (by positivity)) hd_pos.le
      _ = D ^ 2 := by field_simp [hL.ne', hσ.ne', hd_pos.ne']
  refine ⟨δ, hu_bound, hδ_pos,
    fun s => bernoulliLSInstance_inLSClass hL hμL le_rfl (hu_bound s) (hw_bound s), ?_⟩
  intro A
  -- Reference output `ŵ(ξs)` independent of `s`
  have hu0 : ∀ _i : Fin d, |(0 : ℝ)| ≤ 1 / 2 := fun _ => by norm_num
  let wHat : (Fin t → Fin d → Bool) → Fin d → ℝ :=
    fun ξs => execOutput A (bernoulliLSInstance d hL σ hu0) ξs
  have hwHat_eq : ∀ (s : Fin d → Bool) (ξs : Fin t → Fin d → Bool),
      execOutput A (bernoulliLSInstance d hL σ (hu_bound s)) ξs = wHat ξs := fun s ξs =>
    execOutput_bernoulli_indep hL σ (hu_bound s) hu0 A ξs
  -- Rewrite excess risk as `2 σ² ∑ i (a_i(ξs) - radSign (s i) δ)²`
  let aHat : (Fin t → Fin d → Bool) → Fin d → ℝ :=
    fun ξs i => (Real.sqrt L / (2 * σ)) * wHat ξs i
  have hexcess_rw : ∀ (s : Fin d → Bool) (ξs : Fin t → Fin d → Bool),
      (bernoulliLSInstance d hL σ (hu_bound s)).excess (wHat ξs) =
        2 * σ ^ 2 * ∑ i : Fin d, (aHat ξs i - radSign (s i) * δ) ^ 2 := by
    intro s ξs
    rw [bernoulliLSInstance_excess]
    unfold normSq
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.sub_apply, aHat]
    have hsqL : Real.sqrt L ^ 2 = L := Real.sq_sqrt hL.le
    have h3 : Real.sqrt L ^ 3 = L * Real.sqrt L := by rw [pow_succ, hsqL]
    have h4 : Real.sqrt L ^ 4 = L ^ 2 := by rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, hsqL]
    have hrtL : Real.sqrt L ≠ 0 := (Real.sqrt_pos.mpr hL).ne'
    field_simp [hσ.ne', hrtL]
    ring_nf
    simp only [hsqL, h3, h4]
    ring
  -- Factor `trajProb` by coordinate `i : Fin d`
  let colProb : Bool → (Fin t → Bool) → ℝ :=
    fun b x => ∏ j : Fin t, bernBitProb (radSign b * δ) (x j)
  have htraj_factor : ∀ (s : Fin d → Bool) (ξs : Fin t → Fin d → Bool),
      trajProb (bernoulliLSInstance d hL σ (hu_bound s)) t ξs =
        ∏ r : Fin d, colProb (s r) (fun j => ξs j r) := by
    intro s ξs
    unfold trajProb bernoulliLSInstance bernVecProb colProb
    dsimp only
    exact Finset.prod_comm
  -- Coordinate-wise lower bound
  have hcoord_lb : ∀ i : Fin d,
      δ ^ 2 * (1 - 4 * δ ^ 2) ^ t ≤
        (1 / (2 : ℝ) ^ d) * ∑ s : Fin d → Bool, ∑ ξs : Fin t → Fin d → Bool,
          (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) * (aHat ξs i - radSign (s i) * δ) ^ 2 := by
    intro i
    -- Split `s` via `splitCoordEquiv i` and `ξs` via transpose + `splitCoordEquiv i`
    let eS := splitCoordEquiv (α := Bool) i
    let eX : (Fin t → Fin d → Bool) ≃ (Fin t → Bool) × ({r : Fin d // r ≠ i} → Fin t → Bool) :=
      (Equiv.piComm (fun _ _ => Bool)).trans (splitCoordEquiv (α := Fin t → Bool) i)
    -- Rewrite the double sum over `(s_i, s')` and `(x_i, x')`
    have hsum_split :
        ∑ s : Fin d → Bool, ∑ ξs : Fin t → Fin d → Bool,
          (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
            (aHat ξs i - radSign (s i) * δ) ^ 2 =
        ∑ s' : {r : Fin d // r ≠ i} → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
          (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
          ∑ s_i : Bool, ∑ x_i : Fin t → Bool,
            colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2 := by
      rw [← Equiv.sum_comp eS.symm]
      simp_rw [← Equiv.sum_comp eX.symm]
      rw [Fintype.sum_prod_type]
      simp_rw [Fintype.sum_prod_type]
      -- Pull `s'` and `x'` to the outside
      calc
        ∑ s_i : Bool, ∑ s' : {r : Fin d // r ≠ i} → Bool,
            ∑ x_i : Fin t → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              (∏ r : Fin d, colProb (eS.symm (s_i, s') r) (fun j => eX.symm (x_i, x') j r)) *
                (aHat (eX.symm (x_i, x')) i - radSign (eS.symm (s_i, s') i) * δ) ^ 2
          = ∑ s_i : Bool, ∑ s' : {r : Fin d // r ≠ i} → Bool,
              ∑ x_i : Fin t → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                  (colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2) := by
            refine Finset.sum_congr rfl fun s_i _ => Finset.sum_congr rfl fun s' _ =>
              Finset.sum_congr rfl fun x_i _ => Finset.sum_congr rfl fun x' _ => ?_
            have hsi : eS.symm (s_i, s') i = s_i := by simp [eS, splitCoordEquiv]
            have hprod : ∏ r : Fin d, colProb (eS.symm (s_i, s') r)
                (fun j => eX.symm (x_i, x') j r) =
                colProb s_i x_i * ∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r) := by
              rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
              congr 1
              · have hxi : (fun j => eX.symm (x_i, x') j i) = x_i := by
                  ext j; simp [eX, splitCoordEquiv, Function.swap]
                rw [hsi, hxi]
              · refine Finset.prod_bij (fun (r : Fin d) hr =>
                    (⟨r, Finset.ne_of_mem_erase hr⟩ : {r : Fin d // r ≠ i})) ?_ ?_ ?_ ?_
                · intro r _; exact Finset.mem_univ _
                · intro r₁ _ r₂ _ h; exact congrArg Subtype.val h
                · intro r _; exact ⟨r.1, Finset.mem_erase.mpr ⟨r.2, Finset.mem_univ _⟩, rfl⟩
                · intro r hr
                  have hri : r ≠ i := Finset.ne_of_mem_erase hr
                  have hsr : eS.symm (s_i, s') r = s' ⟨r, hri⟩ := by
                    simp [eS, splitCoordEquiv, hri]
                  have hxr : (fun j => eX.symm (x_i, x') j r) = x' ⟨r, hri⟩ := by
                    ext j; simp [eX, splitCoordEquiv, Function.swap, hri]
                  rw [hsr, hxr]
            rw [hsi, hprod]
            ring
        _ = ∑ s' : {r : Fin d // r ≠ i} → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
              ∑ s_i : Bool, ∑ x_i : Fin t → Bool,
                colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2 := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun s' _ => ?_
            simp_rw [Finset.mul_sum]
            calc
              ∑ s_i : Bool, ∑ x_i : Fin t → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                  (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                    (colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2)
                = ∑ s_i : Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool, ∑ x_i : Fin t → Bool,
                    (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                      (colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2) :=
                  Finset.sum_congr rfl fun _ _ => Finset.sum_comm
              _ = ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool, ∑ s_i : Bool, ∑ x_i : Fin t → Bool,
                    (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                      (colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2) :=
                  Finset.sum_comm
    rw [hsum_split]
    -- Apply 1D Le Cam to the inner `(s_i, x_i)` sum for every `(s', x')`
    have hinner : ∀ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
        2 * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t) ≤
          ∑ s_i : Bool, ∑ x_i : Fin t → Bool,
            colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2 := by
      intro x'
      have h1d := leCam_1d_bernoulli hδ_pos.le hδ_lt_half (fun x_i => aHat (eX.symm (x_i, x')) i)
      simp only [Fintype.sum_bool, radSign, ↓reduceIte, Bool.false_eq_true, one_mul, neg_mul,
        sub_neg_eq_add, colProb]
      rw [← Finset.sum_add_distrib]
      linarith
    have hrest_nn : ∀ (s' : {r : Fin d // r ≠ i} → Bool)
        (x' : {r : Fin d // r ≠ i} → Fin t → Bool),
        0 ≤ ∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r) := fun s' x' =>
      Finset.prod_nonneg fun r _ => Finset.prod_nonneg fun j _ =>
        bernBitProb_nonneg (hu_bound (fun _ => s' r) i) (x' r j)
    have hsum_x' : ∀ s' : {r : Fin d // r ≠ i} → Bool,
        ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
          ∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r) = 1 := by
      intro s'
      rw [← Fintype.prod_sum (fun r x => colProb (s' r) x)]
      refine Finset.prod_eq_one fun r _ => ?_
      unfold colProb
      rw [← Fintype.prod_sum (fun (_ : Fin t) b => bernBitProb (radSign (s' r) * δ) b)]
      refine Finset.prod_eq_one fun _ _ => sum_bernBitProb _
    have hcard_s' : (Fintype.card ({r : Fin d // r ≠ i} → Bool) : ℝ) = (2 : ℝ) ^ (d - 1) := by
      have hcard_ne : Fintype.card {r : Fin d // r ≠ i} = d - 1 := by
        rw [Fintype.card_subtype_compl, Fintype.card_fin]
        have h1 : Fintype.card {r : Fin d // r = i} = 1 := Fintype.card_unique
        omega
      rw [Fintype.card_fun, Fintype.card_bool, hcard_ne]
      push_cast
      rfl
    have hpow_d : (2 : ℝ) ^ d = 2 * (2 : ℝ) ^ (d - 1) := by
      have hd1 : d = (d - 1) + 1 := (Nat.sub_add_cancel hd).symm
      conv_lhs => rw [hd1]
      rw [pow_succ']
    calc
      δ ^ 2 * (1 - 4 * δ ^ 2) ^ t
        = (1 / (2 : ℝ) ^ d) * ((2 : ℝ) ^ (d - 1) * (2 * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t))) := by
            rw [hpow_d]; field_simp [pow_ne_zero (d - 1) (two_ne_zero (α := ℝ))]
      _ = (1 / (2 : ℝ) ^ d) * ∑ s' : {r : Fin d // r ≠ i} → Bool,
            ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                (2 * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t)) := by
            congr 1
            symm
            have hinner_eq : ∀ s' : {r : Fin d // r ≠ i} → Bool,
                ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                  (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                    (2 * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t)) =
                2 * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t) := fun s' => by
              rw [← Finset.sum_mul, hsum_x' s', one_mul]
            simp_rw [hinner_eq]
            rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, hcard_s']
      _ ≤ (1 / (2 : ℝ) ^ d) * ∑ s' : {r : Fin d // r ≠ i} → Bool,
            ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) *
                ∑ s_i : Bool, ∑ x_i : Fin t → Bool,
                  colProb s_i x_i * (aHat (eX.symm (x_i, x')) i - radSign s_i * δ) ^ 2 := by
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s' _ =>
              Finset.sum_le_sum fun x' _ =>
                mul_le_mul_of_nonneg_left (hinner x') (hrest_nn s' x')) (by positivity)
  -- Sum over all coordinates `i : Fin d` and apply Bernoulli `(1 - 4 δ²)^t ≥ 1/2`
  have htotal : 2 * σ ^ 2 * (d : ℝ) * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t) ≤
      (1 / (2 : ℝ) ^ d) * ∑ s : Fin d → Bool,
        detAlgoRisk A (bernoulliLSInstance d hL σ (hu_bound s)) := by
    have hdet_rw : (1 / (2 : ℝ) ^ d) * ∑ s : Fin d → Bool,
        detAlgoRisk A (bernoulliLSInstance d hL σ (hu_bound s)) =
        (2 * σ ^ 2) * ∑ i : Fin d, (1 / (2 : ℝ) ^ d) *
          ∑ s : Fin d → Bool, ∑ ξs : Fin t → Fin d → Bool,
            (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
              (aHat ξs i - radSign (s i) * δ) ^ 2 := by
      unfold detAlgoRisk
      simp_rw [hwHat_eq, hexcess_rw, htraj_factor]
      rw [Finset.mul_sum]
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun ξs _ => ?_
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hdet_rw]
    calc
      2 * σ ^ 2 * (d : ℝ) * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t)
        = (2 * σ ^ 2) * ∑ _i : Fin d, (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t) := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
      _ ≤ (2 * σ ^ 2) * ∑ i : Fin d, (1 / (2 : ℝ) ^ d) *
            ∑ s : Fin d → Bool, ∑ ξs : Fin t → Fin d → Bool,
              (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
                (aHat ξs i - radSign (s i) * δ) ^ 2 :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hcoord_lb i) (by positivity)
  have hbern : 1 / 2 ≤ (1 - 4 * δ ^ 2) ^ t := by
    have h4le1 : 4 * δ ^ 2 ≤ 1 := by
      have ht1 : (1 : ℝ) ≤ (t : ℝ) := Nat.one_le_cast.mpr ht
      have h1 : 1 / (2 * (t : ℝ)) ≤ 1 / 2 := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]; linarith
      linarith
    have hb := one_sub_mul_le_pow_self (show 0 ≤ 4 * δ ^ 2 by positivity) h4le1 t
    have ht_mul : (t : ℝ) * (4 * δ ^ 2) ≤ 1 / 2 := by
      calc
        (t : ℝ) * (4 * δ ^ 2) ≤ (t : ℝ) * (1 / (2 * (t : ℝ))) :=
          mul_le_mul_of_nonneg_left h4δ2_le ht_pos.le
        _ = 1 / 2 := by field_simp [ht_pos.ne']
    linarith
  have hstep : σ ^ 2 * (d : ℝ) * δ ^ 2 ≤
      2 * σ ^ 2 * (d : ℝ) * (δ ^ 2 * (1 - 4 * δ ^ 2) ^ t) := by
    have hnn : 0 ≤ 2 * σ ^ 2 * (d : ℝ) * δ ^ 2 := by positivity
    nlinarith
  exact le_trans hstep htotal

/-- Strictly positive lower bound on `minimaxRate d (InLSClass d μ L D σ) t` over ALL
randomized adaptive `t`-query algorithms (`t ≥ 1`, `d ≥ 1`, `0 < L`, `μ ≤ L`, `0 < D`, `0 < σ`). -/
theorem minimaxRate_pos {d t : ℕ} {μ L D σ : ℝ}
    (hd : 0 < d) (ht : 0 < t) (hL : 0 < L) (hμL : μ ≤ L) (hD : 0 < D) (hσ : 0 < σ) :
    0 < minimaxRate d (InLSClass d μ L D σ) t := by
  obtain ⟨δ, hu, hδ_pos, hP_in, hdet⟩ :=
    det_minimax_lower_bound hd ht hL hμL hD hσ
  have hc_pos : 0 < σ ^ 2 * (d : ℝ) * δ ^ 2 := by
    have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
    positivity
  refine lt_of_lt_of_le (ENNReal.ofReal_pos.mpr hc_pos) ?_
  refine le_iInf fun A => ?_
  -- Average over `s : Fin d → Bool` in `ENNReal`, commute with `tsum` unconditionally!
  let c : ENNReal := ENNReal.ofReal (1 / (2 : ℝ) ^ d)
  have hc_sum : ∑ _s : Fin d → Bool, c = 1 := by
    simp only [c, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
      Fintype.card_fin, nsmul_eq_mul]
    rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
    simp only [Nat.cast_pow, Nat.cast_ofNat]
    rw [mul_one_div_cancel (pow_ne_zero d (two_ne_zero (α := ℝ))), ENNReal.ofReal_one]
  have hsup_ge_avg :
      ∑ s : Fin d → Bool, c * randAlgoRisk A (bernoulliLSInstance d hL σ (hu s)) ≤
      ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
    calc
      ∑ s : Fin d → Bool, c * randAlgoRisk A (bernoulliLSInstance d hL σ (hu s))
        ≤ ∑ _s : Fin d → Bool,
            c * ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
          refine Finset.sum_le_sum fun s _ => mul_le_mul_right ?_ c
          exact le_iSup₂_of_le (bernoulliLSInstance d hL σ (hu s)) (hP_in s) le_rfl
      _ = (∑ _s : Fin d → Bool, c) *
            ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
          rw [Finset.sum_mul]
      _ = ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
          rw [hc_sum, one_mul]
  refine le_trans ?_ hsup_ge_avg
  unfold randAlgoRisk
  simp_rw [← ENNReal.tsum_mul_left]
  have htsum_fin : ∀ (S : Finset (Fin d → Bool)) (F : (Fin d → Bool) → A.Seed → ENNReal),
      ∑ s ∈ S, ∑' ω : A.Seed, F s ω = ∑' ω : A.Seed, ∑ s ∈ S, F s ω := by
    intro S F
    induction S using Finset.cons_induction with
    | empty => simp
    | cons a s ha ih =>
        simp only [Finset.sum_cons, ih, ENNReal.tsum_add]
  rw [htsum_fin Finset.univ]
  have hterm : ∀ ω : A.Seed,
      A.weight ω * ENNReal.ofReal (σ ^ 2 * (d : ℝ) * δ ^ 2) ≤
        ∑ s : Fin d → Bool,
          c * (A.weight ω * ENNReal.ofReal
            (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) := by
    intro ω
    have hrw : ∑ s : Fin d → Bool,
        c * (A.weight ω * ENNReal.ofReal
          (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) =
        A.weight ω * ENNReal.ofReal ((1 / (2 : ℝ) ^ d) * ∑ s : Fin d → Bool,
          detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s))) := by
      have hcomm : ∀ s : Fin d → Bool,
          c * (A.weight ω * ENNReal.ofReal
            (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) =
          A.weight ω * (c * ENNReal.ofReal
            (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) := fun _ => by ring
      simp_rw [hcomm, ← Finset.mul_sum]
      congr 1
      rw [ENNReal.ofReal_mul (by positivity),
        ENNReal.ofReal_sum_of_nonneg (fun s _ => detAlgoRisk_nonneg _ _)]
    rw [hrw]
    exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (hdet (A.algo ω))) (A.weight ω)
  calc
    ENNReal.ofReal (σ ^ 2 * (d : ℝ) * δ ^ 2)
      = (∑' ω : A.Seed, A.weight ω) * ENNReal.ofReal (σ ^ 2 * (d : ℝ) * δ ^ 2) := by
          rw [A.weight_sum, one_mul]
    _ = ∑' ω : A.Seed, A.weight ω * ENNReal.ofReal (σ ^ 2 * (d : ℝ) * δ ^ 2) := by
          rw [ENNReal.tsum_mul_right]
    _ ≤ ∑' ω : A.Seed, ∑ s : Fin d → Bool,
          c * (A.weight ω * ENNReal.ofReal
            (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) :=
          ENNReal.tsum_le_tsum hterm

lemma minimaxRate_ne_top_smooth {d t : ℕ} {L D σ : ℝ} (ht : 0 < t) (hL : 0 < L) :
    minimaxRate d (InLSClass d 0 L D σ) t ≠ ⊤ :=
  ne_top_of_le_ne_top ENNReal.ofReal_ne_top (minimaxRate_le_smooth ht hL)

lemma minimaxRate_ne_top_stronglyConvex {d t : ℕ} {μ L D σ : ℝ}
    (ht : 0 < t) (hμ : 0 < μ) (hL : 0 < L) :
    minimaxRate d (InLSClass d μ L D σ) t ≠ ⊤ :=
  ne_top_of_le_ne_top ENNReal.ofReal_ne_top (minimaxRate_le_stronglyConvex ht hμ hL)

/-! ## Section 4: Block Resolvent Decomposition & Shift Elimination -/

/-- Block strictly lower-triangular response kernel `K_λ = λ (I + λ M)⁻¹ M` (where `M = -A`),
defined directly by strong recursion on the row index `k`. -/
def K_mat {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ) :
    ℕ → ℕ → Matrix (Fin d) (Fin d) ℝ
  | k, j =>
      if j < k then
        lam • (-alg.A k j) -
          ∑ m : Fin k, (lam • (-alg.A k m.1)) * K_mat alg lam m.1 j
      else 0
termination_by k _ => k

lemma K_mat_eq_zero_of_le {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ) {k j : ℕ}
    (h : k ≤ j) : K_mat alg lam k j = 0 := by
  rw [K_mat, if_neg (not_lt.mpr h)]

lemma K_mat_rec {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ) (k j : ℕ) :
    K_mat alg lam k j + ∑ m ∈ Finset.range k, (lam • (-alg.A k m)) * K_mat alg lam m j =
      if j < k then lam • (-alg.A k j) else 0 := by
  rw [K_mat]
  by_cases hjk : j < k
  · simp only [hjk, ↓reduceIte]
    rw [Fin.sum_univ_eq_sum_range (fun m => (lam • (-alg.A k m)) * K_mat alg lam m j)]
    abel
  · simp only [hjk, ↓reduceIte, zero_add]
    refine Finset.sum_eq_zero fun m hm => ?_
    have hmj : m ≤ j := le_trans (Nat.le_of_lt (Finset.mem_range.mp hm)) (not_lt.mp hjk)
    rw [K_mat_eq_zero_of_le alg lam hmj, Matrix.mul_zero]

/-- Bias matrix `C_λ(k) = I_d - ∑_{j < k} K_λ(k, j)`. -/
def C_mat {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ) (k : ℕ) :
    Matrix (Fin d) (Fin d) ℝ :=
  1 - ∑ j ∈ Finset.range k, K_mat alg lam k j

/-- Deterministic offset contribution `β_λ(k) = b_k - ∑_{j < k} K_λ(k, j) b_j`. -/
def beta_vec {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ) (k : ℕ) : Fin d → ℝ :=
  alg.b k - ∑ j ∈ Finset.range k, K_mat alg lam k j *ᵥ alg.b j

/-- Matrix-vector sum helper: `(∑ j ∈ s, M j) *ᵥ v = ∑ j ∈ s, M j *ᵥ v`. -/
lemma sum_mulVec {d : ℕ} {ι : Type*} (s : Finset ι) (M : ι → Matrix (Fin d) (Fin d) ℝ)
    (v : Fin d → ℝ) :
    (∑ j ∈ s, M j) *ᵥ v = ∑ j ∈ s, M j *ᵥ v := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Matrix.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm

/-- Matrix-vector sum helper: `A *ᵥ (∑ j ∈ s, v j) = ∑ j ∈ s, A *ᵥ v j`. -/
lemma mulVec_sum {d : ℕ} {ι : Type*} (s : Finset ι) (A : Matrix (Fin d) (Fin d) ℝ)
    (v : ι → Fin d → ℝ) :
    A *ᵥ (∑ j ∈ s, v j) = ∑ j ∈ s, A *ᵥ v j := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Finset.mul_sum]
  exact Finset.sum_comm

/-- Exact closed-form error decomposition of `nonAdaptiveQueryFin` on `rademacherLSInstance`. -/
lemma nonAdaptiveQueryFin_rademacher_error {d k : ℕ} (alg : NonAdaptiveAlgorithm d)
    {lam : ℝ} (hlam : 0 < lam) (w_star : Fin d → ℝ) (σ : ℝ)
    (ξs : Fin k → Fin d → Bool) :
    ∀ (m : ℕ) (hm : m ≤ k),
      nonAdaptiveQueryFin alg (rademacherLSInstance d hlam w_star σ) ξs m hm - w_star =
        beta_vec alg lam m - C_mat alg lam m *ᵥ w_star +
          (1 / lam) • ∑ j : Fin m,
            K_mat alg lam m j.1 *ᵥ
              (fun i => σ * Real.sqrt lam * radSign (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩ i)) := by
  let eps : (Fin d → Bool) → Fin d → ℝ := fun ξ i => σ * Real.sqrt lam * radSign (ξ i)
  intro m
  induction m using Nat.strong_induction_on with
  | h m ih =>
      intro hm
      let e : ∀ l : ℕ, l ≤ k → Fin d → ℝ := fun l hl =>
        nonAdaptiveQueryFin alg (rademacherLSInstance d hlam w_star σ) ξs l hl - w_star
      -- Rewrite the query definition in terms of `e` and `M = -A`
      have hrec : e m hm + ∑ j : Fin m, (lam • (-alg.A m j.1)) *ᵥ
            e j.1 (le_trans (Nat.le_of_lt j.2) hm) =
          (alg.b m - w_star) +
            ∑ j : Fin m, (-alg.A m j.1) *ᵥ eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) := by
        dsimp only [e]
        rw [nonAdaptiveQueryFin_eq]
        have hgrad_rad : ∀ (w : Fin d → ℝ) (ξ : Fin d → Bool) (i : Fin d),
            (rademacherLSInstance d hlam w_star σ).grad_f w ξ i =
              lam * (w i - w_star i) - eps ξ i := fun _ _ _ => rfl
        ext i
        simp only [hgrad_rad, Pi.add_apply, Pi.sub_apply, Finset.sum_apply,
          Matrix.mulVec, dotProduct, Matrix.smul_apply, Matrix.neg_apply, smul_eq_mul, eps]
        have hsum_combine :
            (∑ j : Fin m, ∑ r : Fin d,
              alg.A m j.1 i r * (lam * (nonAdaptiveQueryFin alg
                (rademacherLSInstance d hlam w_star σ) ξs j.1 (le_trans (Nat.le_of_lt j.2) hm) r - w_star r) -
                σ * Real.sqrt lam * radSign (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩ r))) +
            (∑ j : Fin m, ∑ r : Fin d,
              lam * -(alg.A m j.1 i r) * (nonAdaptiveQueryFin alg
                (rademacherLSInstance d hlam w_star σ) ξs j.1 (le_trans (Nat.le_of_lt j.2) hm) r - w_star r)) =
            ∑ j : Fin m, ∑ r : Fin d,
              -(alg.A m j.1 i r) * (σ * Real.sqrt lam * radSign (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩ r)) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun r _ => by ring
        linarith
      -- Substitute IH into `∑ j : Fin m, (lam • (-alg.A m j)) *ᵥ e j`
      have hsub : ∑ j : Fin m, (lam • (-alg.A m j.1)) *ᵥ
            e j.1 (le_trans (Nat.le_of_lt j.2) hm) =
          (∑ j ∈ Finset.range m, K_mat alg lam m j *ᵥ alg.b j) -
          (∑ j ∈ Finset.range m, K_mat alg lam m j) *ᵥ w_star +
          ∑ j : Fin m, (-alg.A m j.1 - (1 / lam) • K_mat alg lam m j.1) *ᵥ
            eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) := by
        have hih_rw : ∀ j : Fin m,
            (lam • (-alg.A m j.1)) *ᵥ e j.1 (le_trans (Nat.le_of_lt j.2) hm) =
            (lam • (-alg.A m j.1)) *ᵥ beta_vec alg lam j.1 -
            (lam • (-alg.A m j.1)) *ᵥ (C_mat alg lam j.1 *ᵥ w_star) +
            (lam • (-alg.A m j.1)) *ᵥ ((1 / lam) • ∑ l : Fin j.1,
              K_mat alg lam j.1 l.1 *ᵥ
                eps (ξs ⟨l.1, lt_of_lt_of_le (lt_trans l.2 j.2) hm⟩)) := by
          intro j
          dsimp only [e]
          rw [ih j.1 j.2 (le_trans (Nat.le_of_lt j.2) hm), Matrix.mulVec_add, Matrix.mulVec_sub]
        simp_rw [hih_rw, Finset.sum_add_distrib, Finset.sum_sub_distrib]
        -- Helper: swap double sum over `j < m` and `l < j`
        have hswap_b :
            ∑ j : Fin m, (lam • (-alg.A m j.1)) *ᵥ beta_vec alg lam j.1 =
            ∑ l ∈ Finset.range m, K_mat alg lam m l *ᵥ alg.b l := by
          rw [Fin.sum_univ_eq_sum_range (fun j => (lam • (-alg.A m j)) *ᵥ beta_vec alg lam j)]
          simp only [beta_vec, Matrix.mulVec_sub, Finset.sum_sub_distrib]
          have hdouble :
              ∑ j ∈ Finset.range m, (lam • (-alg.A m j)) *ᵥ
                (∑ l ∈ Finset.range j, K_mat alg lam j l *ᵥ alg.b l) =
              ∑ l ∈ Finset.range m,
                (∑ j ∈ Finset.range m, (lam • (-alg.A m j)) * K_mat alg lam j l) *ᵥ alg.b l := by
            have h1 : ∀ j ∈ Finset.range m,
                (lam • (-alg.A m j)) *ᵥ (∑ l ∈ Finset.range j, K_mat alg lam j l *ᵥ alg.b l) =
                ∑ l ∈ Finset.range m, ((lam • (-alg.A m j)) * K_mat alg lam j l) *ᵥ alg.b l := by
              intro j hj
              rw [mulVec_sum]
              have hjm : j ≤ m := Nat.le_of_lt (Finset.mem_range.mp hj)
              rw [← Finset.sum_subset (Finset.range_mono hjm)]
              · refine Finset.sum_congr rfl fun l _ => Matrix.mulVec_mulVec _ _ _
              · intro l _ hlj
                have hjl : j ≤ l := not_lt.mp (by simpa [Finset.mem_range] using hlj)
                rw [K_mat_eq_zero_of_le alg lam hjl, Matrix.mul_zero, Matrix.zero_mulVec]
            rw [Finset.sum_congr rfl h1, Finset.sum_comm]
            refine Finset.sum_congr rfl fun l _ => (sum_mulVec _ _ _).symm
          rw [hdouble, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun l hl => ?_
          have hlm : l < m := Finset.mem_range.mp hl
          have hkr := K_mat_rec alg lam m l
          simp only [hlm, ↓reduceIte] at hkr
          rw [← Matrix.sub_mulVec]
          congr 1
          exact (eq_sub_of_add_eq hkr).symm
        have hswap_c :
            ∑ j : Fin m, (lam • (-alg.A m j.1)) *ᵥ (C_mat alg lam j.1 *ᵥ w_star) =
            (∑ l ∈ Finset.range m, K_mat alg lam m l) *ᵥ w_star := by
          rw [Fin.sum_univ_eq_sum_range (fun j => (lam • (-alg.A m j)) *ᵥ (C_mat alg lam j *ᵥ w_star)),
            sum_mulVec]
          simp only [C_mat, Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub,
            Finset.sum_sub_distrib]
          have hdouble :
              ∑ j ∈ Finset.range m, (lam • (-alg.A m j)) *ᵥ
                ((∑ l ∈ Finset.range j, K_mat alg lam j l) *ᵥ w_star) =
              ∑ l ∈ Finset.range m,
                (∑ j ∈ Finset.range m, (lam • (-alg.A m j)) * K_mat alg lam j l) *ᵥ w_star := by
            have h1 : ∀ j ∈ Finset.range m,
                (lam • (-alg.A m j)) *ᵥ ((∑ l ∈ Finset.range j, K_mat alg lam j l) *ᵥ w_star) =
                ∑ l ∈ Finset.range m, ((lam • (-alg.A m j)) * K_mat alg lam j l) *ᵥ w_star := by
              intro j hj
              rw [sum_mulVec, mulVec_sum]
              have hjm : j ≤ m := Nat.le_of_lt (Finset.mem_range.mp hj)
              rw [← Finset.sum_subset (Finset.range_mono hjm)]
              · refine Finset.sum_congr rfl fun l _ => Matrix.mulVec_mulVec _ _ _
              · intro l _ hlj
                have hjl : j ≤ l := not_lt.mp (by simpa [Finset.mem_range] using hlj)
                rw [K_mat_eq_zero_of_le alg lam hjl, Matrix.mul_zero, Matrix.zero_mulVec]
            rw [Finset.sum_congr rfl h1, Finset.sum_comm]
            refine Finset.sum_congr rfl fun l _ => (sum_mulVec _ _ _).symm
          rw [hdouble, ← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun l hl => ?_
          have hlm : l < m := Finset.mem_range.mp hl
          have hkr := K_mat_rec alg lam m l
          simp only [hlm, ↓reduceIte] at hkr
          rw [← Matrix.sub_mulVec]
          congr 1
          exact (eq_sub_of_add_eq hkr).symm
        have hswap_eps :
            ∑ j : Fin m, (lam • (-alg.A m j.1)) *ᵥ
              ((1 / lam) • ∑ l : Fin j.1, K_mat alg lam j.1 l.1 *ᵥ
                eps (ξs ⟨l.1, lt_of_lt_of_le (lt_trans l.2 j.2) hm⟩)) =
            ∑ l : Fin m, (-alg.A m l.1 - (1 / lam) • K_mat alg lam m l.1) *ᵥ
              eps (ξs ⟨l.1, lt_of_lt_of_le l.2 hm⟩) := by
          have h1 : ∀ j : Fin m,
              (lam • (-alg.A m j.1)) *ᵥ
                ((1 / lam) • ∑ l : Fin j.1, K_mat alg lam j.1 l.1 *ᵥ
                  eps (ξs ⟨l.1, lt_of_lt_of_le (lt_trans l.2 j.2) hm⟩)) =
              ∑ l : Fin m, ((1 / lam) • ((lam • (-alg.A m j.1)) * K_mat alg lam j.1 l.1)) *ᵥ
                eps (ξs ⟨l.1, lt_of_lt_of_le l.2 hm⟩) := by
            intro j
            rw [Matrix.mulVec_smul, mulVec_sum, Finset.smul_sum]
            have hleft : ∑ l : Fin j.1, (1 / lam) • ((lam • (-alg.A m j.1)) *ᵥ
                  (K_mat alg lam j.1 l.1 *ᵥ
                    eps (ξs ⟨l.1, lt_of_lt_of_le (lt_trans l.2 j.2) hm⟩))) =
                ∑ l ∈ Finset.univ.filter (fun l : Fin m => l.1 < j.1),
                  ((1 / lam) • ((lam • (-alg.A m j.1)) * K_mat alg lam j.1 l.1)) *ᵥ
                    eps (ξs ⟨l.1, lt_of_lt_of_le l.2 hm⟩) := by
              symm
              refine Finset.sum_bij (fun (l : Fin m) hl =>
                  (⟨l.1, (Finset.mem_filter.mp hl).2⟩ : Fin j.1)) ?_ ?_ ?_ ?_
              · intro _ _; exact Finset.mem_univ _
              · intro l₁ _ l₂ _ h; exact Fin.ext (by simpa using congrArg Fin.val h)
              · intro l _
                exact ⟨⟨l.1, lt_trans l.2 j.2⟩,
                  Finset.mem_filter.mpr ⟨Finset.mem_univ _, l.2⟩, rfl⟩
              · intro l _
                rw [Matrix.smul_mulVec, Matrix.mulVec_mulVec]
            rw [hleft]
            refine Finset.sum_subset (Finset.filter_subset _ _) fun l _ hl => ?_
            have hjl : j.1 ≤ l.1 := not_lt.mp fun hlt =>
              hl (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt⟩)
            rw [K_mat_eq_zero_of_le alg lam hjl, Matrix.mul_zero, smul_zero, Matrix.zero_mulVec]
          simp_rw [h1]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun l _ => ?_
          rw [← sum_mulVec]
          congr 1
          rw [← Finset.smul_sum, Fin.sum_univ_eq_sum_range (fun j =>
            (lam • (-alg.A m j)) * K_mat alg lam j l.1)]
          have hkr := K_mat_rec alg lam m l.1
          simp only [l.2, ↓reduceIte] at hkr
          have hsum_eq : ∑ j ∈ Finset.range m, (lam • (-alg.A m j)) * K_mat alg lam j l.1 =
              lam • (-alg.A m l.1) - K_mat alg lam m l.1 := eq_sub_of_add_eq' hkr
          rw [hsum_eq, smul_sub, smul_smul]
          have hcancel : 1 / lam * lam = 1 := one_div_mul_cancel hlam.ne'
          rw [hcancel, one_smul]
        rw [hswap_b, hswap_c, hswap_eps]
      -- Combine `hrec` and `hsub`
      have hfinal : e m hm =
          beta_vec alg lam m - C_mat alg lam m *ᵥ w_star +
            (1 / lam) • ∑ j : Fin m,
              K_mat alg lam m j.1 *ᵥ eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) := by
        rw [hsub] at hrec
        have hcancel_eps :
            ∑ j : Fin m, (-alg.A m j.1) *ᵥ eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) -
            ∑ j : Fin m, (-alg.A m j.1 - (1 / lam) • K_mat alg lam m j.1) *ᵥ
              eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) =
            (1 / lam) • ∑ j : Fin m,
              K_mat alg lam m j.1 *ᵥ eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hm⟩) := by
          rw [← Finset.sum_sub_distrib, Finset.smul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Matrix.sub_mulVec, Matrix.smul_mulVec]
          abel
        ext i
        have hri := congrFun hrec i
        have hci := congrFun hcancel_eps i
        simp only [beta_vec, C_mat, Matrix.sub_mulVec, Matrix.one_mulVec,
          Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at hri hci ⊢
        linarith
      exact hfinal

/-- Exact block resolvent identity:
`λ₂ • K_{λ₁}(k, j) - λ₁ • K_{λ₂}(k, j) = (λ₂ - λ₁) • ∑_{m < k} K_{λ₂}(k, m) * K_{λ₁}(m, j)`
for all `λ₁ ≠ 0`, `λ₂ ≠ 0` and all `k, j : ℕ`. -/
theorem K_mat_resolvent {d : ℕ} (alg : NonAdaptiveAlgorithm d) {lam₁ lam₂ : ℝ}
    (h1 : lam₁ ≠ 0) :
    ∀ k j : ℕ,
      lam₂ • K_mat alg lam₁ k j - lam₁ • K_mat alg lam₂ k j =
        (lam₂ - lam₁) • ∑ m ∈ Finset.range k, K_mat alg lam₂ k m * K_mat alg lam₁ m j := by
  let D : ℕ → ℕ → Matrix (Fin d) (Fin d) ℝ := fun k j =>
    lam₂ • K_mat alg lam₁ k j - lam₁ • K_mat alg lam₂ k j -
      (lam₂ - lam₁) • ∑ m ∈ Finset.range k, K_mat alg lam₂ k m * K_mat alg lam₁ m j
  suffices hD : ∀ k j : ℕ, D k j = 0 by
    intro k j
    exact sub_eq_zero.mp (hD k j)
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
      intro j
      -- Show `D k j + ∑ m ∈ Finset.range k, (lam₂ • (-alg.A k m)) * D m j = 0`
      have hrecD : D k j + ∑ m ∈ Finset.range k, (lam₂ • (-alg.A k m)) * D m j = 0 := by
        let M : ℕ → ℕ → Matrix (Fin d) (Fin d) ℝ := fun a b => -alg.A a b
        have hrec1 : K_mat alg lam₁ k j + ∑ m ∈ Finset.range k, (lam₁ • M k m) * K_mat alg lam₁ m j =
            if j < k then lam₁ • M k j else 0 := K_mat_rec alg lam₁ k j
        have hrec2 : ∀ l : ℕ,
            K_mat alg lam₂ k l + ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₂ m l =
            if l < k then lam₂ • M k l else 0 := fun l => K_mat_rec alg lam₂ k l
        -- Multiply `K_mat_rec` for `lam₁` by `lam₂ / lam₁` to get `(I + lam₂ M) K_{lam₁}`
        have hMK1 : ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₁ m j =
            (if j < k then lam₂ • M k j else 0) - (lam₂ / lam₁) • K_mat alg lam₁ k j := by
          have hscale : (lam₂ / lam₁) • (K_mat alg lam₁ k j +
              ∑ m ∈ Finset.range k, (lam₁ • M k m) * K_mat alg lam₁ m j) =
              (lam₂ / lam₁) • (if j < k then lam₁ • M k j else 0) :=
            congrArg ((lam₂ / lam₁) • ·) hrec1
          rw [smul_add, Finset.smul_sum] at hscale
          have hlhs : ∑ m ∈ Finset.range k, (lam₂ / lam₁) • ((lam₁ • M k m) * K_mat alg lam₁ m j) =
              ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₁ m j := by
            refine Finset.sum_congr rfl fun m _ => ?_
            rw [Matrix.smul_mul, Matrix.smul_mul, smul_smul, div_mul_cancel₀ _ h1]
          have hrhs : (lam₂ / lam₁) • (if j < k then lam₁ • M k j else 0) =
              if j < k then lam₂ • M k j else 0 := by
            by_cases hjk : j < k <;> simp [hjk, smul_smul, div_mul_cancel₀ _ h1]
          rw [hlhs, hrhs] at hscale
          exact eq_sub_of_add_eq' hscale
        -- Expand `∑ m < k, (lam₂ • M k m) * (∑ l < m, K_{lam₂} m l * K_{lam₁} l j)`
        have hdouble :
            ∑ m ∈ Finset.range k, (lam₂ • M k m) *
              (∑ l ∈ Finset.range m, K_mat alg lam₂ m l * K_mat alg lam₁ l j) =
            ∑ l ∈ Finset.range k,
              (∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₂ m l) * K_mat alg lam₁ l j := by
          have h1step : ∀ m ∈ Finset.range k,
              (lam₂ • M k m) * (∑ l ∈ Finset.range m, K_mat alg lam₂ m l * K_mat alg lam₁ l j) =
              ∑ l ∈ Finset.range k, ((lam₂ • M k m) * K_mat alg lam₂ m l) * K_mat alg lam₁ l j := by
            intro m hm
            rw [Matrix.mul_sum]
            have hmk : m ≤ k := Nat.le_of_lt (Finset.mem_range.mp hm)
            rw [← Finset.sum_subset (Finset.range_mono hmk)]
            · refine Finset.sum_congr rfl fun l _ => (Matrix.mul_assoc _ _ _).symm
            · intro l _ hlm
              have hml : m ≤ l := not_lt.mp (by simpa [Finset.mem_range] using hlm)
              rw [K_mat_eq_zero_of_le alg lam₂ hml, Matrix.mul_zero, Matrix.zero_mul]
          rw [Finset.sum_congr rfl h1step, Finset.sum_comm]
          refine Finset.sum_congr rfl fun l _ => (Finset.sum_mul _ _ _).symm
        -- Expand `D k j + ∑ m < k, (lam₂ • M k m) * D m j`
        have hexpand : D k j + ∑ m ∈ Finset.range k, (lam₂ • M k m) * D m j =
            lam₂ • (K_mat alg lam₁ k j + ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₁ m j) -
            lam₁ • (K_mat alg lam₂ k j + ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₂ m j) -
            (lam₂ - lam₁) • ∑ l ∈ Finset.range k,
              (K_mat alg lam₂ k l + ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₂ m l) *
                K_mat alg lam₁ l j := by
          dsimp only [D]
          simp only [Matrix.mul_sub, Matrix.mul_smul, Finset.sum_sub_distrib, ← Finset.smul_sum,
            hdouble]
          simp only [smul_add, add_mul, Finset.sum_add_distrib]
          abel
        rw [hexpand, hMK1, hrec2 j]
        have hterm3 : ∑ l ∈ Finset.range k,
            (K_mat alg lam₂ k l + ∑ m ∈ Finset.range k, (lam₂ • M k m) * K_mat alg lam₂ m l) *
              K_mat alg lam₁ l j =
            ∑ l ∈ Finset.range k, (lam₂ • M k l) * K_mat alg lam₁ l j := by
          refine Finset.sum_congr rfl fun l hl => ?_
          rw [hrec2 l, if_pos (Finset.mem_range.mp hl)]
        rw [hterm3, hMK1]
        ext a b
        by_cases hjk : j < k <;>
          simp only [hjk, ↓reduceIte, Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply,
            Matrix.zero_apply, smul_eq_mul] <;>
          field_simp [h1] <;> ring
      have hzero : ∑ m ∈ Finset.range k, (lam₂ • (-alg.A k m)) * D m j = 0 :=
        Finset.sum_eq_zero fun m hm => by rw [ih m (Finset.mem_range.mp hm) j, Matrix.mul_zero]
      rw [hzero, add_zero] at hrecD
      exact hrecD

/-- Commutative resolvent identity (in terms of `κ = L / μ`):
`κ • K_μ - K_L = (κ - 1) • K_L * K_μ = (κ - 1) • K_μ * K_L`. -/
lemma K_mat_resolvent_kappa {d : ℕ} (alg : NonAdaptiveAlgorithm d) {μ L : ℝ}
    (hμ : 0 < μ) (hL : 0 < L) (k j : ℕ) :
    (L / μ) • K_mat alg μ k j - K_mat alg L k j =
      (L / μ - 1) • ∑ m ∈ Finset.range k, K_mat alg L k m * K_mat alg μ m j ∧
    (L / μ) • K_mat alg μ k j - K_mat alg L k j =
      (L / μ - 1) • ∑ m ∈ Finset.range k, K_mat alg μ k m * K_mat alg L m j := by
  have h1 := K_mat_resolvent alg (lam₂ := L) hμ.ne' k j
  have h2 := K_mat_resolvent alg (lam₂ := μ) hL.ne' k j
  constructor
  · ext a b
    have hpt := congrFun (congrFun h1 a) b
    simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] at hpt ⊢
    field_simp [hμ.ne']
    linarith
  · ext a b
    have hpt := congrFun (congrFun h2 a) b
    simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] at hpt ⊢
    field_simp [hμ.ne']
    linarith

/-- Exact expected excess risk of a non-adaptive algorithm at step `k + 1` on `rademacherLSInstance`. -/
theorem nonAdaptiveQueryRisk_rademacher {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {lam : ℝ} (hlam : 0 < lam) (w_star : Fin d → ℝ) (σ : ℝ) (k : ℕ) :
    nonAdaptiveQueryRisk alg (rademacherLSInstance d hlam w_star σ) (k + 1) =
      (lam / 2) * normSq (beta_vec alg lam k - C_mat alg lam k *ᵥ w_star) +
        (σ ^ 2 / 2) * ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) := by
  let P := rademacherLSInstance d hlam w_star σ
  change ∑ ξs : Fin k → P.Xi, trajProb P k ξs * P.excess (nonAdaptiveQueryFin alg P ξs k le_rfl) = _
  simp only [P, rademacherLSInstance_excess]
  let b0 : Fin d → ℝ := beta_vec alg lam k - C_mat alg lam k *ᵥ w_star
  let eps : (Fin d → Bool) → Fin d → ℝ := fun ξ r => σ * Real.sqrt lam * radSign (ξ r)
  have herr : ∀ ξs : Fin k → P.Xi,
      normSq (nonAdaptiveQueryFin alg (rademacherLSInstance d hlam w_star σ) ξs k le_rfl - w_star) =
        ∑ i : Fin d, (b0 i + ∑ j : Fin k,
          (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps (ξs j))) ^ 2 := by
    intro ξs
    rw [nonAdaptiveQueryFin_rademacher_error alg hlam w_star σ ξs k le_rfl]
    unfold normSq
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [b0, eps, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply,
      Matrix.mulVec, dotProduct, Finset.mul_sum]
  simp_rw [herr]
  have hswap : ∑ ξs : Fin k → P.Xi, trajProb P k ξs * ((lam / 2) * ∑ i : Fin d,
        (b0 i + ∑ j : Fin k,
          (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps (ξs j))) ^ 2) =
      (lam / 2) * ∑ i : Fin d, ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (b0 i + ∑ j : Fin k,
          (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps (ξs j))) ^ 2 := by
    have hstep : ∀ ξs : Fin k → P.Xi,
        trajProb P k ξs * ((lam / 2) * ∑ i : Fin d,
          (b0 i + ∑ j : Fin k,
            (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps (ξs j))) ^ 2) =
        (lam / 2) * ∑ i : Fin d, trajProb P k ξs *
          (b0 i + ∑ j : Fin k,
            (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps (ξs j))) ^ 2 := by
      intro ξs
      rw [← mul_assoc, mul_comm (trajProb P k ξs) (lam / 2), mul_assoc, Finset.mul_sum]
    simp_rw [hstep]
    rw [← Finset.mul_sum, Finset.sum_comm]
  rw [hswap]
  -- Evaluate each coordinate via `sum_trajProb_affine_sq`
  have hcoord : ∀ i : Fin d,
      ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (b0 i + ∑ j : Fin k,
          (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps (ξs j))) ^ 2 =
      (b0 i) ^ 2 + ∑ j : Fin k, (σ ^ 2 / lam) * ∑ r : Fin d, (K_mat alg lam k j.1 i r) ^ 2 := by
    intro i
    have hmean : ∀ j : Fin k,
        ∑ ξ : P.Xi, P.prob ξ * ((1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps ξ)) = 0 := by
      intro j
      dsimp only [P, rademacherLSInstance, dotProduct, eps]
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun r _ => ?_
      have hpull : ∑ ξ : Fin d → Bool,
          (1 / (2 : ℝ) ^ d) * (1 / lam * (K_mat alg lam k j.1 i r * (σ * Real.sqrt lam * radSign (ξ r)))) =
          (1 / lam * K_mat alg lam k j.1 i r * (σ * Real.sqrt lam)) *
            ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ r) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ξ _ => by ring
      rw [hpull, sum_uniform_radSign, mul_zero]
    rw [sum_trajProb_affine_sq P k (b0 i)
      (fun j ξ => (1 / lam) * dotProduct (fun r => K_mat alg lam k j.1 i r) (eps ξ)) hmean]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [P, rademacherLSInstance, dotProduct, eps]
    have hsq : ∀ ξ : Fin d → Bool,
        (1 / lam * ∑ r : Fin d, K_mat alg lam k j.1 i r * (σ * Real.sqrt lam * radSign (ξ r))) ^ 2 =
        (σ ^ 2 / lam) * ∑ r₁ : Fin d, ∑ r₂ : Fin d,
          (K_mat alg lam k j.1 i r₁ * K_mat alg lam k j.1 i r₂) *
            (radSign (ξ r₁) * radSign (ξ r₂)) := by
      intro ξ
      rw [mul_pow, sq (∑ r : Fin d, _), Finset.sum_mul]
      simp_rw [Finset.mul_sum]
      have hsqrt : Real.sqrt lam ^ 2 = lam := Real.sq_sqrt hlam.le
      refine Finset.sum_congr rfl fun r₁ _ => Finset.sum_congr rfl fun r₂ _ => ?_
      field_simp [hlam.ne']
      ring_nf
      rw [hsqrt]
      ring
    simp_rw [hsq]
    calc
      ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * ((σ ^ 2 / lam) *
          ∑ r₁ : Fin d, ∑ r₂ : Fin d,
            (K_mat alg lam k j.1 i r₁ * K_mat alg lam k j.1 i r₂) *
              (radSign (ξ r₁) * radSign (ξ r₂)))
        = (σ ^ 2 / lam) * ∑ r₁ : Fin d, ∑ r₂ : Fin d,
            (K_mat alg lam k j.1 i r₁ * K_mat alg lam k j.1 i r₂) *
            ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * (radSign (ξ r₁) * radSign (ξ r₂)) := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun r₁ _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun r₂ _ => ?_
          refine Finset.sum_congr rfl fun ξ _ => by ring
      _ = (σ ^ 2 / lam) * ∑ r₁ : Fin d, ∑ r₂ : Fin d,
            (K_mat alg lam k j.1 i r₁ * K_mat alg lam k j.1 i r₂) * (if r₁ = r₂ then 1 else 0) := by
          congr 1; refine Finset.sum_congr rfl fun r₁ _ => Finset.sum_congr rfl fun r₂ _ => ?_
          rw [sum_uniform_radSign_mul]
      _ = (σ ^ 2 / lam) * ∑ r : Fin d, (K_mat alg lam k j.1 i r) ^ 2 := by
          simp [sq]
  simp_rw [hcoord, Finset.sum_add_distrib]
  rw [mul_add]
  congr 1
  rw [Finset.sum_comm, Fin.sum_univ_eq_sum_range (fun j =>
    ∑ x : Fin d, σ ^ 2 / lam * ∑ r : Fin d, (K_mat alg lam k j x r) ^ 2),
    Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold frobSq
  rw [← Finset.mul_sum, ← mul_assoc]
  have hcoeff : lam / 2 * (σ ^ 2 / lam) = σ ^ 2 / 2 := by field_simp [hlam.ne']
  rw [hcoeff]

/-- Shift elimination via `w* = ± D e_r`: from a worst-case risk bound `≤ V σ² d / (2 (k + 1))`
at step `k + 1`, extract simultaneously the row Frobenius variance bound and the column/Frobenius
bias bounds for `K_λ` and `C_λ`. -/
lemma extract_row_and_bias_bounds {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L D σ lam V : ℝ} (hd : 0 < d) (hlam : 0 < lam) (hμ : μ ≤ lam) (hL : lam ≤ L)
    (hD : 0 < D) (hσ : 0 < σ) (hV : 0 ≤ V) {k : ℕ}
    (hsup : supNonAdaptiveRisk alg (InLSClass d μ L D σ) (k + 1) ≤
      ENNReal.ofReal (V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)))) :
    (∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1)) ∧
    (∀ r : Fin d, normSq (C_mat alg lam k *ᵥ Pi.single r 1) ≤
      V * σ ^ 2 * (d : ℝ) / (lam * D ^ 2 * ((k : ℝ) + 1))) ∧
    (frobSq (C_mat alg lam k) ≤
      V * σ ^ 2 * (d : ℝ) ^ 2 / (lam * D ^ 2 * ((k : ℝ) + 1))) := by
  have hk1 : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have hbound_w : ∀ w_star : Fin d → ℝ, normSq w_star ≤ D ^ 2 →
      (lam / 2) * normSq (beta_vec alg lam k - C_mat alg lam k *ᵥ w_star) +
        (σ ^ 2 / 2) * ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤
      V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by
    intro w_star hw
    have hin := rademacherLSInstance_inLSClass hlam hμ hL hw (σ := σ)
    have hle : ENNReal.ofReal (nonAdaptiveQueryRisk alg
        (rademacherLSInstance d hlam w_star σ) (k + 1)) ≤
        ENNReal.ofReal (V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1))) :=
      le_trans (le_iSup₂_of_le (rademacherLSInstance d hlam w_star σ) hin le_rfl) hsup
    have hreal := (ENNReal.ofReal_le_ofReal_iff (by positivity)).mp hle
    rwa [nonAdaptiveQueryRisk_rademacher] at hreal
  -- Eliminate `beta_vec` for every `r : Fin d` by averaging `+D e_r` and `-D e_r`
  have hpair : ∀ r : Fin d,
      (lam * D ^ 2 / 2) * normSq (C_mat alg lam k *ᵥ Pi.single r 1) +
        (σ ^ 2 / 2) * ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤
      V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by
    intro r
    let e_r : Fin d → ℝ := Pi.single r D
    have hw_pos : normSq e_r ≤ D ^ 2 := by rw [normSq_single]
    have hw_neg : normSq (-e_r) ≤ D ^ 2 := by rw [normSq_neg, normSq_single]
    have hpos := hbound_w e_r hw_pos
    have hneg := hbound_w (-e_r) hw_neg
    have hneg_rw : beta_vec alg lam k - C_mat alg lam k *ᵥ (-e_r) =
        beta_vec alg lam k + C_mat alg lam k *ᵥ e_r := by
      rw [Matrix.mulVec_neg, sub_neg_eq_add]
    rw [hneg_rw] at hneg
    have hpara := normSq_add_normSq_sub (beta_vec alg lam k) (C_mat alg lam k *ᵥ e_r)
    have hscale : C_mat alg lam k *ᵥ e_r = D • (C_mat alg lam k *ᵥ Pi.single r 1) := by
      have he : e_r = D • (Pi.single r 1 : Fin d → ℝ) := by
        ext i; simp [e_r, Pi.single_apply]
      rw [he, Matrix.mulVec_smul]
    rw [hscale, normSq_smul] at hpara
    rw [hscale] at hpos hneg
    have hbeta_nn : 0 ≤ normSq (beta_vec alg lam k) := normSq_nonneg _
    nlinarith
  have hvar : ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1) := by
    have hr0 := hpair ⟨0, hd⟩
    have hbn : 0 ≤ (lam * D ^ 2 / 2) * normSq (C_mat alg lam k *ᵥ Pi.single ⟨0, hd⟩ 1) :=
      mul_nonneg (by positivity) (normSq_nonneg _)
    have h1 : (σ ^ 2 / 2) * ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤
        V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by linarith
    have h2 : (σ ^ 2 / 2) * ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤
        (σ ^ 2 / 2) * (V * (d : ℝ) / ((k : ℝ) + 1)) := by
      convert h1 using 1; field_simp [hk1.ne']
    exact le_of_mul_le_mul_left h2 (by positivity)
  have hcol : ∀ r : Fin d, normSq (C_mat alg lam k *ᵥ Pi.single r 1) ≤
      V * σ ^ 2 * (d : ℝ) / (lam * D ^ 2 * ((k : ℝ) + 1)) := by
    intro r
    have hr := hpair r
    have hvn : 0 ≤ (σ ^ 2 / 2) * ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) :=
      mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => frobSq_nonneg _)
    have h1 : (lam * D ^ 2 / 2) * normSq (C_mat alg lam k *ᵥ Pi.single r 1) ≤
        V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by linarith
    have h2 : (lam * D ^ 2 / 2) * normSq (C_mat alg lam k *ᵥ Pi.single r 1) ≤
        (lam * D ^ 2 / 2) * (V * σ ^ 2 * (d : ℝ) / (lam * D ^ 2 * ((k : ℝ) + 1))) := by
      convert h1 using 1; field_simp [hlam.ne', hD.ne', hk1.ne']
    exact le_of_mul_le_mul_left h2 (by positivity)
  refine ⟨hvar, hcol, ?_⟩
  rw [frobSq_eq_sum_col_normSq]
  calc
    ∑ r : Fin d, normSq (C_mat alg lam k *ᵥ Pi.single r 1)
      ≤ ∑ _r : Fin d, (V * σ ^ 2 * (d : ℝ) / (lam * D ^ 2 * ((k : ℝ) + 1))) :=
        Finset.sum_le_sum fun r _ => hcol r
    _ = V * σ ^ 2 * (d : ℝ) ^ 2 / (lam * D ^ 2 * ((k : ℝ) + 1)) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

/-! ## Section 5: Tier 1 — Elementary Trace Obstruction (Claim (II) `> 1` for All `κ > 1`, `d ≥ 1`) -/

/-- Frobenius Cauchy-Schwarz for trace: `|tr(A)| ≤ √d * √(frobSq A)`. -/
lemma abs_trace_le_sqrt_mul_frob {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    |Matrix.trace A| ≤ Real.sqrt (d : ℝ) * Real.sqrt (frobSq A) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin d => (1 : ℝ)) (fun i : Fin d => A i i)
  have hdiag : ∑ i : Fin d, (A i i) ^ 2 ≤ frobSq A := by
    unfold frobSq
    refine Finset.sum_le_sum fun i _ => ?_
    exact Finset.single_le_sum (fun j _ => sq_nonneg (A i j)) (Finset.mem_univ i)
  have htr : Matrix.trace A = ∑ i : Fin d, 1 * A i i := by
    simp [Matrix.trace, Matrix.diag]
  have hsq : (Matrix.trace A) ^ 2 ≤ (d : ℝ) * frobSq A := by
    rw [htr]
    calc
      (∑ i : Fin d, 1 * A i i) ^ 2
        ≤ (∑ _i : Fin d, (1 : ℝ) ^ 2) * ∑ i : Fin d, (A i i) ^ 2 := hcs
      _ = (d : ℝ) * ∑ i : Fin d, (A i i) ^ 2 := by simp
      _ ≤ (d : ℝ) * frobSq A := mul_le_mul_of_nonneg_left hdiag (Nat.cast_nonneg d)
  have hsqrt := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (Nat.cast_nonneg d)] at hsqrt
  exact hsqrt

/-- Frobenius Cauchy-Schwarz for product trace (NO extra `√d` factor!):
`|tr(A * B)| ≤ √(frobSq A) * √(frobSq B)`. -/
lemma abs_trace_mul_le_frob_mul_frob {d : ℕ} (A B : Matrix (Fin d) (Fin d) ℝ) :
    |Matrix.trace (A * B)| ≤ Real.sqrt (frobSq A) * Real.sqrt (frobSq B) := by
  have htr : Matrix.trace (A * B) = ∑ p : Fin d × Fin d, A p.1 p.2 * B p.2 p.1 := by
    rw [Fintype.sum_prod_type]
    simp [Matrix.trace, Matrix.diag, Matrix.mul_apply]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun p : Fin d × Fin d => A p.1 p.2) (fun p : Fin d × Fin d => B p.2 p.1)
  have hA : ∑ p : Fin d × Fin d, (A p.1 p.2) ^ 2 = frobSq A := by
    rw [Fintype.sum_prod_type]; rfl
  have hB : ∑ p : Fin d × Fin d, (B p.2 p.1) ^ 2 = frobSq B := by
    rw [Fintype.sum_prod_type, Finset.sum_comm]; rfl
  rw [← htr, hA, hB] at hcs
  have hsqrt := Real.sqrt_le_sqrt hcs
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (frobSq_nonneg A)] at hsqrt
  exact hsqrt

/-- Triangle inequality for Frobenius norm `√(frobSq (∑ j ∈ s, M j)) ≤ ∑ j ∈ s, √(frobSq (M j))`. -/
lemma sqrt_frobSq_add_le {d : ℕ} (A B : Matrix (Fin d) (Fin d) ℝ) :
    Real.sqrt (frobSq (A + B)) ≤ Real.sqrt (frobSq A) + Real.sqrt (frobSq B) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun p : Fin d × Fin d => A p.1 p.2) (fun p : Fin d × Fin d => B p.1 p.2)
  have hA : ∑ p : Fin d × Fin d, (A p.1 p.2) ^ 2 = frobSq A := by rw [Fintype.sum_prod_type]; rfl
  have hB : ∑ p : Fin d × Fin d, (B p.1 p.2) ^ 2 = frobSq B := by rw [Fintype.sum_prod_type]; rfl
  rw [hA, hB] at hcs
  have hinner : ∑ p : Fin d × Fin d, A p.1 p.2 * B p.1 p.2 ≤
      Real.sqrt (frobSq A) * Real.sqrt (frobSq B) := by
    have h1 := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (frobSq_nonneg A)] at h1
    exact le_trans (le_abs_self _) h1
  have hexp : frobSq (A + B) =
      frobSq A + frobSq B + 2 * ∑ p : Fin d × Fin d, A p.1 p.2 * B p.1 p.2 := by
    rw [Fintype.sum_prod_type]
    unfold frobSq
    simp only [Matrix.add_apply, add_sq, Finset.sum_add_distrib, Finset.mul_sum]
    ring_nf
  have hsq : frobSq (A + B) ≤ (Real.sqrt (frobSq A) + Real.sqrt (frobSq B)) ^ 2 := by
    rw [hexp, add_sq, Real.sq_sqrt (frobSq_nonneg A), Real.sq_sqrt (frobSq_nonneg B)]
    linarith
  calc
    Real.sqrt (frobSq (A + B))
      ≤ Real.sqrt ((Real.sqrt (frobSq A) + Real.sqrt (frobSq B)) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = Real.sqrt (frobSq A) + Real.sqrt (frobSq B) :=
        Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))

lemma sqrt_frobSq_sum_le {d : ℕ} {ι : Type*} (s : Finset ι)
    (M : ι → Matrix (Fin d) (Fin d) ℝ) :
    Real.sqrt (frobSq (∑ j ∈ s, M j)) ≤ ∑ j ∈ s, Real.sqrt (frobSq (M j)) := by
  induction s using Finset.cons_induction with
  | empty =>
      simp [frobSq]
  | cons a s ha ih =>
      rw [Finset.sum_cons, Finset.sum_cons]
      exact le_trans (sqrt_frobSq_add_le (M a) (∑ j ∈ s, M j)) (add_le_add le_rfl ih)

lemma sqrt_frobSq_smul {d : ℕ} (c : ℝ) (A : Matrix (Fin d) (Fin d) ℝ) :
    Real.sqrt (frobSq (c • A)) = |c| * Real.sqrt (frobSq A) := by
  have h : frobSq (c • A) = c ^ 2 * frobSq A := by
    unfold frobSq
    simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]
  rw [h, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

/-- Elementary sum-of-squares upper bound: `∑ j ∈ Finset.range m, (j : ℝ)^2 ≤ m^3 / 3`. -/
lemma sum_range_sq_le_cube_div_three :
    ∀ m : ℕ, ∑ j ∈ Finset.range m, ((j : ℝ) ^ 2) ≤ (m : ℝ) ^ 3 / 3
  | 0 => by simp
  | m + 1 => by
      rw [Finset.sum_range_succ]
      have ih := sum_range_sq_le_cube_div_three m
      have hm : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
      push_cast
      nlinarith

/-- Elementary sum of integers: `∑ j ∈ Finset.range m, (j : ℝ) = (m : ℝ) * (m - 1) / 2`. -/
lemma sum_range_nat_real :
    ∀ m : ℕ, ∑ j ∈ Finset.range m, (j : ℝ) = (m : ℝ) * ((m : ℝ) - 1) / 2
  | 0 => by simp
  | m + 1 => by
      rw [Finset.sum_range_succ, sum_range_nat_real m]
      push_cast
      ring

/-- Uniform averaging block matrix `U(k, j) = (1/k) I_d` for `j < k`. -/
noncomputable def U_mat (d : ℕ) (k j : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  if j < k then ((1 / (k : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ)) else 0

/-- Deviation block matrix `Δ_λ(k, j) = K_λ(k, j) - U(k, j)` for `j < k`. -/
noncomputable def Delta_mat {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ)
    (k j : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  if j < k then K_mat alg lam k j - U_mat d k j else 0

/-- Frobenius Pythagorean bound for `Delta_mat`. -/
lemma delta_mat_pythagorean {d : ℕ} (alg : NonAdaptiveAlgorithm d) {lam ε B : ℝ}
    (hε0 : 0 ≤ ε) (hB0 : 0 ≤ B) {k : ℕ} (hk : 1 ≤ k)
    (hv : ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤ (1 + ε) * (d : ℝ) / ((k : ℝ) + 1))
    (hb : frobSq (C_mat alg lam k) ≤ B ^ 2 / ((k : ℝ) + 1)) :
    ∑ j ∈ Finset.range k, frobSq (Delta_mat alg lam k j) ≤
      ε * (d : ℝ) / (k : ℝ) + 2 * B * Real.sqrt (d : ℝ) / ((k : ℝ) * Real.sqrt ((k : ℝ) + 1)) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hk1_pos : (0 : ℝ) < (k : ℝ) + 1 := by linarith
  have hexpand : ∑ j ∈ Finset.range k, frobSq (Delta_mat alg lam k j) =
      ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) -
      (d : ℝ) / (k : ℝ) + 2 * Matrix.trace (C_mat alg lam k) / (k : ℝ) := by
    have hterm : ∀ j ∈ Finset.range k,
        frobSq (Delta_mat alg lam k j) =
          frobSq (K_mat alg lam k j) - (2 / (k : ℝ)) * Matrix.trace (K_mat alg lam k j) +
            (d : ℝ) / (k : ℝ) ^ 2 := by
      intro j hj
      have hjk : j < k := Finset.mem_range.mp hj
      simp only [Delta_mat, U_mat, hjk, ↓reduceIte]
      unfold frobSq
      have h1 : ∀ a b : Fin d,
          (K_mat alg lam k j a b - (1 / (k : ℝ)) * (if a = b then (1 : ℝ) else 0)) ^ 2 =
          (K_mat alg lam k j a b) ^ 2 -
            (2 / (k : ℝ)) * (if a = b then K_mat alg lam k j a b else 0) +
            (1 / (k : ℝ) ^ 2) * (if a = b then (1 : ℝ) else 0) := by
        intro a b
        by_cases hab : a = b
        · simp [hab]; ring
        · simp [hab]
      have hmat : ∀ a b : Fin d,
          (K_mat alg lam k j - (1 / (k : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ)) a b =
          K_mat alg lam k j a b - (1 / (k : ℝ)) * (if a = b then (1 : ℝ) else 0) := by
        intro a b; simp [Matrix.one_apply]
      simp_rw [hmat, h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, Matrix.trace, Matrix.diag,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have htr_sum : ∑ j ∈ Finset.range k, Matrix.trace (K_mat alg lam k j) =
        (d : ℝ) - Matrix.trace (C_mat alg lam k) := by
      have hC : Matrix.trace (C_mat alg lam k) =
          (d : ℝ) - ∑ j ∈ Finset.range k, Matrix.trace (K_mat alg lam k j) := by
        unfold C_mat
        rw [Matrix.trace_sub, Matrix.trace_sum, Matrix.trace_one, Fintype.card_fin]
      linarith
    rw [htr_sum]
    field_simp [hk_pos.ne']
    ring
  rw [hexpand]
  have htr_le : Matrix.trace (C_mat alg lam k) ≤ B * Real.sqrt (d : ℝ) / Real.sqrt ((k : ℝ) + 1) := by
    have h1 := le_trans (le_abs_self _) (abs_trace_le_sqrt_mul_frob (C_mat alg lam k))
    have h2 : Real.sqrt (frobSq (C_mat alg lam k)) ≤ B / Real.sqrt ((k : ℝ) + 1) := by
      calc
        Real.sqrt (frobSq (C_mat alg lam k))
          ≤ Real.sqrt (B ^ 2 / ((k : ℝ) + 1)) := Real.sqrt_le_sqrt hb
        _ = Real.sqrt (B ^ 2) / Real.sqrt ((k : ℝ) + 1) := Real.sqrt_div (sq_nonneg B) _
        _ = B / Real.sqrt ((k : ℝ) + 1) := by rw [Real.sqrt_sq hB0]
    calc
      Matrix.trace (C_mat alg lam k) ≤ Real.sqrt (d : ℝ) * Real.sqrt (frobSq (C_mat alg lam k)) := h1
      _ ≤ Real.sqrt (d : ℝ) * (B / Real.sqrt ((k : ℝ) + 1)) :=
          mul_le_mul_of_nonneg_left h2 (Real.sqrt_nonneg _)
      _ = B * Real.sqrt (d : ℝ) / Real.sqrt ((k : ℝ) + 1) := by ring
  have hdiff : (1 + ε) * (d : ℝ) / ((k : ℝ) + 1) - (d : ℝ) / (k : ℝ) ≤ ε * (d : ℝ) / (k : ℝ) := by
    have hle1 : (1 + ε) * (d : ℝ) / ((k : ℝ) + 1) ≤ (1 + ε) * (d : ℝ) / (k : ℝ) := by
      gcongr
      linarith
    linarith [show (1 + ε) * (d : ℝ) / (k : ℝ) - (d : ℝ) / (k : ℝ) = ε * (d : ℝ) / (k : ℝ) by ring]
  have htr_div : 2 * Matrix.trace (C_mat alg lam k) / (k : ℝ) ≤
      2 * B * Real.sqrt (d : ℝ) / ((k : ℝ) * Real.sqrt ((k : ℝ) + 1)) := by
    calc
      2 * Matrix.trace (C_mat alg lam k) / (k : ℝ)
        ≤ 2 * (B * Real.sqrt (d : ℝ) / Real.sqrt ((k : ℝ) + 1)) / (k : ℝ) := by gcongr
      _ = 2 * B * Real.sqrt (d : ℝ) / ((k : ℝ) * Real.sqrt ((k : ℝ) + 1)) := by ring
  linarith

/-- Test vector action `R_lam(m) = ∑_{j < m} j • Δ_λ(m, j)`. -/
noncomputable def R_mat {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ) (m : ℕ) :
    Matrix (Fin d) (Fin d) ℝ :=
  ∑ j ∈ Finset.range m, ((j : ℝ) • Delta_mat alg lam m j)

/-- Action of `U` on `V_j = j • I_d`: `UV(m) = ∑_{j < m} j • U(m, j)`. -/
noncomputable def UV_mat (d : ℕ) (m : ℕ) : Matrix (Fin d) (Fin d) ℝ :=
  ∑ j ∈ Finset.range m, ((j : ℝ) • U_mat d m j)

lemma UV_mat_eq (d : ℕ) {m : ℕ} (hm : 1 ≤ m) :
    UV_mat d m = (((m : ℝ) - 1) / 2) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  unfold UV_mat
  have hterm : ∀ j ∈ Finset.range m, (j : ℝ) • U_mat d m j =
      ((j : ℝ) * (m : ℝ)⁻¹) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
    intro j hj
    simp only [U_mat, Finset.mem_range.mp hj, ↓reduceIte, smul_smul]
    congr 1; ring
  rw [Finset.sum_congr rfl hterm, ← Finset.sum_smul, ← Finset.sum_mul, sum_range_nat_real]
  congr 1
  field_simp [hm_pos.ne']

lemma UUV_mat_eq (d : ℕ) {k : ℕ} (hk : 1 ≤ k) :
    ∑ m ∈ Finset.range k, U_mat d k m * UV_mat d m =
      (((k : ℝ) - 1) * ((k : ℝ) - 2) / (4 * (k : ℝ))) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hUV0 : UV_mat d 0 = 0 := by simp [UV_mat]
  have hterm : ∀ m ∈ Finset.range k,
      U_mat d k m * UV_mat d m =
        (if m = 0 then (0 : ℝ) else ((m : ℝ) - 1) * (2 * (k : ℝ))⁻¹) •
          (1 : Matrix (Fin d) (Fin d) ℝ) := by
    intro m hm
    have hmk : m < k := Finset.mem_range.mp hm
    by_cases hm0 : m = 0
    · subst hm0; simp [hUV0]
    · simp only [hm0, ↓reduceIte, U_mat, hmk, UV_mat_eq d (Nat.pos_of_ne_zero hm0),
        Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
      congr 1; ring
  rw [Finset.sum_congr rfl hterm, ← Finset.sum_smul]
  congr 1
  have hcast : ((k - 1 : ℕ) : ℝ) = (k : ℝ) - 1 := by rw [Nat.cast_sub hk]; simp
  have hsplit : ∑ m ∈ Finset.range k, (if m = 0 then (0 : ℝ) else ((m : ℝ) - 1) * (2 * (k : ℝ))⁻¹) =
      ∑ m ∈ Finset.range (k - 1), (m : ℝ) * (2 * (k : ℝ))⁻¹ := by
    have hk_eq : k = (k - 1) + 1 := (Nat.sub_add_cancel hk).symm
    conv_lhs => rw [hk_eq, Finset.sum_range_succ']
    simp only [↓reduceIte, Nat.add_eq_zero_iff, one_ne_zero, and_false, add_zero, Nat.cast_add,
      Nat.cast_one, add_sub_cancel_right]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [hcast]
    ring
  rw [hsplit, ← Finset.sum_mul, sum_range_nat_real, hcast]
  field_simp [hk_pos.ne']
  ring

/-- Exact resolvent identity applied to `V_j = j • I_d`. -/
lemma trace_resolvent_V_identity {d : ℕ} (alg : NonAdaptiveAlgorithm d) {μ L : ℝ}
    (hμ : 0 < μ) (hL : 0 < L) (k : ℕ) :
    (L / μ - 1) • (UV_mat d k - ∑ m ∈ Finset.range k, U_mat d k m * UV_mat d m) =
      R_mat alg L k - (L / μ) • R_mat alg μ k +
      (L / μ - 1) • (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m) +
      (L / μ - 1) • (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m) +
      (L / μ - 1) • (∑ m ∈ Finset.range k, Delta_mat alg μ k m * R_mat alg L m) := by
  let κ : ℝ := L / μ
  have hK_split : ∀ (lam : ℝ) (a b : ℕ), b < a →
      K_mat alg lam a b = U_mat d a b + Delta_mat alg lam a b := by
    intro lam a b hab; simp [Delta_mat, hab]
  have hsum_res :
      ∑ j ∈ Finset.range k, (j : ℝ) • (κ • K_mat alg μ k j - K_mat alg L k j) =
      (κ - 1) • ∑ m ∈ Finset.range k, K_mat alg μ k m *
        (∑ j ∈ Finset.range m, (j : ℝ) • K_mat alg L m j) := by
    have hstep1 : ∀ j ∈ Finset.range k,
        (j : ℝ) • (κ • K_mat alg μ k j - K_mat alg L k j) =
        (κ - 1) • ∑ m ∈ Finset.range k, K_mat alg μ k m * ((j : ℝ) • K_mat alg L m j) := by
      intro j _
      have hkr := (K_mat_resolvent_kappa alg hμ hL k j).2
      rw [hkr, smul_comm, Finset.smul_sum]
      congr 1
      refine Finset.sum_congr rfl fun m _ => (Matrix.mul_smul _ _ _).symm
    rw [Finset.sum_congr rfl hstep1, ← Finset.smul_sum, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun m hm => ?_
    rw [← Matrix.mul_sum]
    congr 1
    have hmk : m ≤ k := Nat.le_of_lt (Finset.mem_range.mp hm)
    symm
    refine Finset.sum_subset (Finset.range_mono hmk) fun j _ hjm => ?_
    have hmj : m ≤ j := not_lt.mp (by simpa [Finset.mem_range] using hjm)
    rw [K_mat_eq_zero_of_le alg L hmj, smul_zero]
  have hKV : ∀ (lam : ℝ) (a : ℕ),
      ∑ j ∈ Finset.range a, (j : ℝ) • K_mat alg lam a j = UV_mat d a + R_mat alg lam a := by
    intro lam a
    unfold UV_mat R_mat
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [hK_split lam a j (Finset.mem_range.mp hj), smul_add]
  have hlhs_rw : ∑ j ∈ Finset.range k, (j : ℝ) • (κ • K_mat alg μ k j - K_mat alg L k j) =
      κ • (UV_mat d k + R_mat alg μ k) - (UV_mat d k + R_mat alg L k) := by
    rw [← hKV μ k, ← hKV L k, Finset.smul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [smul_sub, smul_comm]
  have hrhs_rw : ∑ m ∈ Finset.range k, K_mat alg μ k m * (UV_mat d m + R_mat alg L m) =
      (∑ m ∈ Finset.range k, U_mat d k m * UV_mat d m) +
      (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m) +
      (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m) +
      (∑ m ∈ Finset.range k, Delta_mat alg μ k m * R_mat alg L m) := by
    have h1 : ∀ m ∈ Finset.range k,
        K_mat alg μ k m * (UV_mat d m + R_mat alg L m) =
        U_mat d k m * UV_mat d m + U_mat d k m * R_mat alg L m +
          Delta_mat alg μ k m * UV_mat d m + Delta_mat alg μ k m * R_mat alg L m := by
      intro m hm
      rw [hK_split μ k m (Finset.mem_range.mp hm), add_mul, mul_add, mul_add]
      abel
    rw [Finset.sum_congr rfl h1]
    simp only [Finset.sum_add_distrib]
  rw [hlhs_rw] at hsum_res
  simp_rw [hKV L] at hsum_res
  rw [hrhs_rw] at hsum_res
  ext a b
  have hpt := congrFun (congrFun hsum_res a) b
  simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul] at hpt ⊢
  linarith

/-- Frobenius norm bound on `R_mat alg lam m` from a row-sum bound on `Delta_mat`. -/
lemma R_mat_frob_bound {d : ℕ} (alg : NonAdaptiveAlgorithm d) {lam η : ℝ} (hη : 0 ≤ η)
    {m : ℕ} (hm1 : 1 ≤ m)
    (hrow : ∑ j ∈ Finset.range m, frobSq (Delta_mat alg lam m j) ≤ η * (d : ℝ) / (m : ℝ)) :
    Real.sqrt (frobSq (R_mat alg lam m)) ≤ Real.sqrt (η * (d : ℝ) / 3) * (m : ℝ) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm1
  have htri : Real.sqrt (frobSq (R_mat alg lam m)) ≤
      ∑ j ∈ Finset.range m, (j : ℝ) * Real.sqrt (frobSq (Delta_mat alg lam m j)) := by
    calc
      Real.sqrt (frobSq (R_mat alg lam m))
        ≤ ∑ j ∈ Finset.range m, Real.sqrt (frobSq ((j : ℝ) • Delta_mat alg lam m j)) :=
          sqrt_frobSq_sum_le _ _
      _ = ∑ j ∈ Finset.range m, (j : ℝ) * Real.sqrt (frobSq (Delta_mat alg lam m j)) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [sqrt_frobSq_smul, abs_of_nonneg (Nat.cast_nonneg j)]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range m)
    (fun j : ℕ => (j : ℝ)) (fun j : ℕ => Real.sqrt (frobSq (Delta_mat alg lam m j)))
  have hsq_frob : ∑ j ∈ Finset.range m, Real.sqrt (frobSq (Delta_mat alg lam m j)) ^ 2 =
      ∑ j ∈ Finset.range m, frobSq (Delta_mat alg lam m j) :=
    Finset.sum_congr rfl fun j _ => Real.sq_sqrt (frobSq_nonneg _)
  rw [hsq_frob] at hcs
  have hprod : (∑ j ∈ Finset.range m, (j : ℝ) ^ 2) * ∑ j ∈ Finset.range m, frobSq (Delta_mat alg lam m j) ≤
      (η * (d : ℝ) / 3) * (m : ℝ) ^ 2 := by
    calc
      (∑ j ∈ Finset.range m, (j : ℝ) ^ 2) * ∑ j ∈ Finset.range m, frobSq (Delta_mat alg lam m j)
        ≤ ((m : ℝ) ^ 3 / 3) * (η * (d : ℝ) / (m : ℝ)) :=
          mul_le_mul (sum_range_sq_le_cube_div_three m) hrow
            (Finset.sum_nonneg fun _ _ => frobSq_nonneg _) (by positivity)
      _ = (η * (d : ℝ) / 3) * (m : ℝ) ^ 2 := by field_simp [hm_pos.ne']
  have hsq_le : (∑ j ∈ Finset.range m, (j : ℝ) * Real.sqrt (frobSq (Delta_mat alg lam m j))) ^ 2 ≤
      (Real.sqrt (η * (d : ℝ) / 3) * (m : ℝ)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    exact le_trans hcs hprod
  have hsqrt := Real.sqrt_le_sqrt hsq_le
  rw [Real.sqrt_sq (Finset.sum_nonneg fun j _ => mul_nonneg (Nat.cast_nonneg j) (Real.sqrt_nonneg _)),
    Real.sqrt_sq (by positivity)] at hsqrt
  exact le_trans htri hsqrt

/-- Step-`k` trace inequality for the Tier 1 elementary obstruction. -/
lemma trace_obstruction_step_k {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L η : ℝ} (hd : 0 < d) (hμ : 0 < μ) (hμL : μ < L) (hη : 0 < η)
    {k₁ : ℕ} (hk1_2 : 2 ≤ k₁)
    (hΔ_bound : ∀ m ≥ k₁,
      ∑ j ∈ Finset.range m, frobSq (Delta_mat alg μ m j) ≤ η * (d : ℝ) / (m : ℝ) ∧
      ∑ j ∈ Finset.range m, frobSq (Delta_mat alg L m j) ≤ η * (d : ℝ) / (m : ℝ))
    {k : ℕ} (hk : k₁ ≤ k) :
    let κ := L / μ
    let M₁ := ∑ m ∈ Finset.range k₁, Real.sqrt (frobSq (R_mat alg L m))
    let M₂ := ∑ m ∈ Finset.range k₁, frobSq (R_mat alg L m)
    (κ - 1) / 4 ≤
      (2 * κ / Real.sqrt 3) * Real.sqrt η + ((κ - 1) / 3) * η +
      (κ - 1) * M₁ / (Real.sqrt (d : ℝ) * (k : ℝ) ^ 2) +
      (κ - 1) * Real.sqrt (η * M₂) / (Real.sqrt (d : ℝ) * (k : ℝ) * Real.sqrt (k : ℝ)) := by
  intro κ M₁ M₂
  have hL : 0 < L := lt_trans hμ hμL
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hκ1 : 1 < κ := (one_lt_div hμ).mpr hμL
  have hκm1_pos : 0 < κ - 1 := by linarith
  have hk2 : 2 ≤ k := le_trans hk1_2 hk
  have hk1 : 1 ≤ k := by omega
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk1
  have hM₁_nn : 0 ≤ M₁ := Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _
  have hM₂_nn : 0 ≤ M₂ := Finset.sum_nonneg fun _ _ => frobSq_nonneg _
  have hres_V := trace_resolvent_V_identity alg hμ hL k
  -- LHS trace lower bound
  have htr_lhs : ((κ - 1) / 4) * ((d : ℝ) * (k : ℝ)) ≤
      Matrix.trace ((κ - 1) • (UV_mat d k - ∑ m ∈ Finset.range k, U_mat d k m * UV_mat d m)) := by
    rw [UV_mat_eq d hk1, UUV_mat_eq d hk1, ← sub_smul, smul_smul, Matrix.trace_smul,
      Matrix.trace_one, Fintype.card_fin, smul_eq_mul]
    have hk2_r : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk2
    have hfrac_k : (k : ℝ) / 4 ≤
        ((k : ℝ) - 1) / 2 - ((k : ℝ) - 1) * ((k : ℝ) - 2) / (4 * (k : ℝ)) := by
      have hdiff : ((k : ℝ) - 1) / 2 - ((k : ℝ) - 1) * ((k : ℝ) - 2) / (4 * (k : ℝ)) - (k : ℝ) / 4 =
          ((k : ℝ) - 2) / (4 * (k : ℝ)) := by field_simp [hk_pos.ne']; ring
      have hnn : 0 ≤ ((k : ℝ) - 2) / (4 * (k : ℝ)) := div_nonneg (by linarith) (by positivity)
      linarith
    have hpos : 0 ≤ (κ - 1) * (d : ℝ) := mul_nonneg hκm1_pos.le hd_pos.le
    have hmul := mul_le_mul_of_nonneg_left hfrac_k hpos
    linarith
  -- Term 1
  have htr1 : |Matrix.trace (R_mat alg L k)| ≤ Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
    have h1 := abs_trace_le_sqrt_mul_frob (R_mat alg L k)
    have h2 := R_mat_frob_bound alg hη.le hk1 (hΔ_bound k hk).2
    have h3 : Real.sqrt (d : ℝ) * (Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ)) =
        Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
      rw [show η * (d : ℝ) / 3 = (η / 3) * (d : ℝ) by ring, Real.sqrt_mul (by positivity)]
      have hsqd : Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd_pos.le
      calc
        Real.sqrt (d : ℝ) * (Real.sqrt (η / 3) * Real.sqrt (d : ℝ) * (k : ℝ))
          = Real.sqrt (η / 3) * ((Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * (k : ℝ)) := by ring
        _ = Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by rw [hsqd]
    calc
      |Matrix.trace (R_mat alg L k)| ≤ Real.sqrt (d : ℝ) * Real.sqrt (frobSq (R_mat alg L k)) := h1
      _ ≤ Real.sqrt (d : ℝ) * (Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ)) :=
          mul_le_mul_of_nonneg_left h2 (Real.sqrt_nonneg _)
      _ = Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := h3
  -- Term 2
  have htr2 : |Matrix.trace (κ • R_mat alg μ k)| ≤ κ * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
    rw [Matrix.trace_smul, smul_eq_mul, abs_mul, abs_of_pos (by linarith : 0 < κ)]
    have h1 := abs_trace_le_sqrt_mul_frob (R_mat alg μ k)
    have h2 := R_mat_frob_bound alg hη.le hk1 (hΔ_bound k hk).1
    have h3 : Real.sqrt (d : ℝ) * (Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ)) =
        Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
      rw [show η * (d : ℝ) / 3 = (η / 3) * (d : ℝ) by ring, Real.sqrt_mul (by positivity)]
      have hsqd : Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd_pos.le
      calc
        Real.sqrt (d : ℝ) * (Real.sqrt (η / 3) * Real.sqrt (d : ℝ) * (k : ℝ))
          = Real.sqrt (η / 3) * ((Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * (k : ℝ)) := by ring
        _ = Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by rw [hsqd]
    calc
      κ * |Matrix.trace (R_mat alg μ k)| ≤ κ * (Real.sqrt (d : ℝ) * Real.sqrt (frobSq (R_mat alg μ k))) :=
        mul_le_mul_of_nonneg_left h1 (by linarith)
      _ ≤ κ * (Real.sqrt (d : ℝ) * (Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (Real.sqrt_nonneg _)) (by linarith)
      _ = κ * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by rw [h3]; ring
  -- Term 3
  have htr3 : |Matrix.trace (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m)| ≤
      Real.sqrt (d : ℝ) * M₁ / (k : ℝ) + (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
    have hsum_tr : Matrix.trace (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m) =
        (1 / (k : ℝ)) * ∑ m ∈ Finset.range k, Matrix.trace (R_mat alg L m) := by
      rw [Matrix.trace_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun m hm => ?_
      simp only [U_mat, Finset.mem_range.mp hm, ↓reduceIte, Matrix.smul_mul, Matrix.one_mul,
        Matrix.trace_smul, smul_eq_mul]
    rw [hsum_tr, abs_mul, abs_of_pos (by positivity : 0 < 1 / (k : ℝ))]
    have habs_sum : |∑ m ∈ Finset.range k, Matrix.trace (R_mat alg L m)| ≤
        Real.sqrt (d : ℝ) * ∑ m ∈ Finset.range k, Real.sqrt (frobSq (R_mat alg L m)) := by
      rw [Finset.mul_sum]
      exact le_trans (Finset.abs_sum_le_sum_abs _ _)
        (Finset.sum_le_sum fun m _ => abs_trace_le_sqrt_mul_frob (R_mat alg L m))
    have hsplit_sum : ∑ m ∈ Finset.range k, Real.sqrt (frobSq (R_mat alg L m)) ≤
        M₁ + Real.sqrt (η * (d : ℝ) / 3) * ((k : ℝ) ^ 2 / 2) := by
      have hpt : ∀ m ∈ Finset.range k,
          Real.sqrt (frobSq (R_mat alg L m)) ≤
            (if m < k₁ then Real.sqrt (frobSq (R_mat alg L m)) else 0) +
            Real.sqrt (η * (d : ℝ) / 3) * (m : ℝ) := by
        intro m _
        by_cases hmk1 : m < k₁
        · simp only [hmk1, ↓reduceIte]
          have : 0 ≤ Real.sqrt (η * (d : ℝ) / 3) * (m : ℝ) := by positivity
          linarith
        · simp only [hmk1, ↓reduceIte, zero_add]
          have hm_ge : k₁ ≤ m := not_lt.mp hmk1
          exact R_mat_frob_bound alg hη.le (by omega) (hΔ_bound m hm_ge).2
      have h1 : ∑ m ∈ Finset.range k, Real.sqrt (frobSq (R_mat alg L m)) ≤
          (∑ m ∈ Finset.range k, if m < k₁ then Real.sqrt (frobSq (R_mat alg L m)) else 0) +
          Real.sqrt (η * (d : ℝ) / 3) * ∑ m ∈ Finset.range k, (m : ℝ) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_le_sum hpt
      have hpref : ∑ m ∈ Finset.range k, (if m < k₁ then Real.sqrt (frobSq (R_mat alg L m)) else 0) = M₁ := by
        rw [← Finset.sum_filter]
        have hfilt : (Finset.range k).filter (fun m => m < k₁) = Finset.range k₁ := by
          ext m; simp only [Finset.mem_filter, Finset.mem_range]; omega
        rw [hfilt]
      have hsum_m : ∑ m ∈ Finset.range k, (m : ℝ) ≤ (k : ℝ) ^ 2 / 2 := by
        rw [sum_range_nat_real]; nlinarith
      rw [hpref] at h1
      have h2 := mul_le_mul_of_nonneg_left hsum_m (Real.sqrt_nonneg (η * (d : ℝ) / 3))
      linarith
    have h3 : Real.sqrt (d : ℝ) * (Real.sqrt (η * (d : ℝ) / 3) * ((k : ℝ) ^ 2 / 2)) =
        (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ) ^ 2) := by
      rw [show η * (d : ℝ) / 3 = (η / 3) * (d : ℝ) by ring, Real.sqrt_mul (by positivity)]
      have hsqd : Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd_pos.le
      calc
        Real.sqrt (d : ℝ) * (Real.sqrt (η / 3) * Real.sqrt (d : ℝ) * ((k : ℝ) ^ 2 / 2))
          = (1 / 2) * Real.sqrt (η / 3) * ((Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * (k : ℝ) ^ 2) := by ring
        _ = (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ) ^ 2) := by rw [hsqd]
    calc
      1 / (k : ℝ) * |∑ m ∈ Finset.range k, Matrix.trace (R_mat alg L m)|
        ≤ 1 / (k : ℝ) * (Real.sqrt (d : ℝ) * (M₁ + Real.sqrt (η * (d : ℝ) / 3) * ((k : ℝ) ^ 2 / 2))) :=
          mul_le_mul_of_nonneg_left (le_trans habs_sum
            (mul_le_mul_of_nonneg_left hsplit_sum (Real.sqrt_nonneg _))) (by positivity)
      _ = 1 / (k : ℝ) * (Real.sqrt (d : ℝ) * M₁ + (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ) ^ 2)) := by
          rw [mul_add, h3]
      _ = Real.sqrt (d : ℝ) * M₁ / (k : ℝ) + (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
          field_simp [hk_pos.ne']
  -- Term 4
  have htr4 : |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m)| ≤
      (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
    have hUV0 : UV_mat d 0 = 0 := by simp [UV_mat]
    have hterm : ∀ m ∈ Finset.range k,
        |Matrix.trace (Delta_mat alg μ k m * UV_mat d m)| ≤
          ((m : ℝ) / 2) * Real.sqrt (d : ℝ) * Real.sqrt (frobSq (Delta_mat alg μ k m)) := by
      intro m _
      by_cases hm0 : m = 0
      · subst hm0; simp [hUV0]
      · rw [UV_mat_eq d (Nat.pos_of_ne_zero hm0), Matrix.mul_smul, Matrix.mul_one,
          Matrix.trace_smul, smul_eq_mul, abs_mul]
        have hm1 : (1 : ℝ) ≤ (m : ℝ) := Nat.one_le_cast.mpr (Nat.pos_of_ne_zero hm0)
        have hcoef : |((m : ℝ) - 1) / 2| ≤ (m : ℝ) / 2 := by
          rw [abs_of_nonneg (by linarith)]; linarith
        calc
          |((m : ℝ) - 1) / 2| * |Matrix.trace (Delta_mat alg μ k m)|
            ≤ ((m : ℝ) / 2) * (Real.sqrt (d : ℝ) * Real.sqrt (frobSq (Delta_mat alg μ k m))) :=
              mul_le_mul hcoef (abs_trace_le_sqrt_mul_frob _) (abs_nonneg _) (by positivity)
          _ = (m : ℝ) / 2 * Real.sqrt (d : ℝ) * Real.sqrt (frobSq (Delta_mat alg μ k m)) := by ring
    have hsum_le : |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m)| ≤
        ((1 / 2) * Real.sqrt (d : ℝ)) *
          ∑ m ∈ Finset.range k, (m : ℝ) * Real.sqrt (frobSq (Delta_mat alg μ k m)) := by
      rw [Matrix.trace_sum, Finset.mul_sum]
      refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun m hm => ?_)
      linarith [hterm m hm]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range k)
      (fun m : ℕ => (m : ℝ)) (fun m : ℕ => Real.sqrt (frobSq (Delta_mat alg μ k m)))
    have hsq_f : ∑ m ∈ Finset.range k, Real.sqrt (frobSq (Delta_mat alg μ k m)) ^ 2 =
        ∑ m ∈ Finset.range k, frobSq (Delta_mat alg μ k m) :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (frobSq_nonneg _)
    rw [hsq_f] at hcs
    have hprod : (∑ m ∈ Finset.range k, (m : ℝ) ^ 2) * ∑ m ∈ Finset.range k, frobSq (Delta_mat alg μ k m) ≤
        (η * (d : ℝ) / 3) * (k : ℝ) ^ 2 := by
      calc
        (∑ m ∈ Finset.range k, (m : ℝ) ^ 2) * ∑ m ∈ Finset.range k, frobSq (Delta_mat alg μ k m)
          ≤ ((k : ℝ) ^ 3 / 3) * (η * (d : ℝ) / (k : ℝ)) :=
            mul_le_mul (sum_range_sq_le_cube_div_three k) (hΔ_bound k hk).1
              (Finset.sum_nonneg fun _ _ => frobSq_nonneg _) (by positivity)
        _ = (η * (d : ℝ) / 3) * (k : ℝ) ^ 2 := by field_simp [hk_pos.ne']
    have hcs_sqrt : ∑ m ∈ Finset.range k, (m : ℝ) * Real.sqrt (frobSq (Delta_mat alg μ k m)) ≤
        Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ) := by
      have h1 : (∑ m ∈ Finset.range k, (m : ℝ) * Real.sqrt (frobSq (Delta_mat alg μ k m))) ^ 2 ≤
          (Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt (by positivity)]; exact le_trans hcs hprod
      have h2 := Real.sqrt_le_sqrt h1
      rwa [Real.sqrt_sq (Finset.sum_nonneg fun m _ => mul_nonneg (Nat.cast_nonneg m) (Real.sqrt_nonneg _)),
        Real.sqrt_sq (by positivity)] at h2
    have h3 : ((1 / 2) * Real.sqrt (d : ℝ)) * (Real.sqrt (η * (d : ℝ) / 3) * (k : ℝ)) =
        (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by
      rw [show η * (d : ℝ) / 3 = (η / 3) * (d : ℝ) by ring, Real.sqrt_mul (by positivity)]
      have hsqd : Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd_pos.le
      calc
        1 / 2 * Real.sqrt (d : ℝ) * (Real.sqrt (η / 3) * Real.sqrt (d : ℝ) * (k : ℝ))
          = 1 / 2 * Real.sqrt (η / 3) * ((Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * (k : ℝ)) := by ring
        _ = 1 / 2 * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) := by rw [hsqd]
    exact le_trans hsum_le (by rw [← h3]; exact mul_le_mul_of_nonneg_left hcs_sqrt (by positivity))
  -- Term 5
  have htr5 : |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * R_mat alg L m)| ≤
      Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ) + (η / 3) * ((d : ℝ) * (k : ℝ)) := by
    rw [Matrix.trace_sum]
    have h1 : |∑ m ∈ Finset.range k, Matrix.trace (Delta_mat alg μ k m * R_mat alg L m)| ≤
        ∑ m ∈ Finset.range k, Real.sqrt (frobSq (Delta_mat alg μ k m)) * Real.sqrt (frobSq (R_mat alg L m)) :=
      le_trans (Finset.abs_sum_le_sum_abs _ _)
        (Finset.sum_le_sum fun m _ => abs_trace_mul_le_frob_mul_frob _ _)
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range k)
      (fun m : ℕ => Real.sqrt (frobSq (Delta_mat alg μ k m)))
      (fun m : ℕ => Real.sqrt (frobSq (R_mat alg L m)))
    have hsq1 : ∑ m ∈ Finset.range k, Real.sqrt (frobSq (Delta_mat alg μ k m)) ^ 2 =
        ∑ m ∈ Finset.range k, frobSq (Delta_mat alg μ k m) :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (frobSq_nonneg _)
    have hsq2 : ∑ m ∈ Finset.range k, Real.sqrt (frobSq (R_mat alg L m)) ^ 2 =
        ∑ m ∈ Finset.range k, frobSq (R_mat alg L m) :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (frobSq_nonneg _)
    rw [hsq1, hsq2] at hcs
    have hsumR2 : ∑ m ∈ Finset.range k, frobSq (R_mat alg L m) ≤ M₂ + (η * (d : ℝ) / 9) * (k : ℝ) ^ 3 := by
      have hpt : ∀ m ∈ Finset.range k,
          frobSq (R_mat alg L m) ≤
            (if m < k₁ then frobSq (R_mat alg L m) else 0) + (η * (d : ℝ) / 3) * (m : ℝ) ^ 2 := by
        intro m _
        by_cases hmk1 : m < k₁
        · simp only [hmk1, ↓reduceIte]; linarith [show 0 ≤ (η * (d : ℝ) / 3) * (m : ℝ) ^ 2 by positivity]
        · simp only [hmk1, ↓reduceIte, zero_add]
          have hm_ge : k₁ ≤ m := not_lt.mp hmk1
          have hb := R_mat_frob_bound alg hη.le (by omega) (hΔ_bound m hm_ge).2
          have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hb 2
          rw [Real.sq_sqrt (frobSq_nonneg _), mul_pow, Real.sq_sqrt (by positivity)] at hsq
          exact hsq
      have hle1 : ∑ m ∈ Finset.range k, frobSq (R_mat alg L m) ≤
          (∑ m ∈ Finset.range k, if m < k₁ then frobSq (R_mat alg L m) else 0) +
          (η * (d : ℝ) / 3) * ∑ m ∈ Finset.range k, (m : ℝ) ^ 2 := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_le_sum hpt
      have hpref : ∑ m ∈ Finset.range k, (if m < k₁ then frobSq (R_mat alg L m) else 0) = M₂ := by
        rw [← Finset.sum_filter]
        have hfilt : (Finset.range k).filter (fun m => m < k₁) = Finset.range k₁ := by
          ext m; simp only [Finset.mem_filter, Finset.mem_range]; omega
        rw [hfilt]
      rw [hpref] at hle1
      have hcube := mul_le_mul_of_nonneg_left (sum_range_sq_le_cube_div_three k) (by positivity : 0 ≤ η * (d : ℝ) / 3)
      linarith [show (η * (d : ℝ) / 3) * ((k : ℝ) ^ 3 / 3) = (η * (d : ℝ) / 9) * (k : ℝ) ^ 3 by ring]
    have hprod : (∑ m ∈ Finset.range k, frobSq (Delta_mat alg μ k m)) * (∑ m ∈ Finset.range k, frobSq (R_mat alg L m)) ≤
        (Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ) + (η / 3) * ((d : ℝ) * (k : ℝ))) ^ 2 := by
      have hmul : (∑ m ∈ Finset.range k, frobSq (Delta_mat alg μ k m)) * (∑ m ∈ Finset.range k, frobSq (R_mat alg L m)) ≤
          (η * (d : ℝ) / (k : ℝ)) * (M₂ + (η * (d : ℝ) / 9) * (k : ℝ) ^ 3) :=
        mul_le_mul (hΔ_bound k hk).1 hsumR2 (Finset.sum_nonneg fun _ _ => frobSq_nonneg _) (by positivity)
      have hprod_nn : 0 ≤ η * (d : ℝ) * M₂ := mul_nonneg (mul_nonneg hη.le hd_pos.le) hM₂_nn
      have hexp : (Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ) + (η / 3) * ((d : ℝ) * (k : ℝ))) ^ 2 =
          η * (d : ℝ) * M₂ / (k : ℝ) + (η / 3) ^ 2 * (d : ℝ) ^ 2 * (k : ℝ) ^ 2 +
          2 * (Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ)) * ((η / 3) * ((d : ℝ) * (k : ℝ))) := by
        rw [add_sq, div_pow, Real.sq_sqrt hprod_nn, Real.sq_sqrt hk_pos.le]
        ring
      have hcross : 0 ≤ 2 * (Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ)) *
          ((η / 3) * ((d : ℝ) * (k : ℝ))) :=
        mul_nonneg (mul_nonneg zero_le_two (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)))
          (mul_nonneg (div_nonneg hη.le (by norm_num)) (mul_nonneg hd_pos.le hk_pos.le))
      have hrhs : (η * (d : ℝ) / (k : ℝ)) * (M₂ + (η * (d : ℝ) / 9) * (k : ℝ) ^ 3) =
          η * (d : ℝ) * M₂ / (k : ℝ) + (η / 3) ^ 2 * (d : ℝ) ^ 2 * (k : ℝ) ^ 2 := by
        field_simp [hk_pos.ne']; ring
      linarith
    have hsqrt := Real.sqrt_le_sqrt (le_trans hcs hprod)
    have hrhs_nn : 0 ≤ Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ) + (η / 3) * ((d : ℝ) * (k : ℝ)) :=
      add_nonneg (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
        (mul_nonneg (div_nonneg hη.le (by norm_num)) (mul_nonneg hd_pos.le hk_pos.le))
    rw [Real.sqrt_sq (Finset.sum_nonneg fun _ _ => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)),
      Real.sqrt_sq hrhs_nn] at hsqrt
    exact le_trans h1 hsqrt
  -- Assemble all 5 trace bounds
  have htr_eq := congrArg Matrix.trace hres_V
  simp only [Matrix.trace_add, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul] at htr_eq
  have hsum_abs :
      Matrix.trace ((κ - 1) • (UV_mat d k - ∑ m ∈ Finset.range k, U_mat d k m * UV_mat d m)) ≤
        |Matrix.trace (R_mat alg L k)| + |Matrix.trace (κ • R_mat alg μ k)| +
        (κ - 1) * |Matrix.trace (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m)| +
        (κ - 1) * |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m)| +
        (κ - 1) * |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * R_mat alg L m)| := by
    have htr_smul : Matrix.trace (κ • R_mat alg μ k) = κ * Matrix.trace (R_mat alg μ k) := by
      rw [Matrix.trace_smul, smul_eq_mul]
    rw [Matrix.trace_smul, smul_eq_mul, Matrix.trace_sub]
    dsimp only [κ] at htr_eq ⊢
    rw [htr_eq]
    have ha1 := le_abs_self (Matrix.trace (R_mat alg L k))
    have ha2 : -(L / μ * Matrix.trace (R_mat alg μ k)) ≤ |Matrix.trace ((L / μ) • R_mat alg μ k)| := by
      rw [htr_smul]; exact neg_le_abs _
    have ha3 := mul_le_mul_of_nonneg_left (le_abs_self (Matrix.trace (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m))) hκm1_pos.le
    have ha4 := mul_le_mul_of_nonneg_left (le_abs_self (Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m))) hκm1_pos.le
    have ha5 := mul_le_mul_of_nonneg_left (le_abs_self (Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * R_mat alg L m))) hκm1_pos.le
    linarith
  have htotal_dk :
      ((κ - 1) / 4) * ((d : ℝ) * (k : ℝ)) ≤
        ((2 * κ / Real.sqrt 3) * Real.sqrt η + ((κ - 1) / 3) * η +
        (κ - 1) * M₁ / (Real.sqrt (d : ℝ) * (k : ℝ) ^ 2) +
        (κ - 1) * Real.sqrt (η * M₂) / (Real.sqrt (d : ℝ) * (k : ℝ) * Real.sqrt (k : ℝ))) *
        ((d : ℝ) * (k : ℝ)) := by
    have hcomb :
        |Matrix.trace (R_mat alg L k)| + |Matrix.trace (κ • R_mat alg μ k)| +
        (κ - 1) * |Matrix.trace (∑ m ∈ Finset.range k, U_mat d k m * R_mat alg L m)| +
        (κ - 1) * |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * UV_mat d m)| +
        (κ - 1) * |Matrix.trace (∑ m ∈ Finset.range k, Delta_mat alg μ k m * R_mat alg L m)| ≤
        Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) +
        κ * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) +
        (κ - 1) * (Real.sqrt (d : ℝ) * M₁ / (k : ℝ) + (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ))) +
        (κ - 1) * ((1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ))) +
        (κ - 1) * (Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ) + (η / 3) * ((d : ℝ) * (k : ℝ))) := by
      have h3' := mul_le_mul_of_nonneg_left htr3 hκm1_pos.le
      have h4' := mul_le_mul_of_nonneg_left htr4 hκm1_pos.le
      have h5' := mul_le_mul_of_nonneg_left htr5 hκm1_pos.le
      linarith [htr1, htr2]
    have hrhs_eq :
        Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) +
        κ * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ)) +
        (κ - 1) * (Real.sqrt (d : ℝ) * M₁ / (k : ℝ) + (1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ))) +
        (κ - 1) * ((1 / 2) * Real.sqrt (η / 3) * ((d : ℝ) * (k : ℝ))) +
        (κ - 1) * (Real.sqrt (η * (d : ℝ) * M₂) / Real.sqrt (k : ℝ) + (η / 3) * ((d : ℝ) * (k : ℝ))) =
        ((2 * κ / Real.sqrt 3) * Real.sqrt η + ((κ - 1) / 3) * η +
        (κ - 1) * M₁ / (Real.sqrt (d : ℝ) * (k : ℝ) ^ 2) +
        (κ - 1) * Real.sqrt (η * M₂) / (Real.sqrt (d : ℝ) * (k : ℝ) * Real.sqrt (k : ℝ))) *
        ((d : ℝ) * (k : ℝ)) := by
      have hsqrt3 : Real.sqrt (η / 3) = Real.sqrt η / Real.sqrt 3 := Real.sqrt_div hη.le 3
      have hsqd : Real.sqrt (d : ℝ) ^ 2 = (d : ℝ) := Real.sq_sqrt hd_pos.le
      have hrt_d : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hd_pos).ne'
      have hrt_k : Real.sqrt (k : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hk_pos).ne'
      have hrt_3 : Real.sqrt 3 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 3)).ne'
      have hsqrt_M2 : Real.sqrt (η * (d : ℝ) * M₂) = Real.sqrt (d : ℝ) * Real.sqrt (η * M₂) := by
        rw [show η * (d : ℝ) * M₂ = (d : ℝ) * (η * M₂) by ring, Real.sqrt_mul hd_pos.le]
      rw [hsqrt3, hsqrt_M2]
      field_simp [hrt_d, hrt_k, hrt_3, hk_pos.ne']
      ring_nf
      rw [hsqd]
    linarith [htr_lhs, hsum_abs, hcomb]
  exact le_of_mul_le_mul_right htotal_dk (by positivity)

/-- Core Tier 1 elementary trace obstruction (dimension-independent!):
if `∑_{j < k} ‖K_λ(k, j)‖_F² ≤ (1 + ε) d / (k + 1)` and `‖C_λ(k)‖_F² ≤ B² / (k + 1)`
for all `k ≥ k₀` and `λ ∈ {μ, L}` with `0 < μ < L`, then `((1 - μ / L)² / 36) < ε`. -/
theorem trace_obstruction_eps_lower {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L ε B : ℝ} (hd : 0 < d) (hμ : 0 < μ) (hμL : μ < L) (hε0 : 0 ≤ ε) (hB0 : 0 ≤ B)
    (k₀ : ℕ)
    (hvar_μ : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg μ k j) ≤
      (1 + ε) * (d : ℝ) / ((k : ℝ) + 1))
    (hvar_L : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg L k j) ≤
      (1 + ε) * (d : ℝ) / ((k : ℝ) + 1))
    (hbias_μ : ∀ k ≥ k₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1))
    (hbias_L : ∀ k ≥ k₀, frobSq (C_mat alg L k) ≤ B ^ 2 / ((k : ℝ) + 1)) :
    (1 - μ / L) ^ 2 / 36 < ε := by
  by_contra hle
  push_neg at hle
  have hL : 0 < L := lt_trans hμ hμL
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  let κ : ℝ := L / μ
  have hκ1 : 1 < κ := (one_lt_div hμ).mpr hμL
  have hκ_pos : 0 < κ := by linarith
  have hκm1_pos : 0 < κ - 1 := by linarith
  have hε_le : ε ≤ ((κ - 1) / (6 * κ)) ^ 2 := by
    have h1 : (1 - μ / L) ^ 2 / 36 = ((κ - 1) / (6 * κ)) ^ 2 := by
      simp only [κ]; field_simp [hμ.ne', hL.ne']; ring
    linarith
  have hgap_ε : (2 * κ / Real.sqrt 3) * Real.sqrt ε + ((κ - 1) / 3) * ε < (κ - 1) / 4 := by
    have hsqrt_ε : Real.sqrt ε ≤ (κ - 1) / (6 * κ) := by
      calc
        Real.sqrt ε ≤ Real.sqrt (((κ - 1) / (6 * κ)) ^ 2) := Real.sqrt_le_sqrt hε_le
        _ = (κ - 1) / (6 * κ) := Real.sqrt_sq (by positivity)
    have hterm1 : (2 * κ / Real.sqrt 3) * Real.sqrt ε ≤ (κ - 1) / (3 * Real.sqrt 3) := by
      calc
        (2 * κ / Real.sqrt 3) * Real.sqrt ε
          ≤ (2 * κ / Real.sqrt 3) * ((κ - 1) / (6 * κ)) :=
            mul_le_mul_of_nonneg_left hsqrt_ε (by positivity)
        _ = (κ - 1) / (3 * Real.sqrt 3) := by
            field_simp [hκ_pos.ne', (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 3)).ne']
            ring
    have hε_le_36 : ε ≤ 1 / 36 := by
      have hfrac : (κ - 1) / (6 * κ) ≤ 1 / 6 := by
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
      calc
        ε ≤ ((κ - 1) / (6 * κ)) ^ 2 := hε_le
        _ ≤ (1 / 6) ^ 2 := pow_le_pow_left₀ (by positivity) hfrac 2
        _ = 1 / 36 := by norm_num
    have hsqrt3_gt : (17 : ℝ) / 10 < Real.sqrt 3 := by
      have hsq : ((17 : ℝ) / 10) ^ 2 < 3 := by norm_num
      have h := Real.sqrt_lt_sqrt (by norm_num) hsq
      rwa [Real.sqrt_sq (by norm_num)] at h
    have h13 : (1 : ℝ) / (3 * Real.sqrt 3) < 10 / 51 := by
      rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
      linarith
    have hterm1_lt : (κ - 1) / (3 * Real.sqrt 3) < (κ - 1) * (10 / 51) := by
      calc
        (κ - 1) / (3 * Real.sqrt 3) = (κ - 1) * (1 / (3 * Real.sqrt 3)) := by ring
        _ < (κ - 1) * (10 / 51) := mul_lt_mul_of_pos_left h13 hκm1_pos
    have hterm2 : ((κ - 1) / 3) * ε ≤ (κ - 1) * (1 / 108) := by
      calc
        ((κ - 1) / 3) * ε ≤ ((κ - 1) / 3) * (1 / 36) :=
          mul_le_mul_of_nonneg_left hε_le_36 (by linarith)
        _ = (κ - 1) * (1 / 108) := by ring
    have hconst : (κ - 1) * (10 / 51) + (κ - 1) * (1 / 108) < (κ - 1) / 4 := by nlinarith
    linarith
  let gap0 : ℝ := (κ - 1) / 4 - ((2 * κ / Real.sqrt 3) * Real.sqrt ε + ((κ - 1) / 3) * ε)
  have hgap0 : 0 < gap0 := sub_pos.mpr hgap_ε
  let δ : ℝ := min ((gap0 * Real.sqrt 3 / (8 * κ)) ^ 2) (gap0 / (4 * (κ - 1)))
  have hδ_pos : 0 < δ := lt_min (by positivity) (by positivity)
  let η : ℝ := ε + δ
  have hη_pos : 0 < η := by linarith
  have hgap_η : (2 * κ / Real.sqrt 3) * Real.sqrt η + ((κ - 1) / 3) * η < (κ - 1) / 4 := by
    have hsqrt_add : Real.sqrt (ε + δ) ≤ Real.sqrt ε + Real.sqrt δ := by
      have h1 : ε + δ ≤ (Real.sqrt ε + Real.sqrt δ) ^ 2 := by
        rw [add_sq, Real.sq_sqrt hε0, Real.sq_sqrt hδ_pos.le]
        have : 0 ≤ 2 * Real.sqrt ε * Real.sqrt δ := by positivity
        linarith
      calc
        Real.sqrt (ε + δ) ≤ Real.sqrt ((Real.sqrt ε + Real.sqrt δ) ^ 2) := Real.sqrt_le_sqrt h1
        _ = Real.sqrt ε + Real.sqrt δ := Real.sqrt_sq (by positivity)
    have hsqrt_δ : Real.sqrt δ ≤ gap0 * Real.sqrt 3 / (8 * κ) := by
      calc
        Real.sqrt δ ≤ Real.sqrt ((gap0 * Real.sqrt 3 / (8 * κ)) ^ 2) :=
          Real.sqrt_le_sqrt (min_le_left _ _)
        _ = gap0 * Real.sqrt 3 / (8 * κ) := Real.sqrt_sq (by positivity)
    have h1 : (2 * κ / Real.sqrt 3) * Real.sqrt δ ≤ gap0 / 4 := by
      calc
        (2 * κ / Real.sqrt 3) * Real.sqrt δ
          ≤ (2 * κ / Real.sqrt 3) * (gap0 * Real.sqrt 3 / (8 * κ)) :=
            mul_le_mul_of_nonneg_left hsqrt_δ (by positivity)
        _ = gap0 / 4 := by
            field_simp [hκ_pos.ne', (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 3)).ne']
            ring
    have h2 : ((κ - 1) / 3) * δ ≤ gap0 / 12 := by
      calc
        ((κ - 1) / 3) * δ ≤ ((κ - 1) / 3) * (gap0 / (4 * (κ - 1))) :=
          mul_le_mul_of_nonneg_left (min_le_right _ _) (by linarith)
        _ = gap0 / 12 := by field_simp [hκm1_pos.ne']; ring
    have h3 : (2 * κ / Real.sqrt 3) * Real.sqrt η ≤
        (2 * κ / Real.sqrt 3) * Real.sqrt ε + (2 * κ / Real.sqrt 3) * Real.sqrt δ := by
      have hmul := mul_le_mul_of_nonneg_left hsqrt_add (by positivity : 0 ≤ 2 * κ / Real.sqrt 3)
      linarith
    have h4 : ((κ - 1) / 3) * η = ((κ - 1) / 3) * ε + ((κ - 1) / 3) * δ := by ring
    linarith [show gap0 = (κ - 1) / 4 - ((2 * κ / Real.sqrt 3) * Real.sqrt ε + ((κ - 1) / 3) * ε) from rfl]
  obtain ⟨N₁, hN₁⟩ := exists_nat_gt ((2 * B / (δ * Real.sqrt (d : ℝ))) ^ 2)
  let k₁ : ℕ := max (max k₀ 2) N₁
  have hk1_k0 : k₀ ≤ k₁ := le_trans (le_max_left _ _) (le_max_left _ _)
  have hk1_2 : 2 ≤ k₁ := le_trans (le_max_right _ _) (le_max_left _ _)
  have hk1_N1 : N₁ ≤ k₁ := le_max_right _ _
  have hΔ_bound : ∀ m ≥ k₁,
      ∑ j ∈ Finset.range m, frobSq (Delta_mat alg μ m j) ≤ η * (d : ℝ) / (m : ℝ) ∧
      ∑ j ∈ Finset.range m, frobSq (Delta_mat alg L m j) ≤ η * (d : ℝ) / (m : ℝ) := by
    intro m hm
    have hm_k0 : k₀ ≤ m := le_trans hk1_k0 hm
    have hm_1 : 1 ≤ m := by omega
    have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm_1
    have htail : 2 * B * Real.sqrt (d : ℝ) / ((m : ℝ) * Real.sqrt ((m : ℝ) + 1)) ≤
        δ * (d : ℝ) / (m : ℝ) := by
      have hm1_gt : (2 * B / (δ * Real.sqrt (d : ℝ))) ^ 2 < (m : ℝ) + 1 := by
        have : (N₁ : ℝ) ≤ (m : ℝ) := Nat.cast_le.mpr (le_trans hk1_N1 hm)
        linarith
      have hsqrt_gt : 2 * B / (δ * Real.sqrt (d : ℝ)) ≤ Real.sqrt ((m : ℝ) + 1) := by
        calc
          2 * B / (δ * Real.sqrt (d : ℝ))
            = Real.sqrt ((2 * B / (δ * Real.sqrt (d : ℝ))) ^ 2) := (Real.sqrt_sq (by positivity)).symm
          _ ≤ Real.sqrt ((m : ℝ) + 1) := Real.sqrt_le_sqrt hm1_gt.le
      have hmul : 2 * B ≤ Real.sqrt ((m : ℝ) + 1) * (δ * Real.sqrt (d : ℝ)) :=
        (div_le_iff₀ (by positivity)).mp hsqrt_gt
      have hmul2 : 2 * B * Real.sqrt (d : ℝ) ≤ δ * (d : ℝ) * Real.sqrt ((m : ℝ) + 1) := by
        have h1 := mul_le_mul_of_nonneg_right hmul (Real.sqrt_nonneg (d : ℝ))
        have hsqd : Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ) = (d : ℝ) := Real.mul_self_sqrt hd_pos.le
        calc
          2 * B * Real.sqrt (d : ℝ)
            ≤ Real.sqrt ((m : ℝ) + 1) * (δ * Real.sqrt (d : ℝ)) * Real.sqrt (d : ℝ) := h1
          _ = δ * (Real.sqrt (d : ℝ) * Real.sqrt (d : ℝ)) * Real.sqrt ((m : ℝ) + 1) := by ring
          _ = δ * (d : ℝ) * Real.sqrt ((m : ℝ) + 1) := by rw [hsqd]
      rw [div_le_div_iff₀ (by positivity) hm_pos]
      nlinarith
    have hμb := delta_mat_pythagorean alg hε0 hB0 hm_1 (hvar_μ m hm_k0) (hbias_μ m hm_k0)
    have hLb := delta_mat_pythagorean alg hε0 hB0 hm_1 (hvar_L m hm_k0) (hbias_L m hm_k0)
    have hsum_eq : ε * (d : ℝ) / (m : ℝ) + δ * (d : ℝ) / (m : ℝ) = η * (d : ℝ) / (m : ℝ) := by
      simp only [η]; ring
    exact ⟨by linarith, by linarith⟩
  let M₁ : ℝ := ∑ m ∈ Finset.range k₁, Real.sqrt (frobSq (R_mat alg L m))
  let M₂ : ℝ := ∑ m ∈ Finset.range k₁, frobSq (R_mat alg L m)
  let margin : ℝ := (κ - 1) / 4 - ((2 * κ / Real.sqrt 3) * Real.sqrt η + ((κ - 1) / 3) * η)
  have hmargin : 0 < margin := sub_pos.mpr hgap_η
  obtain ⟨N₂, hN₂⟩ := exists_nat_gt (max ((4 * (κ - 1) * M₁) / (Real.sqrt (d : ℝ) * margin))
    ((4 * (κ - 1) * Real.sqrt (η * M₂)) / (Real.sqrt (d : ℝ) * margin)))
  let k : ℕ := max k₁ (max N₂ 1)
  have hk_k1 : k₁ ≤ k := le_max_left _ _
  have hk_N2 : N₂ ≤ k := le_trans (le_max_left _ _) (le_max_right _ _)
  have hk_1 : 1 ≤ k := le_trans (le_max_right _ _) (le_max_right _ _)
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk_1
  have hk_ge1 : (1 : ℝ) ≤ (k : ℝ) := Nat.one_le_cast.mpr hk_1
  have hsqrt_k_ge1 : 1 ≤ Real.sqrt (k : ℝ) := by
    simpa [Real.sqrt_one] using Real.sqrt_le_sqrt hk_ge1
  have hpref1 : (κ - 1) * M₁ / (Real.sqrt (d : ℝ) * (k : ℝ) ^ 2) ≤ margin / 4 := by
    have hgt : 4 * (κ - 1) * M₁ / (Real.sqrt (d : ℝ) * margin) < (k : ℝ) := by
      have : (N₂ : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hk_N2
      exact lt_of_le_of_lt (le_max_left _ _) (lt_of_lt_of_le hN₂ this)
    have hmul : 4 * (κ - 1) * M₁ ≤ (k : ℝ) * (Real.sqrt (d : ℝ) * margin) :=
      ((div_lt_iff₀ (mul_pos (Real.sqrt_pos.mpr hd_pos) hmargin)).mp hgt).le
    rw [div_le_div_iff₀ (mul_pos (Real.sqrt_pos.mpr hd_pos) (pow_pos hk_pos 2)) (by norm_num)]
    have hk2_ge : (k : ℝ) ≤ (k : ℝ) ^ 2 := by
      calc (k : ℝ) = (k : ℝ) * 1 := (mul_one _).symm
        _ ≤ (k : ℝ) * (k : ℝ) := mul_le_mul_of_nonneg_left hk_ge1 hk_pos.le
        _ = (k : ℝ) ^ 2 := (sq _).symm
    have hnn : 0 ≤ Real.sqrt (d : ℝ) * margin := mul_nonneg (Real.sqrt_nonneg _) hmargin.le
    calc
      (κ - 1) * M₁ * 4 = 4 * (κ - 1) * M₁ := by ring
      _ ≤ (k : ℝ) * (Real.sqrt (d : ℝ) * margin) := hmul
      _ ≤ (k : ℝ) ^ 2 * (Real.sqrt (d : ℝ) * margin) := mul_le_mul_of_nonneg_right hk2_ge hnn
      _ = margin * (Real.sqrt (d : ℝ) * (k : ℝ) ^ 2) := by ring
  have hpref2 : (κ - 1) * Real.sqrt (η * M₂) / (Real.sqrt (d : ℝ) * (k : ℝ) * Real.sqrt (k : ℝ)) ≤
      margin / 4 := by
    have hgt : 4 * (κ - 1) * Real.sqrt (η * M₂) / (Real.sqrt (d : ℝ) * margin) < (k : ℝ) := by
      have : (N₂ : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hk_N2
      exact lt_of_le_of_lt (le_max_right _ _) (lt_of_lt_of_le hN₂ this)
    have hmul : 4 * (κ - 1) * Real.sqrt (η * M₂) ≤ (k : ℝ) * (Real.sqrt (d : ℝ) * margin) :=
      ((div_lt_iff₀ (mul_pos (Real.sqrt_pos.mpr hd_pos) hmargin)).mp hgt).le
    rw [div_le_div_iff₀ (mul_pos (mul_pos (Real.sqrt_pos.mpr hd_pos) hk_pos)
      (Real.sqrt_pos.mpr hk_pos)) (by norm_num)]
    have hkk : (k : ℝ) ≤ (k : ℝ) * Real.sqrt (k : ℝ) := by
      calc (k : ℝ) = (k : ℝ) * 1 := (mul_one _).symm
        _ ≤ (k : ℝ) * Real.sqrt (k : ℝ) := mul_le_mul_of_nonneg_left hsqrt_k_ge1 hk_pos.le
    have hnn : 0 ≤ Real.sqrt (d : ℝ) * margin := mul_nonneg (Real.sqrt_nonneg _) hmargin.le
    calc
      (κ - 1) * Real.sqrt (η * M₂) * 4 = 4 * (κ - 1) * Real.sqrt (η * M₂) := by ring
      _ ≤ (k : ℝ) * (Real.sqrt (d : ℝ) * margin) := hmul
      _ ≤ ((k : ℝ) * Real.sqrt (k : ℝ)) * (Real.sqrt (d : ℝ) * margin) :=
          mul_le_mul_of_nonneg_right hkk hnn
      _ = margin * (Real.sqrt (d : ℝ) * (k : ℝ) * Real.sqrt (k : ℝ)) := by ring
  have hk_bound := trace_obstruction_step_k alg hd hμ hμL hη_pos hk1_2 hΔ_bound hk_k1
  dsimp only at hk_bound
  linarith [show margin = (κ - 1) / 4 - ((2 * κ / Real.sqrt 3) * Real.sqrt η + ((κ - 1) / 3) * η) from rfl]

/-- **Tier 1 Theorem (Claim (II) `> 1` for EVERY `0 < μ < L` and EVERY `d ≥ 1`):**
For every non-adaptive algorithm `alg` on strongly convex least squares `InLSClass d μ L D σ`,
`limsup_{t→∞} (supNonAdaptiveRisk alg ... (t+1) / minimaxRate ... (t+1)) ≥ 1 + (1 - μ/L)²/36 > 1`. -/
theorem stronglyConvex_limsup_ge_trace_bound {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L D σ : ℝ} (hd : 0 < d) (hμ : 0 < μ) (hμL : μ < L) (hD : 0 < D) (hσ : 0 < σ) :
    ENNReal.ofReal (1 + (1 - μ / L) ^ 2 / 36) ≤
      Filter.limsup (fun t : ℕ =>
        supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
          minimaxRate d (InLSClass d μ L D σ) (t + 1)) Filter.atTop := by
  have hL : 0 < L := lt_trans hμ hμL
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  by_contra hlt
  push_neg at hlt
  -- Obtain a real `r < 1 + (1 - μ/L)²/36` strictly above the `limsup`
  let target : ℝ := 1 + (1 - μ / L) ^ 2 / 36
  have htarget_pos : 0 < target := by positivity
  let Lval : ENNReal := Filter.limsup (fun t : ℕ =>
    supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
      minimaxRate d (InLSClass d μ L D σ) (t + 1)) Filter.atTop
  have hLval_ne_top : Lval ≠ ⊤ := ne_top_of_lt hlt
  have htoReal_lt : Lval.toReal < target := by
    have h1 := (ENNReal.toReal_lt_toReal hLval_ne_top ENNReal.ofReal_ne_top).mpr hlt
    rwa [ENNReal.toReal_ofReal htarget_pos.le] at h1
  let r : ℝ := max 1 ((Lval.toReal + target) / 2)
  have hr_ge1 : 1 ≤ r := le_max_left _ _
  have hr_lt_target : r < target := by
    refine max_lt ?_ (by linarith)
    have hgap_pos : 0 < (1 - μ / L) ^ 2 / 36 := by
      have hne : 1 - μ / L ≠ 0 := by
        have : μ / L < 1 := (div_lt_one hL).mpr hμL
        linarith
      positivity
    dsimp only [target]; linarith
  have hLval_lt_r : Lval < ENNReal.ofReal r := by
    have h1 : Lval.toReal < r := lt_of_lt_of_le (by linarith) (le_max_right _ _)
    rw [← ENNReal.ofReal_toReal hLval_ne_top]
    exact (ENNReal.ofReal_lt_ofReal_iff (by linarith)).mpr h1
  -- Eventually `supNonAdaptiveRisk (t+1) / minimaxRate (t+1) < ENNReal.ofReal r`
  have hev : ∀ᶠ t : ℕ in Filter.atTop,
      supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
        minimaxRate d (InLSClass d μ L D σ) (t + 1) < ENNReal.ofReal r :=
    Filter.eventually_lt_of_limsup_lt hLval_lt_r
  rw [Filter.eventually_atTop] at hev
  obtain ⟨T₁, hT₁⟩ := hev
  -- Pick `ε := (r - 1 + (target - 1)) / 2 < (1 - μ/L)²/36`, so `r < 1 + ε < target`
  let ε : ℝ := ((r - 1) + (1 - μ / L) ^ 2 / 36) / 2
  have hε0 : 0 ≤ ε := by
    have h1 : 0 ≤ r - 1 := by linarith
    have h2 : 0 ≤ (1 - μ / L) ^ 2 / 36 := by positivity
    dsimp only [ε]; linarith
  have hr_lt_1ε : r < 1 + ε := by dsimp only [ε, target] at *; linarith
  have hε_le_gap : ε ≤ (1 - μ / L) ^ 2 / 36 := by dsimp only [ε, target] at *; linarith
  -- Choose `T₂` so that for all `k ≥ T₂`, `r * (1 + L² D² / (μ σ² d (k+1))) ≤ 1 + ε`
  obtain ⟨T₂, hT₂⟩ := exists_nat_gt (r * (L ^ 2 * D ^ 2) / ((1 + ε - r) * (μ * σ ^ 2 * (d : ℝ))))
  let k₀ : ℕ := max T₁ T₂
  have hsup_k : ∀ k ≥ k₀,
      supNonAdaptiveRisk alg (InLSClass d μ L D σ) (k + 1) ≤
        ENNReal.ofReal ((1 + ε) * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1))) := by
    intro k hk
    have hk_T1 : T₁ ≤ k := le_trans (le_max_left _ _) hk
    have hk_T2 : T₂ ≤ k := le_trans (le_max_right _ _) hk
    have hdiv_lt := hT₁ k hk_T1
    have hR_pos := minimaxRate_pos (μ := μ) (L := L) (D := D) (σ := σ)
      hd (Nat.succ_pos k) hL hμL.le hD hσ
    have hR_top := minimaxRate_ne_top_stronglyConvex (d := d) (μ := μ) (L := L) (D := D) (σ := σ)
      (Nat.succ_pos k) hμ hL
    have hmul_le : supNonAdaptiveRisk alg (InLSClass d μ L D σ) (k + 1) ≤
        ENNReal.ofReal r * minimaxRate d (InLSClass d μ L D σ) (k + 1) := by
      exact (ENNReal.div_le_iff hR_pos.ne' hR_top).mp hdiv_lt.le
    have hR_le := minimaxRate_le_stronglyConvex (d := d) (μ := μ) (L := L) (D := D) (σ := σ)
      (Nat.succ_pos k) hμ hL
    have hprod_le : ENNReal.ofReal r * minimaxRate d (InLSClass d μ L D σ) (k + 1) ≤
        ENNReal.ofReal (r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
          L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2))) := by
      calc
        ENNReal.ofReal r * minimaxRate d (InLSClass d μ L D σ) (k + 1)
          ≤ ENNReal.ofReal r * ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * ((k + 1 : ℕ) : ℝ)) +
              L ^ 2 * D ^ 2 / (2 * μ * ((k + 1 : ℕ) : ℝ) ^ 2)) := mul_le_mul_right hR_le _
        _ = ENNReal.ofReal (r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
              L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2))) := by
            rw [← ENNReal.ofReal_mul (by linarith)]; push_cast; rfl
    have hreal_le :
        r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
          L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2)) ≤
        (1 + ε) * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by
      have hk1_pos : (0 : ℝ) < (k : ℝ) + 1 := by positivity
      have hgt : r * (L ^ 2 * D ^ 2) / ((1 + ε - r) * (μ * σ ^ 2 * (d : ℝ))) < (k : ℝ) + 1 := by
        have : (T₂ : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hk_T2
        linarith
      have hden : 0 < (1 + ε - r) * (μ * σ ^ 2 * (d : ℝ)) :=
        mul_pos (sub_pos.mpr hr_lt_1ε) (by positivity)
      have h1 : r * (L ^ 2 * D ^ 2) ≤ ((k : ℝ) + 1) * ((1 + ε - r) * (μ * σ ^ 2 * (d : ℝ))) :=
        ((div_lt_iff₀ hden).mp hgt).le
      have hdiff : (1 + ε) * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) -
          r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
            L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2)) =
          (((k : ℝ) + 1) * ((1 + ε - r) * (μ * σ ^ 2 * (d : ℝ))) - r * (L ^ 2 * D ^ 2)) /
            (2 * μ * ((k : ℝ) + 1) ^ 2) := by
        field_simp [hμ.ne', hk1_pos.ne']; ring
      have hnn : 0 ≤ (((k : ℝ) + 1) * ((1 + ε - r) * (μ * σ ^ 2 * (d : ℝ))) - r * (L ^ 2 * D ^ 2)) /
          (2 * μ * ((k : ℝ) + 1) ^ 2) := div_nonneg (by linarith) (by positivity)
      linarith
    exact le_trans hmul_le (le_trans hprod_le (ENNReal.ofReal_le_ofReal hreal_le))
  -- Apply `extract_row_and_bias_bounds` and `trace_obstruction_eps_lower`!
  let B : ℝ := Real.sqrt ((1 + ε) * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2))
  have hBsq : B ^ 2 = (1 + ε) * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2) := Real.sq_sqrt (by positivity)
  have hμ_ext := fun k hk => extract_row_and_bias_bounds alg hd hμ le_rfl hμL.le hD hσ
    (by linarith : 0 ≤ 1 + ε) (hsup_k k hk)
  have hL_ext := fun k hk => extract_row_and_bias_bounds alg hd hL hμL.le le_rfl hD hσ
    (by linarith : 0 ≤ 1 + ε) (hsup_k k hk)
  have hbias_μ : ∀ k ≥ k₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1) := by
    intro k hk
    have hb := (hμ_ext k hk).2.2
    rw [hBsq, div_div]
    exact hb
  have hbias_L : ∀ k ≥ k₀, frobSq (C_mat alg L k) ≤ B ^ 2 / ((k : ℝ) + 1) := by
    intro k hk
    have hb := (hL_ext k hk).2.2
    rw [hBsq, div_div]
    have hle_div : (1 + ε) * σ ^ 2 * (d : ℝ) ^ 2 / (L * D ^ 2 * ((k : ℝ) + 1)) ≤
        (1 + ε) * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2 * ((k : ℝ) + 1)) := by gcongr
    exact le_trans hb hle_div
  have hcontra := trace_obstruction_eps_lower alg hd hμ hμL hε0 (Real.sqrt_nonneg _) k₀
    (fun k hk => (hμ_ext k hk).1) (fun k hk => (hL_ext k hk).1) hbias_μ hbias_L
  linarith

/-! ## Section 6A: Self-Contained Complex Arithmetic, Exponential, Logarithm, and Power -/

/-- Lightweight complex numbers `ℝ × ℝ` (avoids unbuilt `Analysis.Complex` oleans). -/
@[ext]
structure C2 where
  re : ℝ
  im : ℝ

namespace C2

instance : Zero C2 := ⟨⟨0, 0⟩⟩
instance : One C2 := ⟨⟨1, 0⟩⟩
instance : Add C2 := ⟨fun z w => ⟨z.re + w.re, z.im + w.im⟩⟩
instance : Neg C2 := ⟨fun z => ⟨-z.re, -z.im⟩⟩
instance : Sub C2 := ⟨fun z w => ⟨z.re - w.re, z.im - w.im⟩⟩
instance : Mul C2 := ⟨fun z w => ⟨z.re * w.re - z.im * w.im, z.re * w.im + z.im * w.re⟩⟩
instance : SMul ℝ C2 := ⟨fun c z => ⟨c * z.re, c * z.im⟩⟩

@[simp] lemma zero_re : (0 : C2).re = 0 := rfl
@[simp] lemma zero_im : (0 : C2).im = 0 := rfl
@[simp] lemma one_re : (1 : C2).re = 1 := rfl
@[simp] lemma one_im : (1 : C2).im = 0 := rfl
@[simp] lemma add_re (z w : C2) : (z + w).re = z.re + w.re := rfl
@[simp] lemma add_im (z w : C2) : (z + w).im = z.im + w.im := rfl
@[simp] lemma neg_re (z : C2) : (-z).re = -z.re := rfl
@[simp] lemma neg_im (z : C2) : (-z).im = -z.im := rfl
@[simp] lemma sub_re (z w : C2) : (z - w).re = z.re - w.re := rfl
@[simp] lemma sub_im (z w : C2) : (z - w).im = z.im - w.im := rfl
@[simp] lemma mul_re (z w : C2) : (z * w).re = z.re * w.re - z.im * w.im := rfl
@[simp] lemma mul_im (z w : C2) : (z * w).im = z.re * w.im + z.im * w.re := rfl
@[simp] lemma smul_re (c : ℝ) (z : C2) : (c • z).re = c * z.re := rfl
@[simp] lemma smul_im (c : ℝ) (z : C2) : (c • z).im = c * z.im := rfl

instance : CommRing C2 where
  add_assoc a b c := by ext <;> simp <;> ring
  zero_add a := by ext <;> simp
  add_zero a := by ext <;> simp
  nsmul := nsmulRec
  zsmul := zsmulRec
  neg_add_cancel a := by ext <;> simp
  add_comm a b := by ext <;> simp <;> ring
  left_distrib a b c := by ext <;> simp <;> ring
  right_distrib a b c := by ext <;> simp <;> ring
  zero_mul a := by ext <;> simp
  mul_zero a := by ext <;> simp
  mul_assoc a b c := by ext <;> simp <;> ring
  one_mul a := by ext <;> simp
  mul_one a := by ext <;> simp
  mul_comm a b := by ext <;> simp <;> ring
  sub_eq_add_neg a b := by ext <;> simp [sub_eq_add_neg]

instance : Module ℝ C2 where
  one_smul a := by ext <;> simp
  mul_smul r s a := by ext <;> simp [mul_assoc]
  smul_zero r := by ext <;> simp
  smul_add r a b := by ext <;> simp [mul_add]
  add_smul r s a := by ext <;> simp [add_mul]
  zero_smul a := by ext <;> simp

/-- Real embedding into `C2`. -/
def ofReal (x : ℝ) : C2 := ⟨x, 0⟩

@[simp] lemma ofReal_re (x : ℝ) : (ofReal x).re = x := rfl
@[simp] lemma ofReal_im (x : ℝ) : (ofReal x).im = 0 := rfl

lemma ofReal_mul (x y : ℝ) : ofReal (x * y) = ofReal x * ofReal y := by ext <;> simp [ofReal]
lemma ofReal_add (x y : ℝ) : ofReal (x + y) = ofReal x + ofReal y := by ext <;> simp [ofReal]
lemma ofReal_smul (c : ℝ) (z : C2) : ofReal c * z = c • z := by ext <;> simp [ofReal]
lemma smul_mul_assoc (c : ℝ) (z w : C2) : (c • z) * w = c • (z * w) := by ext <;> simp <;> ring
lemma mul_smul_comm (c : ℝ) (z w : C2) : z * (c • w) = c • (z * w) := by ext <;> simp <;> ring

lemma sum_re {ι : Type*} (s : Finset ι) (f : ι → C2) :
    (∑ i ∈ s, f i).re = ∑ i ∈ s, (f i).re := by
  induction s using Finset.cons_induction with
  | empty => simp
  | cons a s ha ih => simp [Finset.sum_cons, ih]

lemma sum_im {ι : Type*} (s : Finset ι) (f : ι → C2) :
    (∑ i ∈ s, f i).im = ∑ i ∈ s, (f i).im := by
  induction s using Finset.cons_induction with
  | empty => simp
  | cons a s ha ih => simp [Finset.sum_cons, ih]

/-- Complex conjugation on `C2`. -/
def conj (z : C2) : C2 := ⟨z.re, -z.im⟩

@[simp] lemma conj_re (z : C2) : z.conj.re = z.re := rfl
@[simp] lemma conj_im (z : C2) : z.conj.im = -z.im := rfl

lemma conj_add (z w : C2) : (z + w).conj = z.conj + w.conj := by
  ext
  · simp
  · simp; ring
lemma conj_mul (z w : C2) : (z * w).conj = z.conj * w.conj := by
  ext
  · simp
  · simp; ring
lemma conj_pow (z : C2) : ∀ n : ℕ, (z ^ n).conj = z.conj ^ n
  | 0 => by ext <;> simp
  | n + 1 => by rw [pow_succ, pow_succ, conj_mul, conj_pow z n]

/-- Squared modulus `re² + im²`. -/
def normSq (z : C2) : ℝ := z.re ^ 2 + z.im ^ 2

/-- Modulus `√(re² + im²)`. -/
noncomputable def norm (z : C2) : ℝ := Real.sqrt z.normSq

lemma normSq_nonneg (z : C2) : 0 ≤ z.normSq := add_nonneg (sq_nonneg _) (sq_nonneg _)
lemma norm_nonneg (z : C2) : 0 ≤ z.norm := Real.sqrt_nonneg _
lemma norm_sq (z : C2) : z.norm ^ 2 = z.normSq := Real.sq_sqrt (normSq_nonneg z)
lemma normSq_zero : (0 : C2).normSq = 0 := by simp [normSq]
lemma norm_zero : (0 : C2).norm = 0 := by simp [norm, normSq]
lemma norm_one : (1 : C2).norm = 1 := by simp [norm, normSq]
lemma norm_neg (z : C2) : (-z).norm = z.norm := by simp [norm, normSq]
lemma norm_conj (z : C2) : z.conj.norm = z.norm := by simp [norm, normSq]
lemma norm_ofReal (x : ℝ) : (ofReal x).norm = |x| := by
  simp [norm, normSq, ofReal, Real.sqrt_sq_eq_abs]

lemma mul_conj_re (z : C2) : (z * z.conj).re = z.normSq := by simp [normSq]; ring

lemma normSq_mul (z w : C2) : (z * w).normSq = z.normSq * w.normSq := by
  simp only [normSq, mul_re, mul_im]; ring

lemma norm_mul (z w : C2) : (z * w).norm = z.norm * w.norm := by
  simp only [norm, normSq_mul, Real.sqrt_mul (normSq_nonneg z)]

lemma norm_smul (c : ℝ) (z : C2) : (c • z).norm = |c| * z.norm := by
  rw [← ofReal_smul, norm_mul, norm_ofReal]

lemma norm_pow (z : C2) : ∀ n : ℕ, (z ^ n).norm = z.norm ^ n
  | 0 => by simp [norm_one]
  | n + 1 => by rw [pow_succ, pow_succ, norm_mul, norm_pow z n]

lemma abs_re_le_norm (z : C2) : |z.re| ≤ z.norm := by
  have h : z.re ^ 2 ≤ z.normSq := by unfold normSq; linarith [sq_nonneg z.im]
  calc |z.re| = Real.sqrt (z.re ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt z.normSq := Real.sqrt_le_sqrt h

lemma abs_im_le_norm (z : C2) : |z.im| ≤ z.norm := by
  have h : z.im ^ 2 ≤ z.normSq := by unfold normSq; linarith [sq_nonneg z.re]
  calc |z.im| = Real.sqrt (z.im ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt z.normSq := Real.sqrt_le_sqrt h

lemma norm_le_abs_re_add_abs_im (z : C2) : z.norm ≤ |z.re| + |z.im| := by
  have h : z.normSq ≤ (|z.re| + |z.im|) ^ 2 := by
    unfold normSq
    rw [add_sq, sq_abs, sq_abs]
    have : 0 ≤ 2 * |z.re| * |z.im| := by positivity
    linarith
  calc z.norm ≤ Real.sqrt ((|z.re| + |z.im|) ^ 2) := Real.sqrt_le_sqrt h
    _ = |z.re| + |z.im| := Real.sqrt_sq (add_nonneg (abs_nonneg _) (abs_nonneg _))

lemma norm_add_le (z w : C2) : (z + w).norm ≤ z.norm + w.norm := by
  have hcs : (z.re * w.re + z.im * w.im) ^ 2 ≤ z.normSq * w.normSq := by
    unfold normSq
    have : z.normSq * w.normSq - (z.re * w.re + z.im * w.im) ^ 2 =
        (z.re * w.im - z.im * w.re) ^ 2 := by unfold normSq; ring
    linarith [sq_nonneg (z.re * w.im - z.im * w.re)]
  have hdot : z.re * w.re + z.im * w.im ≤ z.norm * w.norm := by
    have h1 := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (normSq_nonneg z)] at h1
    exact le_trans (le_abs_self _) h1
  have hsq : (z + w).normSq ≤ (z.norm + w.norm) ^ 2 := by
    rw [add_sq, norm_sq, norm_sq]
    unfold normSq
    simp only [add_re, add_im]
    linarith
  calc (z + w).norm ≤ Real.sqrt ((z.norm + w.norm) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = z.norm + w.norm := Real.sqrt_sq (add_nonneg (norm_nonneg z) (norm_nonneg w))

lemma norm_sum_le {ι : Type*} (s : Finset ι) (f : ι → C2) :
    (∑ i ∈ s, f i).norm ≤ ∑ i ∈ s, (f i).norm := by
  induction s using Finset.cons_induction with
  | empty => simp [norm_zero]
  | cons a s ha ih =>
      rw [Finset.sum_cons, Finset.sum_cons]
      exact le_trans (norm_add_le _ _) (add_le_add le_rfl ih)

lemma norm_sub_ge (z w : C2) : z.norm - w.norm ≤ (z - w).norm := by
  have h := norm_add_le (z - w) w
  rw [sub_add_cancel] at h
  linarith

lemma norm_sub_le (z w : C2) : (z - w).norm ≤ z.norm + w.norm := by
  rw [sub_eq_add_neg]
  simpa [norm_neg] using norm_add_le z (-w)

end C2

/-- Factorial tail comparison: `∑ n, r^n / n!` is summable for every `r ≥ 0`. -/
lemma summable_pow_div_fact {r : ℝ} (hr : 0 ≤ r) :
    Summable (fun n : ℕ => r ^ n / (n.factorial : ℝ)) := by
  obtain ⟨N, hN⟩ := exists_nat_gt (2 * r)
  rw [← summable_nat_add_iff N]
  have hbound : ∀ k : ℕ,
      r ^ (N + k) / ((N + k).factorial : ℝ) ≤ (r ^ N / (N.factorial : ℝ)) * (1 / 2 : ℝ) ^ k := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
        have hstep : r / ((N + k + 1 : ℕ) : ℝ) ≤ 1 / 2 := by
          have hpos : (0 : ℝ) < ((N + k + 1 : ℕ) : ℝ) := by positivity
          rw [div_le_div_iff₀ hpos (by norm_num)]
          have hNk : (N : ℝ) ≤ ((N + k + 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : N ≤ N + k + 1)
          linarith
        have hfac : (((N + k) + 1).factorial : ℝ) = ((N + k + 1 : ℕ) : ℝ) * ((N + k).factorial : ℝ) := by
          rw [Nat.factorial_succ]; push_cast; ring
        have heq : r ^ (N + (k + 1)) / ((N + (k + 1)).factorial : ℝ) =
            (r ^ (N + k) / ((N + k).factorial : ℝ)) * (r / ((N + k + 1 : ℕ) : ℝ)) := by
          rw [show N + (k + 1) = (N + k) + 1 by omega, pow_succ, hfac]
          ring
        rw [heq, pow_succ]
        calc
          (r ^ (N + k) / ((N + k).factorial : ℝ)) * (r / ((N + k + 1 : ℕ) : ℝ))
            ≤ ((r ^ N / (N.factorial : ℝ)) * (1 / 2 : ℝ) ^ k) * (1 / 2) :=
              mul_le_mul ih hstep (by positivity) (by positivity)
          _ = (r ^ N / (N.factorial : ℝ)) * ((1 / 2 : ℝ) ^ k * (1 / 2)) := by ring
  have hgeom : Summable (fun k : ℕ => (r ^ N / (N.factorial : ℝ)) * (1 / 2 : ℝ) ^ k) :=
    (summable_geometric_of_lt_one (by norm_num) (by norm_num)).mul_left _
  exact Summable.of_nonneg_of_le (fun k => by positivity)
    (fun k => by simpa [Nat.add_comm] using hbound k) hgeom

lemma summable_cexp_re (z : C2) : Summable (fun n : ℕ => (z ^ n).re / (n.factorial : ℝ)) := by
  refine Summable.of_norm_bounded (summable_pow_div_fact (C2.norm_nonneg z)) fun n => ?_
  rw [Real.norm_eq_abs, abs_div, abs_of_pos (a := (n.factorial : ℝ)) (Nat.cast_pos.mpr (Nat.factorial_pos n))]
  exact div_le_div_of_nonneg_right (by simpa [C2.norm_pow] using C2.abs_re_le_norm (z ^ n))
    (Nat.cast_nonneg _)

lemma summable_cexp_im (z : C2) : Summable (fun n : ℕ => (z ^ n).im / (n.factorial : ℝ)) := by
  refine Summable.of_norm_bounded (summable_pow_div_fact (C2.norm_nonneg z)) fun n => ?_
  rw [Real.norm_eq_abs, abs_div, abs_of_pos (a := (n.factorial : ℝ)) (Nat.cast_pos.mpr (Nat.factorial_pos n))]
  exact div_le_div_of_nonneg_right (by simpa [C2.norm_pow] using C2.abs_im_le_norm (z ^ n))
    (Nat.cast_nonneg _)

/-- Self-contained complex exponential `cexp z = ∑' n, z^n / n!`. -/
noncomputable def cexp (z : C2) : C2 :=
  ⟨∑' n : ℕ, (z ^ n).re / (n.factorial : ℝ), ∑' n : ℕ, (z ^ n).im / (n.factorial : ℝ)⟩

/-- Self-contained real exponential `rexp x = ∑' n, x^n / n!`. -/
noncomputable def rexp (x : ℝ) : ℝ := ∑' n : ℕ, x ^ n / (n.factorial : ℝ)

lemma cexp_ofReal (x : ℝ) : cexp (C2.ofReal x) = C2.ofReal (rexp x) := by
  have hpow : ∀ n : ℕ, (C2.ofReal x) ^ n = C2.ofReal (x ^ n) := by
    intro n; induction n with
    | zero => ext <;> simp [C2.ofReal]
    | succ n ih => rw [pow_succ, pow_succ, ih, C2.ofReal_mul]
  ext
  · simp [cexp, rexp, hpow]
  · simp [cexp, hpow]

lemma cexp_zero : cexp 0 = 1 := by
  have h0 : ∀ n : ℕ, ((0 : C2) ^ n).re / (n.factorial : ℝ) = if n = 0 then 1 else 0 := by
    intro n; cases n <;> simp
  have h1 : ∀ n : ℕ, ((0 : C2) ^ n).im / (n.factorial : ℝ) = 0 := by
    intro n; cases n <;> simp
  ext
  · simp [cexp, h0]
  · simp [cexp, h1]

lemma rexp_zero : rexp 0 = 1 := by
  have h := congrArg C2.re cexp_zero
  rwa [show (0 : C2) = C2.ofReal 0 by ext <;> simp [C2.ofReal], cexp_ofReal] at h

lemma cexp_conj (z : C2) : (cexp z).conj = cexp z.conj := by
  ext
  · simp only [C2.conj_re, cexp, ← C2.conj_pow, C2.conj_re]
  · simp only [C2.conj_im, cexp, ← C2.conj_pow, C2.conj_im, neg_div, tsum_neg]

/-- Partial sum `S_N(z) = ∑_{n < N} (1/n!) • z^n`. -/
noncomputable def cexpPartial (z : C2) (N : ℕ) : C2 :=
  ∑ n ∈ Finset.range N, ((1 / (n.factorial : ℝ)) • (z ^ n))

lemma tendsto_cexpPartial_re (z : C2) :
    Tendsto (fun N => (cexpPartial z N).re) atTop (nhds (cexp z).re) := by
  have hre : ∀ N : ℕ, (cexpPartial z N).re =
      ∑ n ∈ Finset.range N, (z ^ n).re / (n.factorial : ℝ) := by
    intro N
    simp only [cexpPartial, C2.sum_re, C2.smul_re]
    refine Finset.sum_congr rfl fun n _ => by ring
  simp_rw [hre]
  exact (summable_cexp_re z).hasSum.tendsto_sum_nat

lemma tendsto_cexpPartial_im (z : C2) :
    Tendsto (fun N => (cexpPartial z N).im) atTop (nhds (cexp z).im) := by
  have him : ∀ N : ℕ, (cexpPartial z N).im =
      ∑ n ∈ Finset.range N, (z ^ n).im / (n.factorial : ℝ) := by
    intro N
    simp only [cexpPartial, C2.sum_im, C2.smul_im]
    refine Finset.sum_congr rfl fun n _ => by ring
  simp_rw [him]
  exact (summable_cexp_im z).hasSum.tendsto_sum_nat

/-- Binomial expansion `(z + w)^n / n! = ∑_{k ≤ n} (z^k / k!) * (w^(n-k) / (n-k)!)`. -/
lemma cexp_binom (z w : C2) (n : ℕ) :
    (1 / (n.factorial : ℝ)) • ((z + w) ^ n) =
      ∑ k ∈ Finset.range (n + 1),
        ((1 / (k.factorial : ℝ)) • z ^ k) * ((1 / ((n - k).factorial : ℝ)) • w ^ (n - k)) := by
  rw [add_pow, Finset.smul_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  have hkn : k ≤ n := Nat.le_of_lt_succ (Finset.mem_range.mp hk)
  rw [C2.smul_mul_assoc, C2.mul_smul_comm, smul_smul]
  have hchoose : ((n.choose k : ℕ) : ℝ) * (k.factorial : ℝ) * ((n - k).factorial : ℝ) =
      (n.factorial : ℝ) := by
    exact_mod_cast Nat.choose_mul_factorial_mul_factorial hkn
  have hfk : (k.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero k)
  have hfnk : ((n - k).factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero (n - k))
  have hfn : (n.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero n)
  have hcoeff : (1 / (n.factorial : ℝ)) * (n.choose k : ℝ) =
      1 / (k.factorial : ℝ) * (1 / ((n - k).factorial : ℝ)) := by
    field_simp [hfk, hfnk, hfn]
    linarith
  have hnat : (z ^ k * w ^ (n - k) * (n.choose k : C2)) =
      ((n.choose k : ℕ) : ℝ) • (z ^ k * w ^ (n - k)) := by
    have hnat_c : ∀ m : ℕ, (m : C2) = (m : ℝ) • (1 : C2) := by
      intro m; induction m with
      | zero => ext <;> simp
      | succ m ih =>
          rw [Nat.cast_succ, Nat.cast_succ, ih, add_smul, one_smul]
    rw [hnat_c, C2.mul_smul_comm, mul_one]
  rw [hnat, smul_smul, hcoeff]

/-- Cauchy product identity `cexp (z + w) = cexp z * cexp w` via partial sums. -/
theorem cexp_add (z w : C2) : cexp (z + w) = cexp z * cexp w := by
  have hdiff_norm : ∀ N : ℕ,
      (cexpPartial z N * cexpPartial w N - cexpPartial (z + w) N).norm ≤
        ∑ n ∈ Finset.Ico N (2 * N), (z.norm + w.norm) ^ n / (n.factorial : ℝ) := by
    intro N
    -- Rewrite `cexpPartial (z + w) N` as sum over `{(a, b) | a + b < N}`
    let S := (Finset.range N ×ˢ Finset.range N)
    let Slt := S.filter (fun p : ℕ × ℕ => p.1 + p.2 < N)
    let Sge := S.filter (fun p : ℕ × ℕ => N ≤ p.1 + p.2)
    let term : ℕ × ℕ → C2 := fun p =>
      ((1 / (p.1.factorial : ℝ)) • z ^ p.1) * ((1 / (p.2.factorial : ℝ)) • w ^ p.2)
    have hprod_eq : cexpPartial z N * cexpPartial w N = ∑ p ∈ S, term p := by
      unfold cexpPartial S term
      rw [Finset.sum_product, Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ _
    have hsum_eq : cexpPartial (z + w) N = ∑ p ∈ Slt, term p := by
      unfold cexpPartial
      simp_rw [cexp_binom]
      rw [Finset.sum_sigma']
      refine Finset.sum_bij (fun (p : Σ _ : ℕ, ℕ) _ => (p.2, p.1 - p.2)) ?_ ?_ ?_ ?_
      · intro p hp
        dsimp only
        rcases Finset.mem_sigma.mp hp with ⟨h1, h2⟩
        have hp1 : p.1 < N := Finset.mem_range.mp h1
        have hp2 : p.2 ≤ p.1 := Nat.le_of_lt_succ (Finset.mem_range.mp h2)
        refine Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨Finset.mem_range.mpr (by omega),
          Finset.mem_range.mpr (by omega)⟩, by omega⟩
      · intro p₁ hp₁ p₂ hp₂ h
        dsimp only at h
        have h1 : p₁.2 ≤ p₁.1 := Nat.le_of_lt_succ (Finset.mem_range.mp (Finset.mem_sigma.mp hp₁).2)
        have h2 : p₂.2 ≤ p₂.1 := Nat.le_of_lt_succ (Finset.mem_range.mp (Finset.mem_sigma.mp hp₂).2)
        have hfst : p₁.2 = p₂.2 := congrArg Prod.fst h
        have hsnd : p₁.1 - p₁.2 = p₂.1 - p₂.2 := congrArg Prod.snd h
        have heq1 : p₁.1 = p₂.1 := by omega
        cases p₁; cases p₂; simp only at heq1 hfst; subst heq1; subst hfst; rfl
      · intro q hq
        rcases Finset.mem_filter.mp hq with ⟨_, hlt⟩
        refine ⟨⟨q.1 + q.2, q.1⟩, Finset.mem_sigma.mpr ⟨Finset.mem_range.mpr hlt,
          Finset.mem_range.mpr (by dsimp only; omega)⟩, by simp⟩
      · intro p _; rfl
    have hsplit : ∑ p ∈ S, term p = (∑ p ∈ Slt, term p) + ∑ p ∈ Sge, term p := by
      have hdisj : Disjoint Slt Sge := Finset.disjoint_filter.mpr fun p _ h1 h2 => by omega
      have hunion : Slt ∪ Sge = S := by
        ext p; simp only [Slt, Sge, Finset.mem_union, Finset.mem_filter]
        constructor
        · rintro (⟨h, _⟩ | ⟨h, _⟩) <;> exact h
        · intro h; by_cases hlt : p.1 + p.2 < N
          · exact Or.inl ⟨h, hlt⟩
          · exact Or.inr ⟨h, not_lt.mp hlt⟩
      rw [← hunion, Finset.sum_union hdisj]
    have hdiff_eq : cexpPartial z N * cexpPartial w N - cexpPartial (z + w) N = ∑ p ∈ Sge, term p := by
      rw [hprod_eq, hsum_eq, hsplit]; abel
    rw [hdiff_eq]
    have hnorm_sum : (∑ p ∈ Sge, term p).norm ≤
        ∑ p ∈ Sge, (z.norm ^ p.1 / (p.1.factorial : ℝ)) * (w.norm ^ p.2 / (p.2.factorial : ℝ)) := by
      refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun p _ => ?_)
      simp only [term, C2.norm_mul, C2.norm_smul, C2.norm_pow,
        abs_of_pos (show (0 : ℝ) < 1 / (p.1.factorial : ℝ) by positivity),
        abs_of_pos (show (0 : ℝ) < 1 / (p.2.factorial : ℝ) by positivity)]
      ring_nf; rfl
    -- Bound by `∑ n ∈ Ico N (2 * N), (‖z‖ + ‖w‖)^n / n!`
    have hreal_binom : ∀ n : ℕ,
        (z.norm + w.norm) ^ n / (n.factorial : ℝ) =
          ∑ k ∈ Finset.range (n + 1),
            (z.norm ^ k / (k.factorial : ℝ)) * (w.norm ^ (n - k) / ((n - k).factorial : ℝ)) := by
      intro n
      have hcb := congrArg C2.re (cexp_binom (C2.ofReal z.norm) (C2.ofReal w.norm) n)
      have hpow : ∀ (x : ℝ) (m : ℕ), (C2.ofReal x) ^ m = C2.ofReal (x ^ m) := by
        intro x m; induction m with
        | zero => ext <;> simp [C2.ofReal]
        | succ m ih => rw [pow_succ, pow_succ, ih, C2.ofReal_mul]
      rw [← C2.ofReal_add, hpow, C2.smul_re, C2.ofReal_re, C2.sum_re] at hcb
      rw [show (z.norm + w.norm) ^ n / (n.factorial : ℝ) = 1 / (n.factorial : ℝ) * (z.norm + w.norm) ^ n by ring,
        hcb]
      refine Finset.sum_congr rfl fun k _ => ?_
      simp [hpow]; ring
    simp_rw [hreal_binom]
    rw [Finset.sum_sigma']
    refine le_trans hnorm_sum ?_
    have hsub_inj : ∑ p ∈ Sge,
          (z.norm ^ p.1 / (p.1.factorial : ℝ)) * (w.norm ^ p.2 / (p.2.factorial : ℝ)) ≤
        ∑ q ∈ (Finset.Ico N (2 * N)).sigma (fun n => Finset.range (n + 1)),
          (z.norm ^ q.2 / (q.2.factorial : ℝ)) * (w.norm ^ (q.1 - q.2) / ((q.1 - q.2).factorial : ℝ)) := by
      let f : ℕ × ℕ → Σ _ : ℕ, ℕ := fun p => ⟨p.1 + p.2, p.1⟩
      have hmaps : ∀ p ∈ Sge, f p ∈ (Finset.Ico N (2 * N)).sigma (fun n => Finset.range (n + 1)) := by
        intro p hp
        rcases Finset.mem_filter.mp hp with ⟨hprod, hge⟩
        rcases Finset.mem_product.mp hprod with ⟨h1, h2⟩
        have hp1 : p.1 < N := Finset.mem_range.mp h1
        have hp2 : p.2 < N := Finset.mem_range.mp h2
        exact Finset.mem_sigma.mpr ⟨Finset.mem_Ico.mpr ⟨hge, by dsimp only [f]; omega⟩,
          Finset.mem_range.mpr (by dsimp only [f]; omega)⟩
      have hinj : ∀ p₁ ∈ Sge, ∀ p₂ ∈ Sge, f p₁ = f p₂ → p₁ = p₂ := by
        intro p₁ _ p₂ _ h
        have hpair : p₁.1 + p₁.2 = p₂.1 + p₂.2 ∧ p₁.1 = p₂.1 := by simpa [f] using h
        ext <;> omega
      have himg : ∑ p ∈ Sge,
            (z.norm ^ p.1 / (p.1.factorial : ℝ)) * (w.norm ^ p.2 / (p.2.factorial : ℝ)) =
          ∑ q ∈ Sge.image f,
            (z.norm ^ q.2 / (q.2.factorial : ℝ)) * (w.norm ^ (q.1 - q.2) / ((q.1 - q.2).factorial : ℝ)) := by
        rw [Finset.sum_image hinj]
        refine Finset.sum_congr rfl fun p _ => by simp [f]
      rw [himg]
      refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.image_subset_iff.mpr hmaps) ?_
      intro q _ _
      exact mul_nonneg (div_nonneg (pow_nonneg (C2.norm_nonneg z) _) (Nat.cast_nonneg _))
        (div_nonneg (pow_nonneg (C2.norm_nonneg w) _) (Nat.cast_nonneg _))
    exact hsub_inj
  -- Send `N → ∞`: tail `∑ n ∈ Ico N (2*N) → 0`
  have htail_zero : Tendsto (fun N : ℕ =>
      ∑ n ∈ Finset.Ico N (2 * N), (z.norm + w.norm) ^ n / (n.factorial : ℝ)) atTop (nhds 0) := by
    have hs := (summable_pow_div_fact (add_nonneg (C2.norm_nonneg z) (C2.norm_nonneg w))).hasSum.tendsto_sum_nat
    have hs2 : Tendsto (fun N : ℕ =>
        ∑ n ∈ Finset.range (2 * N), (z.norm + w.norm) ^ n / (n.factorial : ℝ)) atTop
        (nhds (∑' n : ℕ, (z.norm + w.norm) ^ n / (n.factorial : ℝ))) :=
      hs.comp (tendsto_atTop_atTop.mpr fun b => ⟨b, fun n hn => by omega⟩)
    have hdiff := hs2.sub hs
    simp only [sub_self] at hdiff
    refine hdiff.congr fun N => ?_
    have hsplit := Finset.sum_range_add_sum_Ico
      (fun n => (z.norm + w.norm) ^ n / (n.factorial : ℝ)) (show N ≤ 2 * N by omega)
    linarith
  have hre_diff : Tendsto (fun N => (cexpPartial z N * cexpPartial w N - cexpPartial (z + w) N).re)
      atTop (nhds 0) := by
    refine squeeze_zero_norm (fun N => ?_) htail_zero
    rw [Real.norm_eq_abs]
    exact le_trans (C2.abs_re_le_norm _) (hdiff_norm N)
  have him_diff : Tendsto (fun N => (cexpPartial z N * cexpPartial w N - cexpPartial (z + w) N).im)
      atTop (nhds 0) := by
    refine squeeze_zero_norm (fun N => ?_) htail_zero
    rw [Real.norm_eq_abs]
    exact le_trans (C2.abs_im_le_norm _) (hdiff_norm N)
  have hre_lim : Tendsto (fun N => (cexpPartial z N * cexpPartial w N - cexpPartial (z + w) N).re)
      atTop (nhds ((cexp z * cexp w).re - (cexp (z + w)).re)) := by
    simp only [C2.sub_re, C2.mul_re]
    exact (((tendsto_cexpPartial_re z).mul (tendsto_cexpPartial_re w)).sub
      ((tendsto_cexpPartial_im z).mul (tendsto_cexpPartial_im w))).sub (tendsto_cexpPartial_re (z + w))
  have him_lim : Tendsto (fun N => (cexpPartial z N * cexpPartial w N - cexpPartial (z + w) N).im)
      atTop (nhds ((cexp z * cexp w).im - (cexp (z + w)).im)) := by
    simp only [C2.sub_im, C2.mul_im]
    exact (((tendsto_cexpPartial_re z).mul (tendsto_cexpPartial_im w)).add
      ((tendsto_cexpPartial_im z).mul (tendsto_cexpPartial_re w))).sub (tendsto_cexpPartial_im (z + w))
  have hre_eq := tendsto_nhds_unique hre_lim hre_diff
  have him_eq := tendsto_nhds_unique him_lim him_diff
  ext <;> linarith

lemma rexp_add (x y : ℝ) : rexp (x + y) = rexp x * rexp y := by
  have h := congrArg C2.re (cexp_add (C2.ofReal x) (C2.ofReal y))
  rw [← C2.ofReal_add, cexp_ofReal, cexp_ofReal, cexp_ofReal, ← C2.ofReal_mul] at h
  simpa using h

lemma rexp_ge_one_add_of_nonneg {x : ℝ} (hx : 0 ≤ x) : 1 + x ≤ rexp x := by
  have hle := (summable_pow_div_fact hx).sum_le_tsum (Finset.range 2) (fun n _ => by positivity)
  simpa [rexp, Finset.sum_range_succ] using hle

lemma rexp_pos (x : ℝ) : 0 < rexp x := by
  by_cases hx : 0 ≤ x
  · linarith [rexp_ge_one_add_of_nonneg hx]
  · have hpos : 0 < rexp (-x) := by linarith [rexp_ge_one_add_of_nonneg (show 0 ≤ -x by linarith)]
    have hmul : rexp x * rexp (-x) = 1 := by rw [← rexp_add, add_neg_cancel, rexp_zero]
    nlinarith

lemma rexp_neg (x : ℝ) : rexp (-x) = (rexp x)⁻¹ :=
  eq_inv_of_mul_eq_one_left (by rw [← rexp_add, neg_add_cancel, rexp_zero])

lemma rexp_strictMono : StrictMono rexp := by
  intro x y hxy
  have h1 : 1 + (y - x) ≤ rexp (y - x) := rexp_ge_one_add_of_nonneg (by linarith)
  have h2 : rexp y = rexp x * rexp (y - x) := by rw [← rexp_add, add_sub_cancel]
  have hx : 0 < rexp x := rexp_pos x
  nlinarith

lemma rexp_ge_one_add (x : ℝ) : 1 + x ≤ rexp x := by
  by_cases hx0 : 0 ≤ x
  · exact rexp_ge_one_add_of_nonneg hx0
  · by_cases hx1 : x ≤ -1
    · linarith [rexp_pos x]
    · -- `-1 < x < 0`: let `t = -x ∈ (0, 1)`, show `(1 - t) * rexp t ≤ 1` via telescoping
      let t : ℝ := -x
      have ht0 : 0 < t := by linarith
      have ht1 : t < 1 := by linarith
      have hpart : ∀ N : ℕ, 2 ≤ N → (1 - t) * ∑ n ∈ Finset.range N, t ^ n / (n.factorial : ℝ) ≤ 1 := by
        intro N hN
        have hstep : (1 - t) * ∑ n ∈ Finset.range N, t ^ n / (n.factorial : ℝ) =
            1 - t ^ N / ((N - 1).factorial : ℝ) -
              ∑ n ∈ Finset.Ico 2 N, (((n : ℝ) - 1) / (n.factorial : ℝ)) * t ^ n := by
          induction N, hN using Nat.le_induction with
          | base => simp [Finset.sum_range_succ]; ring
          | succ m hm ih =>
              rw [Finset.sum_range_succ, mul_add, ih, Finset.sum_Ico_succ_top hm]
              have hm1 : 1 ≤ m := by omega
              have hfac : (m.factorial : ℝ) = (m : ℝ) * ((m - 1).factorial : ℝ) := by
                have hmeq : m = (m - 1) + 1 := (Nat.sub_add_cancel hm1).symm
                conv_lhs => rw [hmeq, Nat.factorial_succ]
                rw [Nat.cast_mul, ← hmeq]
              have hfm : (m.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero m)
              have hfm1 : ((m - 1).factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero (m - 1))
              rw [Nat.add_sub_cancel, pow_succ, hfac]
              field_simp [hfm1, show (m : ℝ) ≠ 0 by positivity]
              ring
        rw [hstep]
        have h1 : 0 ≤ t ^ N / ((N - 1).factorial : ℝ) := by positivity
        have h2 : 0 ≤ ∑ n ∈ Finset.Ico 2 N, (((n : ℝ) - 1) / (n.factorial : ℝ)) * t ^ n := by
          refine Finset.sum_nonneg fun n hn => ?_
          have hn2 : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast (Finset.mem_Ico.mp hn).1
          exact mul_nonneg (div_nonneg (by linarith) (Nat.cast_nonneg _)) (pow_nonneg ht0.le n)
        linarith
      have hlim : Tendsto (fun N => (1 - t) * ∑ n ∈ Finset.range N, t ^ n / (n.factorial : ℝ))
          atTop (nhds ((1 - t) * rexp t)) :=
        ((summable_pow_div_fact ht0.le).hasSum.tendsto_sum_nat).const_mul (1 - t)
      have hle1 : (1 - t) * rexp t ≤ 1 :=
        le_of_tendsto hlim (Filter.eventually_atTop.mpr ⟨2, hpart⟩)
      have hmul : rexp x * rexp t = 1 := by rw [← rexp_add]; simp [t, rexp_zero]
      have hpt : 0 < rexp t := rexp_pos t
      nlinarith [show 1 - t = 1 + x by dsimp only [t]; ring]

lemma cNorm_cexp (z : C2) : (cexp z).norm = rexp z.re := by
  have hz : z = C2.ofReal z.re + ⟨0, z.im⟩ := by ext <;> simp [C2.ofReal]
  have him_norm : (cexp ⟨0, z.im⟩).norm = 1 := by
    have hconj : (⟨0, z.im⟩ : C2).conj = ⟨0, -z.im⟩ := by ext <;> simp
    have hsq : (cexp ⟨0, z.im⟩).normSq = 1 := by
      rw [← C2.mul_conj_re, cexp_conj, hconj, ← cexp_add]
      have h0 : (⟨0, z.im⟩ : C2) + ⟨0, -z.im⟩ = 0 := by ext <;> simp
      rw [h0, cexp_zero]; rfl
    simp [C2.norm, hsq]
  conv_lhs => rw [hz, cexp_add, cexp_ofReal, C2.norm_mul, C2.norm_ofReal, him_norm, mul_one,
    abs_of_pos (rexp_pos z.re)]

/-- Tail bound `‖cexp w - 1‖ ≤ ‖w‖ * rexp 1` for `‖w‖ ≤ 1`. -/
lemma cNorm_cexp_sub_one_le {w : C2} (hw : w.norm ≤ 1) :
    (cexp w - 1).norm ≤ w.norm * rexp 1 := by
  have hpart : ∀ N : ℕ, 1 ≤ N → (cexpPartial w N - 1).norm ≤ w.norm * rexp 1 := by
    intro N hN
    have h1 : cexpPartial w N - 1 = ∑ n ∈ Finset.Ico 1 N, (1 / (n.factorial : ℝ)) • (w ^ n) := by
      unfold cexpPartial
      have hsplit := Finset.sum_range_add_sum_Ico (fun n => (1 / (n.factorial : ℝ)) • (w ^ n)) hN
      simp only [Finset.sum_range_one, Nat.factorial_zero, Nat.cast_one, div_one, pow_zero,
        one_smul] at hsplit
      rw [← hsplit]; abel
    rw [h1]
    have h2 : (∑ n ∈ Finset.Ico 1 N, (1 / (n.factorial : ℝ)) • (w ^ n)).norm ≤
        ∑ n ∈ Finset.Ico 1 N, w.norm ^ n / (n.factorial : ℝ) := by
      refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun n _ => ?_)
      rw [C2.norm_smul, C2.norm_pow, abs_of_pos (by positivity : (0 : ℝ) < 1 / (n.factorial : ℝ))]
      ring_nf; rfl
    have h3 : ∑ n ∈ Finset.Ico 1 N, w.norm ^ n / (n.factorial : ℝ) ≤
        w.norm * ∑ n ∈ Finset.Ico 1 N, (1 : ℝ) ^ n / (n.factorial : ℝ) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun n hn => ?_
      have hn1 : 1 ≤ n := (Finset.mem_Ico.mp hn).1
      have hpow : w.norm ^ n ≤ w.norm := by
        have hneq : n = (n - 1) + 1 := (Nat.sub_add_cancel hn1).symm
        conv_lhs => rw [hneq, pow_succ']
        calc w.norm * w.norm ^ (n - 1) ≤ w.norm * 1 :=
              mul_le_mul_of_nonneg_left (pow_le_one₀ (C2.norm_nonneg w) hw) (C2.norm_nonneg w)
          _ = w.norm := mul_one _
      have hdiv := div_le_div_of_nonneg_right hpow (Nat.cast_nonneg n.factorial)
      simpa [mul_div_assoc] using hdiv
    have h4 : ∑ n ∈ Finset.Ico 1 N, (1 : ℝ) ^ n / (n.factorial : ℝ) ≤ rexp 1 :=
      (summable_pow_div_fact zero_le_one).sum_le_tsum (Finset.Ico 1 N) (fun n _ => by positivity)
    exact le_trans h2 (le_trans h3 (mul_le_mul_of_nonneg_left h4 (C2.norm_nonneg w)))
  -- Pass `N → ∞`
  have hlim : Tendsto (fun N => (cexpPartial w N - 1).norm) atTop (nhds (cexp w - 1).norm) := by
    unfold C2.norm C2.normSq
    refine Real.continuous_sqrt.continuousAt.tendsto.comp ?_
    simp only [C2.sub_re, C2.sub_im, C2.one_re, C2.one_im, sub_zero]
    exact (((tendsto_cexpPartial_re w).sub tendsto_const_nhds).pow 2).add
      ((tendsto_cexpPartial_im w).pow 2)
  exact le_of_tendsto hlim (Filter.eventually_atTop.mpr ⟨1, hpart⟩)

/-- Cubic Taylor bound: `‖cexp w - (1 + w + (1/2) w²)‖ ≤ ‖w‖³` for `‖w‖ ≤ 1/2`. -/
lemma cNorm_cexp_sub_quad_le {w : C2} (hw : w.norm ≤ 1 / 2) :
    (cexp w - (1 + w + (1 / 2 : ℝ) • (w * w))).norm ≤ w.norm ^ 3 := by
  have hpart : ∀ N : ℕ, 3 ≤ N →
      (cexpPartial w N - (1 + w + (1 / 2 : ℝ) • (w * w))).norm ≤ w.norm ^ 3 := by
    intro N hN
    have h1 : cexpPartial w N - (1 + w + (1 / 2 : ℝ) • (w * w)) =
        ∑ n ∈ Finset.Ico 3 N, (1 / (n.factorial : ℝ)) • (w ^ n) := by
      unfold cexpPartial
      have hsplit := Finset.sum_range_add_sum_Ico (fun n => (1 / (n.factorial : ℝ)) • (w ^ n)) hN
      have hr3 : ∑ n ∈ Finset.range 3, (1 / (n.factorial : ℝ)) • (w ^ n) =
          1 + w + (1 / 2 : ℝ) • (w * w) := by
        simp [Finset.sum_range_succ, Nat.factorial, pow_two]
      rw [hr3] at hsplit
      rw [← hsplit]; abel
    rw [h1]
    have h2 : (∑ n ∈ Finset.Ico 3 N, (1 / (n.factorial : ℝ)) • (w ^ n)).norm ≤
        ∑ n ∈ Finset.Ico 3 N, w.norm ^ n / (n.factorial : ℝ) := by
      refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun n _ => ?_)
      rw [C2.norm_smul, C2.norm_pow, abs_of_pos (by positivity : (0 : ℝ) < 1 / (n.factorial : ℝ))]
      ring_nf; rfl
    have hgeom : ∑ k ∈ Finset.range (N - 3), (1 / 2 : ℝ) ^ k ≤ 2 := by
      have h := one_sub_mul_geom_sum (1 / 2 : ℝ) (N - 3)
      have hnn : 0 ≤ (1 / 2 : ℝ) ^ (N - 3) := by positivity
      linarith
    have hfac6 : ∑ n ∈ Finset.Ico 3 N, w.norm ^ n / (n.factorial : ℝ) ≤
        (w.norm ^ 3 / 6) * ∑ k ∈ Finset.range (N - 3), (1 / 2 : ℝ) ^ k := by
      have hshift : ∑ n ∈ Finset.Ico 3 N, w.norm ^ n / (n.factorial : ℝ) =
          ∑ k ∈ Finset.range (N - 3), w.norm ^ (k + 3) / ((k + 3).factorial : ℝ) := by
        refine Finset.sum_bij (fun n _ => n - 3) ?_ ?_ ?_ ?_
        · intro n hn; dsimp only; exact Finset.mem_range.mpr (by have := Finset.mem_Ico.mp hn; omega)
        · intro n₁ hn₁ n₂ hn₂ h
          dsimp only at h
          have h1 := Finset.mem_Ico.mp hn₁; have h2 := Finset.mem_Ico.mp hn₂; omega
        · intro k hk
          refine ⟨k + 3, Finset.mem_Ico.mpr ⟨by omega, by have := Finset.mem_range.mp hk; omega⟩, ?_⟩
          dsimp only; omega
        · intro n hn
          dsimp only
          have h1 := Finset.mem_Ico.mp hn
          rw [Nat.sub_add_cancel h1.1]
      rw [hshift, Finset.mul_sum]
      refine Finset.sum_le_sum fun k _ => ?_
      have hfac6_le : (6 : ℝ) ≤ ((k + 3).factorial : ℝ) := by
        have hnat : 6 ≤ (k + 3).factorial := by
          have := Nat.factorial_le (show 3 ≤ k + 3 by omega)
          simpa [Nat.factorial] using this
        exact_mod_cast hnat
      have hpow : w.norm ^ (k + 3) ≤ w.norm ^ 3 * (1 / 2 : ℝ) ^ k := by
        rw [pow_add, mul_comm (w.norm ^ k)]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (C2.norm_nonneg w) hw k)
          (pow_nonneg (C2.norm_nonneg w) 3)
      calc
        w.norm ^ (k + 3) / ((k + 3).factorial : ℝ)
          ≤ w.norm ^ (k + 3) / 6 := div_le_div_of_nonneg_left (pow_nonneg (C2.norm_nonneg w) _) (by norm_num) hfac6_le
        _ ≤ (w.norm ^ 3 * (1 / 2 : ℝ) ^ k) / 6 := div_le_div_of_nonneg_right hpow (by norm_num)
        _ = w.norm ^ 3 / 6 * (1 / 2 : ℝ) ^ k := by ring
    have hfinal : (w.norm ^ 3 / 6) * ∑ k ∈ Finset.range (N - 3), (1 / 2 : ℝ) ^ k ≤ w.norm ^ 3 := by
      have h1 := mul_le_mul_of_nonneg_left hgeom
        (div_nonneg (pow_nonneg (C2.norm_nonneg w) 3) (by norm_num : (0 : ℝ) ≤ 6))
      linarith [pow_nonneg (C2.norm_nonneg w) 3]
    exact le_trans h2 (le_trans hfac6 hfinal)
  have hlim : Tendsto (fun N => (cexpPartial w N - (1 + w + (1 / 2 : ℝ) • (w * w))).norm)
      atTop (nhds (cexp w - (1 + w + (1 / 2 : ℝ) • (w * w))).norm) := by
    unfold C2.norm C2.normSq
    refine Real.continuous_sqrt.continuousAt.tendsto.comp ?_
    simp only [C2.sub_re, C2.sub_im]
    exact (((tendsto_cexpPartial_re w).sub tendsto_const_nhds).pow 2).add
      (((tendsto_cexpPartial_im w).sub tendsto_const_nhds).pow 2)
  exact le_of_tendsto hlim (Filter.eventually_atTop.mpr ⟨3, hpart⟩)

lemma continuous_rexp : Continuous rexp := by
  rw [Metric.continuous_iff]
  intro x ε hε
  let δ : ℝ := min 1 (ε / (2 * rexp x * rexp 1))
  have hδ : 0 < δ := lt_min zero_lt_one (div_pos hε (by positivity [rexp_pos x, rexp_pos 1]))
  refine ⟨δ, hδ, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  have hdiff : rexp y - rexp x = rexp x * (rexp (y - x) - 1) := by
    rw [mul_sub, mul_one, ← rexp_add, add_sub_cancel]
  rw [hdiff, abs_mul, abs_of_pos (rexp_pos x)]
  have hnorm_le : (C2.ofReal (y - x)).norm ≤ 1 := by
    rw [C2.norm_ofReal]; exact le_trans hy.le (min_le_left _ _)
  have hbound := cNorm_cexp_sub_one_le hnorm_le
  rw [cexp_ofReal, C2.norm_ofReal] at hbound
  have hsub : (C2.ofReal (rexp (y - x)) - 1).norm = |rexp (y - x) - 1| := by
    have : C2.ofReal (rexp (y - x)) - 1 = C2.ofReal (rexp (y - x) - 1) := by ext <;> simp [C2.ofReal]
    rw [this, C2.norm_ofReal]
  rw [hsub] at hbound
  have hlt : |y - x| < ε / (2 * rexp x * rexp 1) := lt_of_lt_of_le hy (min_le_right _ _)
  have hmul : rexp x * |rexp (y - x) - 1| ≤ rexp x * (|y - x| * rexp 1) :=
    mul_le_mul_of_nonneg_left hbound (rexp_pos x).le
  have hlt2 : rexp x * (|y - x| * rexp 1) < ε / 2 := by
    have hpos : 0 < rexp x * rexp 1 := mul_pos (rexp_pos x) (rexp_pos 1)
    have h1 : |y - x| * (2 * rexp x * rexp 1) < ε := (lt_div_iff₀ (by linarith)).mp hlt
    linarith
  linarith

lemma continuous_cexp_re : Continuous (fun p : ℝ × ℝ => (cexp ⟨p.1, p.2⟩).re) := by
  rw [Metric.continuous_iff]
  intro p ε hε
  let M : ℝ := rexp p.1 * rexp 1
  have hM : 0 < M := mul_pos (rexp_pos p.1) (rexp_pos 1)
  let δ : ℝ := min (1 / 2) (ε / (4 * M))
  have hδ : 0 < δ := lt_min (by norm_num) (by positivity)
  refine ⟨δ, hδ, fun q hq => ?_⟩
  rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq] at hq
  let u : C2 := ⟨q.1 - p.1, q.2 - p.2⟩
  have hu_le : u.norm ≤ |q.1 - p.1| + |q.2 - p.2| := C2.norm_le_abs_re_add_abs_im u
  have hu_lt : u.norm < 2 * δ := by linarith [hq.1, hq.2]
  have hu1 : u.norm ≤ 1 := by linarith [min_le_left (1 / 2) (ε / (4 * M))]
  have hdiff : cexp ⟨q.1, q.2⟩ - cexp ⟨p.1, p.2⟩ = cexp ⟨p.1, p.2⟩ * (cexp u - 1) := by
    have hq_eq : (⟨q.1, q.2⟩ : C2) = ⟨p.1, p.2⟩ + u := by ext <;> simp [u]
    rw [hq_eq, cexp_add]; ring
  rw [Real.dist_eq, ← C2.sub_re]
  calc
    |(cexp ⟨q.1, q.2⟩ - cexp ⟨p.1, p.2⟩).re|
      ≤ (cexp ⟨q.1, q.2⟩ - cexp ⟨p.1, p.2⟩).norm := C2.abs_re_le_norm _
    _ = (cexp ⟨p.1, p.2⟩).norm * (cexp u - 1).norm := by rw [hdiff, C2.norm_mul]
    _ ≤ rexp p.1 * (u.norm * rexp 1) := by
        rw [cNorm_cexp]; exact mul_le_mul_of_nonneg_left (cNorm_cexp_sub_one_le hu1) (rexp_pos p.1).le
    _ = M * u.norm := by simp [M]; ring
    _ < M * (2 * δ) := mul_lt_mul_of_pos_left hu_lt hM
    _ ≤ M * (2 * (ε / (4 * M))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (min_le_right _ _) zero_le_two) hM.le
    _ = ε / 2 := by field_simp [hM.ne']; ring
    _ < ε := by linarith

lemma continuous_cexp_im : Continuous (fun p : ℝ × ℝ => (cexp ⟨p.1, p.2⟩).im) := by
  rw [Metric.continuous_iff]
  intro p ε hε
  let M : ℝ := rexp p.1 * rexp 1
  have hM : 0 < M := mul_pos (rexp_pos p.1) (rexp_pos 1)
  let δ : ℝ := min (1 / 2) (ε / (4 * M))
  have hδ : 0 < δ := lt_min (by norm_num) (by positivity)
  refine ⟨δ, hδ, fun q hq => ?_⟩
  rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq] at hq
  let u : C2 := ⟨q.1 - p.1, q.2 - p.2⟩
  have hu_le : u.norm ≤ |q.1 - p.1| + |q.2 - p.2| := C2.norm_le_abs_re_add_abs_im u
  have hu_lt : u.norm < 2 * δ := by linarith [hq.1, hq.2]
  have hu1 : u.norm ≤ 1 := by linarith [min_le_left (1 / 2) (ε / (4 * M))]
  have hdiff : cexp ⟨q.1, q.2⟩ - cexp ⟨p.1, p.2⟩ = cexp ⟨p.1, p.2⟩ * (cexp u - 1) := by
    have hq_eq : (⟨q.1, q.2⟩ : C2) = ⟨p.1, p.2⟩ + u := by ext <;> simp [u]
    rw [hq_eq, cexp_add]; ring
  rw [Real.dist_eq, ← C2.sub_im]
  calc
    |(cexp ⟨q.1, q.2⟩ - cexp ⟨p.1, p.2⟩).im|
      ≤ (cexp ⟨q.1, q.2⟩ - cexp ⟨p.1, p.2⟩).norm := C2.abs_im_le_norm _
    _ = (cexp ⟨p.1, p.2⟩).norm * (cexp u - 1).norm := by rw [hdiff, C2.norm_mul]
    _ ≤ rexp p.1 * (u.norm * rexp 1) := by
        rw [cNorm_cexp]; exact mul_le_mul_of_nonneg_left (cNorm_cexp_sub_one_le hu1) (rexp_pos p.1).le
    _ = M * u.norm := by simp [M]; ring
    _ < M * (2 * δ) := mul_lt_mul_of_pos_left hu_lt hM
    _ ≤ M * (2 * (ε / (4 * M))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (min_le_right _ _) zero_le_two) hM.le
    _ = ε / 2 := by field_simp [hM.ne']; ring
    _ < ε := by linarith

/-- Existence of real logarithm via Intermediate Value Theorem for `rexp`. -/
lemma exists_rexp_eq {r : ℝ} (hr : 0 < r) : ∃ x : ℝ, rexp x = r := by
  let M : ℝ := max r r⁻¹
  have hM : 0 < M := lt_of_lt_of_le hr (le_max_left _ _)
  have hlo : rexp (-M) ≤ r := by
    rw [rexp_neg]
    have h1 : r⁻¹ ≤ rexp M := le_trans (le_max_right r r⁻¹)
      (by linarith [rexp_ge_one_add_of_nonneg hM.le])
    have hinv := inv_anti₀ (inv_pos.mpr hr) h1
    rwa [inv_inv] at hinv
  have hhi : r ≤ rexp M := le_trans (le_max_left r r⁻¹)
    (by linarith [rexp_ge_one_add_of_nonneg hM.le])
  have hivt := intermediate_value_Icc (show -M ≤ M by linarith) continuous_rexp.continuousOn
  rcases hivt ⟨hlo, hhi⟩ with ⟨x, _, hx⟩
  exact ⟨x, hx⟩

/-- Self-contained natural logarithm `rlog r` for `r > 0`. -/
noncomputable def rlog (r : ℝ) : ℝ :=
  if hr : 0 < r then Classical.choose (exists_rexp_eq hr) else 0

lemma rexp_rlog {r : ℝ} (hr : 0 < r) : rexp (rlog r) = r := by
  simp only [rlog, hr, ↓reduceDIte]
  exact Classical.choose_spec (exists_rexp_eq hr)

lemma rlog_rexp (x : ℝ) : rlog (rexp x) = x :=
  rexp_strictMono.injective (rexp_rlog (rexp_pos x))

lemma rlog_one : rlog 1 = 0 := by rw [← rexp_zero, rlog_rexp]

lemma rlog_mul {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : rlog (x * y) = rlog x + rlog y := by
  apply rexp_strictMono.injective
  rw [rexp_rlog (mul_pos hx hy), rexp_add, rexp_rlog hx, rexp_rlog hy]

lemma rlog_inv {x : ℝ} (hx : 0 < x) : rlog x⁻¹ = -rlog x := by
  apply rexp_strictMono.injective
  rw [rexp_rlog (inv_pos.mpr hx), rexp_neg, rexp_rlog hx]

lemma rlog_div {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : rlog (x / y) = rlog x - rlog y := by
  rw [div_eq_mul_inv, rlog_mul hx (inv_pos.mpr hy), rlog_inv hy, sub_eq_add_neg]

lemma rlog_le_sub_one {r : ℝ} (hr : 0 < r) : rlog r ≤ r - 1 := by
  have h := rexp_ge_one_add (rlog r)
  rw [rexp_rlog hr] at h
  linarith

lemma one_sub_inv_le_rlog {r : ℝ} (hr : 0 < r) : 1 - r⁻¹ ≤ rlog r := by
  have h := rlog_le_sub_one (inv_pos.mpr hr)
  rw [rlog_inv hr] at h
  linarith

/-- Self-contained real power `rpowa r y = rexp (y * rlog r)` for positive bases `r > 0`. -/
noncomputable def rpowa (r y : ℝ) : ℝ := rexp (y * rlog r)

/-- Self-contained complex power `cpowa r s = cexp (rlog r • s)` for positive bases `r > 0`. -/
noncomputable def cpowa (r : ℝ) (s : C2) : C2 := cexp (rlog r • s)

lemma rpowa_pos (r y : ℝ) : 0 < rpowa r y := rexp_pos _
lemma rpowa_one_exp {r : ℝ} (hr : 0 < r) : rpowa r 1 = r := by simp [rpowa, rexp_rlog hr]
lemma rpowa_zero_exp (r : ℝ) : rpowa r 0 = 1 := by simp [rpowa, rexp_zero]

lemma rpowa_add (r x y : ℝ) : rpowa r (x + y) = rpowa r x * rpowa r y := by
  unfold rpowa; rw [add_mul, rexp_add]

lemma rpowa_mul_base {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (p : ℝ) :
    rpowa (x * y) p = rpowa x p * rpowa y p := by
  unfold rpowa; rw [rlog_mul hx hy, mul_add, rexp_add]

lemma rpowa_mul_exp (r x y : ℝ) : rpowa (rpowa r x) y = rpowa r (x * y) := by
  unfold rpowa; rw [rlog_rexp]; congr 1; ring

lemma rpowa_le_rpowa {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) {p : ℝ} (hp : 0 ≤ p) :
    rpowa x p ≤ rpowa y p := by
  have hy : 0 < y := lt_of_lt_of_le hx hxy
  have hlog : rlog x ≤ rlog y := by
    by_contra hlt; push_neg at hlt
    have := rexp_strictMono hlt
    rw [rexp_rlog hx, rexp_rlog hy] at this
    linarith
  unfold rpowa
  exact rexp_strictMono.monotone (mul_le_mul_of_nonneg_left hlog hp)

lemma rpowa_half {r : ℝ} (hr : 0 < r) : rpowa r (1 / 2) = Real.sqrt r := by
  have hsq : (rpowa r (1 / 2)) ^ 2 = r := by
    rw [sq, ← rpowa_add, show (1 / 2 : ℝ) + 1 / 2 = 1 by norm_num, rpowa_one_exp hr]
  conv_rhs => rw [← hsq]
  rw [Real.sqrt_sq (rpowa_pos r _).le]

lemma cNorm_cpowa (r : ℝ) (s : C2) : (cpowa r s).norm = rpowa r s.re := by
  unfold cpowa rpowa
  rw [cNorm_cexp, C2.smul_re, mul_comm]

lemma cpowa_mul_base {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (s : C2) :
    cpowa (x * y) s = cpowa x s * cpowa y s := by
  unfold cpowa
  rw [rlog_mul hx hy, add_smul, cexp_add]

lemma cpowa_half {r : ℝ} (hr : 0 < r) : cpowa r ⟨1 / 2, 0⟩ = C2.ofReal (Real.sqrt r) := by
  unfold cpowa
  have hsmul : rlog r • (⟨1 / 2, 0⟩ : C2) = C2.ofReal ((1 / 2) * rlog r) := by
    ext <;> simp [C2.ofReal, mul_comm]
  rw [hsmul, cexp_ofReal]
  exact congrArg C2.ofReal (rpowa_half hr)

/-- Elementary 5-line telescoping step (ZERO calculus!):
for `n ≥ 2` and `σ > 0`, `n^(-1 - 2σ) ≤ ((n-1)^(-2σ) - n^(-2σ)) / (2σ)`. -/
lemma rpowa_step_le_diff {n : ℕ} (hn : 2 ≤ n) {σ : ℝ} (hσ : 0 < σ) :
    rpowa (n : ℝ) (-1 - 2 * σ) ≤
      (rpowa ((n - 1 : ℕ) : ℝ) (-2 * σ) - rpowa (n : ℝ) (-2 * σ)) / (2 * σ) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by positivity
  have hnm1_pos : (0 : ℝ) < ((n - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hcast : ((n - 1 : ℕ) : ℝ) = (n : ℝ) - 1 := by rw [Nat.cast_sub (by omega)]; simp
  have h1 : rlog (1 + 2 * σ / (n : ℝ)) ≤ 2 * σ / (n : ℝ) := by
    have := rlog_le_sub_one (show 0 < 1 + 2 * σ / (n : ℝ) by positivity)
    linarith
  have h2 : 1 / (n : ℝ) ≤ rlog ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) := by
    have h := one_sub_inv_le_rlog (div_pos hn_pos hnm1_pos)
    have hinv : 1 - ((n : ℝ) / ((n - 1 : ℕ) : ℝ))⁻¹ = 1 / (n : ℝ) := by
      rw [inv_div, hcast]; field_simp [hn_pos.ne']; ring
    linarith
  have h3 : rlog (1 + 2 * σ / (n : ℝ)) ≤ 2 * σ * rlog ((n : ℝ) / ((n - 1 : ℕ) : ℝ)) := by
    have hmul := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 2 * σ)
    have : 2 * σ * (1 / (n : ℝ)) = 2 * σ / (n : ℝ) := by ring
    linarith
  have hexp := rexp_strictMono.monotone h3
  rw [rexp_rlog (show 0 < 1 + 2 * σ / (n : ℝ) by positivity)] at hexp
  have hrhs_eq : rexp (2 * σ * rlog ((n : ℝ) / ((n - 1 : ℕ) : ℝ))) =
      rpowa ((n - 1 : ℕ) : ℝ) (-2 * σ) * rpowa (n : ℝ) (2 * σ) := by
    unfold rpowa
    rw [rlog_div hn_pos hnm1_pos, ← rexp_add]
    congr 1; ring
  rw [hrhs_eq] at hexp
  have hmul_neg := mul_le_mul_of_nonneg_right hexp (rpowa_pos (n : ℝ) (-2 * σ)).le
  have hcancel : rpowa (n : ℝ) (2 * σ) * rpowa (n : ℝ) (-2 * σ) = 1 := by
    rw [← rpowa_add, show 2 * σ + -2 * σ = 0 by ring, rpowa_zero_exp]
  have hprod : (1 + 2 * σ / (n : ℝ)) * rpowa (n : ℝ) (-2 * σ) ≤ rpowa ((n - 1 : ℕ) : ℝ) (-2 * σ) := by
    calc
      (1 + 2 * σ / (n : ℝ)) * rpowa (n : ℝ) (-2 * σ)
        ≤ rpowa ((n - 1 : ℕ) : ℝ) (-2 * σ) * rpowa (n : ℝ) (2 * σ) * rpowa (n : ℝ) (-2 * σ) := hmul_neg
      _ = rpowa ((n - 1 : ℕ) : ℝ) (-2 * σ) * (rpowa (n : ℝ) (2 * σ) * rpowa (n : ℝ) (-2 * σ)) := by ring
      _ = rpowa ((n - 1 : ℕ) : ℝ) (-2 * σ) := by rw [hcancel, mul_one]
  have hterm : rpowa (n : ℝ) (-1 - 2 * σ) = (1 / (n : ℝ)) * rpowa (n : ℝ) (-2 * σ) := by
    rw [show (-1 - 2 * σ : ℝ) = (-1 : ℝ) + (-2 * σ) by ring, rpowa_add]
    congr 1
    unfold rpowa
    rw [show (-1 : ℝ) * rlog (n : ℝ) = -rlog (n : ℝ) by ring, rexp_neg, rexp_rlog hn_pos, one_div]
  rw [hterm, le_div_iff₀ (by linarith : 0 < 2 * σ)]
  have hexpand : (1 + 2 * σ / (n : ℝ)) * rpowa (n : ℝ) (-2 * σ) =
      rpowa (n : ℝ) (-2 * σ) + 1 / (n : ℝ) * rpowa (n : ℝ) (-2 * σ) * (2 * σ) := by ring
  linarith

/-- Telescoping bound: `∑ n ∈ Ico (n₀ + 1) M, n^(-1 - 2σ) ≤ n₀^(-2σ) / (2σ)` for `n₀ ≥ 1`, `σ > 0`. -/
lemma sum_Ico_rpowa_le {n₀ : ℕ} (hn₀ : 1 ≤ n₀) {σ : ℝ} (hσ : 0 < σ) (M : ℕ) :
    ∑ n ∈ Finset.Ico (n₀ + 1) M, rpowa (n : ℝ) (-1 - 2 * σ) ≤
      rpowa (n₀ : ℝ) (-2 * σ) / (2 * σ) := by
  by_cases hM : M ≤ n₀ + 1
  · rw [Finset.Ico_eq_empty_of_le hM, Finset.sum_empty]
    exact div_nonneg (rpowa_pos _ _).le (by linarith)
  · push_neg at hM
    have htele : ∀ K : ℕ, n₀ + 1 ≤ K →
        ∑ n ∈ Finset.Ico (n₀ + 1) K, rpowa (n : ℝ) (-1 - 2 * σ) ≤
          (rpowa (n₀ : ℝ) (-2 * σ) - rpowa ((K - 1 : ℕ) : ℝ) (-2 * σ)) / (2 * σ) := by
      intro K hK
      induction K, hK using Nat.le_induction with
      | base => simp
      | succ m hm ih =>
          rw [Finset.sum_Ico_succ_top hm]
          have hstep := rpowa_step_le_diff (show 2 ≤ m by omega) hσ
          rw [Nat.add_sub_cancel]
          have hcomb :
              (rpowa (n₀ : ℝ) (-2 * σ) - rpowa ((m - 1 : ℕ) : ℝ) (-2 * σ)) / (2 * σ) +
              (rpowa ((m - 1 : ℕ) : ℝ) (-2 * σ) - rpowa (m : ℝ) (-2 * σ)) / (2 * σ) =
              (rpowa (n₀ : ℝ) (-2 * σ) - rpowa (m : ℝ) (-2 * σ)) / (2 * σ) := by ring
          linarith
    have h1 := htele M hM.le
    rw [sub_div] at h1
    have hnn : 0 ≤ rpowa ((M - 1 : ℕ) : ℝ) (-2 * σ) / (2 * σ) :=
      div_nonneg (rpowa_pos _ _).le (by linarith)
    linarith

/-- Convergence bound `∑ n ∈ Ico 1 M, n^(-3/2) ≤ 3`. -/
lemma sum_Ico_rpow_neg_three_halves_le (M : ℕ) :
    ∑ n ∈ Finset.Ico 1 M, 1 / ((n : ℝ) * Real.sqrt (n : ℝ)) ≤ 3 := by
  by_cases hM : M ≤ 1
  · rw [Finset.Ico_eq_empty_of_le hM, Finset.sum_empty]; norm_num
  · push_neg at hM
    have hsplit : ∑ n ∈ Finset.Ico 1 M, 1 / ((n : ℝ) * Real.sqrt (n : ℝ)) =
        1 + ∑ n ∈ Finset.Ico 2 M, 1 / ((n : ℝ) * Real.sqrt (n : ℝ)) := by
      have h1 := Finset.sum_eq_sum_Ico_succ_bot hM (fun n => 1 / ((n : ℝ) * Real.sqrt (n : ℝ)))
      simpa using h1
    rw [hsplit]
    have hterm : ∀ n ∈ Finset.Ico 2 M,
        1 / ((n : ℝ) * Real.sqrt (n : ℝ)) = rpowa (n : ℝ) (-1 - 2 * (1 / 4)) := by
      intro n hn
      have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (by have := (Finset.mem_Ico.mp hn).1; omega)
      have hrw : (-1 - 2 * (1 / 4) : ℝ) = -((1 : ℝ) + 1 / 2) := by norm_num
      rw [hrw]
      unfold rpowa
      rw [neg_mul, rexp_neg, add_mul, one_mul, rexp_add, rexp_rlog hn_pos]
      have hhalf : rexp ((1 / 2) * rlog (n : ℝ)) = Real.sqrt (n : ℝ) := rpowa_half hn_pos
      rw [hhalf, one_div]
    rw [Finset.sum_congr rfl hterm]
    have hle := sum_Ico_rpowa_le (n₀ := 1) le_rfl (σ := 1 / 4) (by norm_num) M
    simp only [Nat.cast_one] at hle
    have hr1 : rpowa (1 : ℝ) (-2 * (1 / 4)) = 1 := by simp [rpowa, rlog_one, rexp_zero]
    rw [hr1] at hle
    norm_num at hle
    linarith

/-- Oresme's 10-line harmonic series divergence: `1 + k/2 ≤ ∑_{n < 2^k} 1 / (n + 1)`. -/
lemma harmonic_two_pow_ge :
    ∀ k : ℕ, 1 + (k : ℝ) / 2 ≤ ∑ n ∈ Finset.range (2 ^ k), 1 / ((n : ℝ) + 1)
  | 0 => by simp
  | k + 1 => by
      have ih := harmonic_two_pow_ge k
      have hpow_le : (2 ^ k : ℕ) ≤ 2 ^ (k + 1) :=
        Nat.pow_le_pow_right (by norm_num : 0 < 2) (Nat.le_succ k)
      have hsplit : ∑ n ∈ Finset.range (2 ^ (k + 1)), 1 / ((n : ℝ) + 1) =
          (∑ n ∈ Finset.range (2 ^ k), 1 / ((n : ℝ) + 1)) +
          ∑ n ∈ Finset.Ico (2 ^ k : ℕ) (2 ^ (k + 1)), 1 / ((n : ℝ) + 1) :=
        (Finset.sum_range_add_sum_Ico (fun n : ℕ => 1 / ((n : ℝ) + 1)) hpow_le).symm
      have hblock : (1 / 2 : ℝ) ≤ ∑ n ∈ Finset.Ico (2 ^ k : ℕ) (2 ^ (k + 1)), 1 / ((n : ℝ) + 1) := by
        have hterm : ∀ n ∈ Finset.Ico (2 ^ k : ℕ) (2 ^ (k + 1)),
            1 / ((2 ^ (k + 1) : ℕ) : ℝ) ≤ 1 / ((n : ℝ) + 1) := by
          intro n hn
          have hlt : n < 2 ^ (k + 1) := (Finset.mem_Ico.mp hn).2
          have hle : (n : ℝ) + 1 ≤ ((2 ^ (k + 1) : ℕ) : ℝ) := by exact_mod_cast hlt
          exact one_div_le_one_div_of_le (by positivity) hle
        calc
          (1 / 2 : ℝ) = ((2 ^ (k + 1) - 2 ^ k : ℕ) : ℝ) * (1 / ((2 ^ (k + 1) : ℕ) : ℝ)) := by
            have hsub : 2 ^ (k + 1) - 2 ^ k = 2 ^ k := by rw [pow_succ]; omega
            rw [hsub]
            push_cast
            rw [pow_succ]
            field_simp [pow_ne_zero k (two_ne_zero (α := ℝ))]
          _ = ∑ _n ∈ Finset.Ico (2 ^ k : ℕ) (2 ^ (k + 1)), (1 / ((2 ^ (k + 1) : ℕ) : ℝ)) := by
            simp [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
          _ ≤ ∑ n ∈ Finset.Ico (2 ^ k : ℕ) (2 ^ (k + 1)), 1 / ((n : ℝ) + 1) :=
            Finset.sum_le_sum hterm
      rw [hsplit]
      push_cast
      linarith

/-! ## Section 6B: 5-Point Discrete Laplacian Hadamard Three-Lines Theorem -/

/-- Exact 4-point algebraic identity for any quadratic polynomial `P(w) = h₀ + h₁ w + h₂ w²`:
`‖P(t)‖² + ‖P(-t)‖² + ‖P(it)‖² + ‖P(-it)‖² - 4 ‖h₀‖² = 4 t² ‖h₁‖² + 4 t⁴ ‖h₂‖² ≥ 0`. -/
lemma quad_four_point_normSq (h₀ h₁ h₂ : C2) (t : ℝ) :
    let P : C2 → C2 := fun w => h₀ + h₁ * w + h₂ * (w * w)
    (P ⟨t, 0⟩).normSq + (P ⟨-t, 0⟩).normSq + (P ⟨0, t⟩).normSq + (P ⟨0, -t⟩).normSq =
      4 * h₀.normSq + 4 * t ^ 2 * h₁.normSq + 4 * t ^ 4 * h₂.normSq := by
  simp only [C2.normSq, C2.add_re, C2.add_im, C2.mul_re, C2.mul_im]
  ring

/-- Continuity of `p ↦ ‖cexp (ε s² + α s + β) * ∑ c_i cexp (ω_i s)‖²` on `ℝ × ℝ`. -/
lemma continuous_exp_quad_sum {ι : Type*} (I : Finset ι) (c : ι → C2) (ω : ι → ℝ)
    (ε α β : ℝ) :
    Continuous (fun p : ℝ × ℝ =>
      (cexp (ε • ((⟨p.1, p.2⟩ : C2) * ⟨p.1, p.2⟩) + α • ⟨p.1, p.2⟩ + C2.ofReal β) *
        ∑ i ∈ I, c i * cexp (ω i • (⟨p.1, p.2⟩ : C2))).normSq) := by
  have hq_eq : ∀ p : ℝ × ℝ,
      ε • ((⟨p.1, p.2⟩ : C2) * ⟨p.1, p.2⟩) + α • ⟨p.1, p.2⟩ + C2.ofReal β =
        ⟨ε * (p.1 ^ 2 - p.2 ^ 2) + α * p.1 + β, ε * (2 * p.1 * p.2) + α * p.2⟩ := by
    intro p
    ext <;> (simp only [C2.add_re, C2.add_im, C2.smul_re, C2.smul_im, C2.mul_re, C2.mul_im,
      C2.ofReal_re, C2.ofReal_im]; ring)
  have hqmap : Continuous (fun p : ℝ × ℝ =>
      (ε * (p.1 ^ 2 - p.2 ^ 2) + α * p.1 + β, ε * (2 * p.1 * p.2) + α * p.2)) :=
    (((continuous_const.mul ((continuous_fst.pow 2).sub (continuous_snd.pow 2))).add
      (continuous_const.mul continuous_fst)).add continuous_const).prodMk
      ((continuous_const.mul ((continuous_const.mul continuous_fst).mul continuous_snd)).add
        (continuous_const.mul continuous_snd))
  have hc_re : Continuous (fun p : ℝ × ℝ =>
      (cexp (ε • ((⟨p.1, p.2⟩ : C2) * ⟨p.1, p.2⟩) + α • ⟨p.1, p.2⟩ + C2.ofReal β)).re) := by
    simp_rw [hq_eq]
    exact continuous_cexp_re.comp hqmap
  have hc_im : Continuous (fun p : ℝ × ℝ =>
      (cexp (ε • ((⟨p.1, p.2⟩ : C2) * ⟨p.1, p.2⟩) + α • ⟨p.1, p.2⟩ + C2.ofReal β)).im) := by
    simp_rw [hq_eq]
    exact continuous_cexp_im.comp hqmap
  have hf_re : Continuous (fun p : ℝ × ℝ => (∑ i ∈ I, c i * cexp (ω i • (⟨p.1, p.2⟩ : C2))).re) := by
    simp only [C2.sum_re, C2.mul_re]
    refine continuous_finset_sum I fun i _ => ?_
    have hmap : Continuous (fun p : ℝ × ℝ => (ω i * p.1, ω i * p.2)) :=
      (continuous_const.mul continuous_fst).prodMk (continuous_const.mul continuous_snd)
    exact (continuous_const.mul (continuous_cexp_re.comp hmap)).sub
      (continuous_const.mul (continuous_cexp_im.comp hmap))
  have hf_im : Continuous (fun p : ℝ × ℝ => (∑ i ∈ I, c i * cexp (ω i • (⟨p.1, p.2⟩ : C2))).im) := by
    simp only [C2.sum_im, C2.mul_im]
    refine continuous_finset_sum I fun i _ => ?_
    have hmap : Continuous (fun p : ℝ × ℝ => (ω i * p.1, ω i * p.2)) :=
      (continuous_const.mul continuous_fst).prodMk (continuous_const.mul continuous_snd)
    exact (continuous_const.mul (continuous_cexp_im.comp hmap)).add
      (continuous_const.mul (continuous_cexp_re.comp hmap))
  unfold C2.normSq
  simp only [C2.mul_re, C2.mul_im]
  exact (((hc_re.mul hf_re).sub (hc_im.mul hf_im)).pow 2).add
    (((hc_re.mul hf_im).add (hc_im.mul hf_re)).pow 2)

/-- Local quadratic Taylor expansion with cubic remainder for
`h(s) = cexp (ε s² + α s + β) * ∑ c_i cexp (ω_i s)` around any point `zM : C2`. -/
lemma exp_quad_sum_local_quad {ι : Type*} (I : Finset ι) (c : ι → C2) (ω : ι → ℝ)
    {ε : ℝ} (hε : 0 < ε) (α β : ℝ) (zM : C2) :
    let h : C2 → C2 := fun s =>
      cexp (ε • (s * s) + α • s + C2.ofReal β) * ∑ i ∈ I, c i * cexp (ω i • s)
    ∃ h₁ h₂ : C2, ∃ K_err r₁ : ℝ, 0 ≤ K_err ∧ 0 < r₁ ∧
      ∀ w : C2, w.norm ≤ r₁ →
        (h (zM + w) - (h zM + h₁ * w + h₂ * (w * w))).norm ≤ K_err * w.norm ^ 3 := by
  intro h
  let a_i : ι → C2 := fun i =>
    c i * cexp (ε • (zM * zM) + (α + ω i) • zM + C2.ofReal β)
  let p_i : ι → C2 := fun i => (2 * ε) • zM + C2.ofReal (α + ω i)
  let h₁ : C2 := ∑ i ∈ I, a_i i * p_i i
  let h₂ : C2 := ∑ i ∈ I, a_i i * (C2.ofReal ε + (1 / 2 : ℝ) • (p_i i * p_i i))
  let Cq : ℝ := 1 + ε + ∑ i ∈ I, (p_i i).norm
  have hCq_pos : 0 < Cq := by
    have : 0 ≤ ∑ i ∈ I, (p_i i).norm := Finset.sum_nonneg fun i _ => C2.norm_nonneg _
    dsimp only [Cq]; linarith
  let K_err : ℝ := ∑ i ∈ I, (a_i i).norm * (Cq ^ 3 + ε * (p_i i).norm + ε ^ 2 / 2)
  have hKerr_nn : 0 ≤ K_err := Finset.sum_nonneg fun i _ =>
    mul_nonneg (C2.norm_nonneg _)
      (add_nonneg (add_nonneg (pow_nonneg hCq_pos.le 3) (mul_nonneg hε.le (C2.norm_nonneg _)))
        (div_nonneg (sq_nonneg ε) (by norm_num)))
  let r₁ : ℝ := min 1 (1 / (2 * Cq))
  have hr₁_pos : 0 < r₁ := lt_min zero_lt_one (div_pos zero_lt_one (by linarith))
  refine ⟨h₁, h₂, K_err, r₁, hKerr_nn, hr₁_pos, fun w hw => ?_⟩
  have hw1 : w.norm ≤ 1 := le_trans hw (min_le_left _ _)
  have hwCq : Cq * w.norm ≤ 1 / 2 := by
    have hle : w.norm ≤ 1 / (2 * Cq) := le_trans hw (min_le_right _ _)
    have h1 := mul_le_mul_of_nonneg_left hle hCq_pos.le
    have h2 : Cq * (1 / (2 * Cq)) = 1 / 2 := by field_simp [hCq_pos.ne']
    linarith
  have h0_eq : h zM = ∑ i ∈ I, a_i i := by
    simp only [h, a_i, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hcomm : cexp (ε • (zM * zM) + α • zM + C2.ofReal β) * (c i * cexp (ω i • zM)) =
        c i * (cexp (ε • (zM * zM) + α • zM + C2.ofReal β) * cexp (ω i • zM)) := by ring
    rw [hcomm, ← cexp_add]
    congr 2; ext <;> (simp [C2.ofReal]; ring)
  have hh_sum : h (zM + w) = ∑ i ∈ I, a_i i * cexp (p_i i * w + ε • (w * w)) := by
    simp only [h, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp only [a_i, p_i]
    have hcomm : cexp (ε • ((zM + w) * (zM + w)) + α • (zM + w) + C2.ofReal β) *
        (c i * cexp (ω i • (zM + w))) =
        c i * (cexp (ε • ((zM + w) * (zM + w)) + α • (zM + w) + C2.ofReal β) *
          cexp (ω i • (zM + w))) := by ring
    rw [hcomm, ← cexp_add, mul_assoc, ← cexp_add]
    congr 2; ext <;> (simp [C2.ofReal]; ring)
  have hP_sum : h zM + h₁ * w + h₂ * (w * w) = ∑ i ∈ I, a_i i *
      (1 + p_i i * w + (C2.ofReal ε + (1 / 2 : ℝ) • (p_i i * p_i i)) * (w * w)) := by
    rw [h0_eq]
    simp only [h₁, h₂, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hh_sum, hP_sum, ← Finset.sum_sub_distrib, Finset.sum_mul]
  refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun i hi => ?_)
  let q : C2 := p_i i * w + ε • (w * w)
  have hpi_le_Cq : (p_i i).norm + ε ≤ Cq := by
    have hle : (p_i i).norm ≤ ∑ j ∈ I, (p_i j).norm :=
      Finset.single_le_sum (fun j _ => C2.norm_nonneg _) hi
    dsimp only [Cq]; linarith
  have hq_norm : q.norm ≤ Cq * w.norm := by
    have h1 : q.norm ≤ (p_i i).norm * w.norm + ε * w.norm ^ 2 := by
      calc q.norm ≤ (p_i i * w).norm + (ε • (w * w)).norm := C2.norm_add_le _ _
        _ = (p_i i).norm * w.norm + ε * w.norm ^ 2 := by
            rw [C2.norm_mul, C2.norm_smul, abs_of_pos hε, C2.norm_mul, sq]
    have hw2 : w.norm ^ 2 ≤ w.norm := by
      rw [sq]; exact mul_le_of_le_one_right (C2.norm_nonneg w) hw1
    calc q.norm ≤ (p_i i).norm * w.norm + ε * w.norm := by
          linarith [mul_le_mul_of_nonneg_left hw2 hε.le]
      _ = ((p_i i).norm + ε) * w.norm := by ring
      _ ≤ Cq * w.norm := mul_le_mul_of_nonneg_right hpi_le_Cq (C2.norm_nonneg w)
  have hcubic := cNorm_cexp_sub_quad_le (le_trans hq_norm hwCq)
  have hdiff_i : a_i i * cexp q - a_i i *
        (1 + p_i i * w + (C2.ofReal ε + (1 / 2 : ℝ) • (p_i i * p_i i)) * (w * w)) =
      a_i i * ((cexp q - (1 + q + (1 / 2 : ℝ) • (q * q))) +
        (C2.ofReal ε * (p_i i * (w * w * w)) +
          (1 / 2 : ℝ) • (C2.ofReal (ε ^ 2) * (w * w * w * w)))) := by
    dsimp only [q]; ext <;> (simp [C2.ofReal]; ring)
  rw [hdiff_i, C2.norm_mul]
  have hrem1 : (cexp q - (1 + q + (1 / 2 : ℝ) • (q * q))).norm ≤ Cq ^ 3 * w.norm ^ 3 := by
    calc (cexp q - (1 + q + (1 / 2 : ℝ) • (q * q))).norm ≤ q.norm ^ 3 := hcubic
      _ ≤ (Cq * w.norm) ^ 3 := pow_le_pow_left₀ (C2.norm_nonneg q) hq_norm 3
      _ = Cq ^ 3 * w.norm ^ 3 := mul_pow _ _ _
  have hrem2 : (C2.ofReal ε * (p_i i * (w * w * w))).norm = ε * (p_i i).norm * w.norm ^ 3 := by
    simp only [C2.norm_mul, C2.norm_ofReal, abs_of_pos hε]; ring
  have hrem3 : ((1 / 2 : ℝ) • (C2.ofReal (ε ^ 2) * (w * w * w * w))).norm ≤
      (ε ^ 2 / 2) * w.norm ^ 3 := by
    simp only [C2.norm_smul, C2.norm_mul, C2.norm_ofReal,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2), abs_of_nonneg (sq_nonneg ε)]
    have hw4 : w.norm * w.norm * w.norm * w.norm ≤ w.norm ^ 3 := by
      have h1 : w.norm * w.norm * w.norm * w.norm = w.norm ^ 3 * w.norm := by ring
      rw [h1]; exact mul_le_of_le_one_right (pow_nonneg (C2.norm_nonneg w) 3) hw1
    calc 1 / 2 * (ε ^ 2 * (w.norm * w.norm * w.norm * w.norm))
      ≤ 1 / 2 * (ε ^ 2 * w.norm ^ 3) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hw4 (sq_nonneg ε)) (by norm_num)
      _ = ε ^ 2 / 2 * w.norm ^ 3 := by ring
  have hrem : ((cexp q - (1 + q + (1 / 2 : ℝ) • (q * q))) +
        (C2.ofReal ε * (p_i i * (w * w * w)) +
          (1 / 2 : ℝ) • (C2.ofReal (ε ^ 2) * (w * w * w * w)))).norm ≤
      (Cq ^ 3 + ε * (p_i i).norm + ε ^ 2 / 2) * w.norm ^ 3 := by
    have htri := le_trans (C2.norm_add_le _ _)
      (add_le_add hrem1 (le_trans (C2.norm_add_le _ _) (add_le_add hrem2.le hrem3)))
    linarith
  calc
    (a_i i).norm * ((cexp q - (1 + q + (1 / 2 : ℝ) • (q * q))) +
        (C2.ofReal ε * (p_i i * (w * w * w)) +
          (1 / 2 : ℝ) • (C2.ofReal (ε ^ 2) * (w * w * w * w)))).norm
      ≤ (a_i i).norm * ((Cq ^ 3 + ε * (p_i i).norm + ε ^ 2 / 2) * w.norm ^ 3) :=
        mul_le_mul_of_nonneg_left hrem (C2.norm_nonneg _)
    _ = (a_i i).norm * (Cq ^ 3 + ε * (p_i i).norm + ε ^ 2 / 2) * w.norm ^ 3 := by ring

/-- 5-point discrete Laplacian interior-maximum obstruction: any function `h : C2 → C2`
admitting a local quadratic Taylor approximation with cubic remainder at `(xM, yM)` cannot
maximize `(x, y) ↦ ‖h(x, y)‖² + δ x²` (`δ > 0`) at an interior point of `[l, u] × [-R, R]`. -/
lemma no_interior_max_of_local_quad (h : C2 → C2) {l u R δ xM yM : ℝ}
    (hδ : 0 < δ) (hxl : l < xM) (hxu : xM < u) (hy1 : -R < yM) (hy2 : yM < R)
    (hmax : IsMaxOn (fun p : ℝ × ℝ => (h ⟨p.1, p.2⟩).normSq + δ * p.1 ^ 2)
      (Set.Icc l u ×ˢ Set.Icc (-R) R) (xM, yM))
    {h₁ h₂ : C2} {K_err r₁ : ℝ} (hKerr : 0 ≤ K_err) (hr₁ : 0 < r₁)
    (htaylor : ∀ w : C2, w.norm ≤ r₁ →
      (h (⟨xM, yM⟩ + w) - (h ⟨xM, yM⟩ + h₁ * w + h₂ * (w * w))).norm ≤ K_err * w.norm ^ 3) :
    False := by
  let zM : C2 := ⟨xM, yM⟩
  let h₀ : C2 := h zM
  let P : C2 → C2 := fun w => h₀ + h₁ * w + h₂ * (w * w)
  let r_box : ℝ := min (min (xM - l) (u - xM)) (min (yM - (-R)) (R - yM))
  have hr_box : 0 < r_box := lt_min (lt_min (by linarith) (by linarith)) (lt_min (by linarith) (by linarith))
  let r₀ : ℝ := min r₁ r_box
  have hr₀ : 0 < r₀ := lt_min hr₁ hr_box
  let MP : ℝ := h₀.norm + h₁.norm * r₀ + h₂.norm * r₀ ^ 2
  have hMP_nn : 0 ≤ MP := add_nonneg (add_nonneg (C2.norm_nonneg _) (mul_nonneg (C2.norm_nonneg _) hr₀.le))
    (mul_nonneg (C2.norm_nonneg _) (sq_nonneg r₀))
  have hP_le : ∀ w : C2, w.norm ≤ r₀ → (P w).norm ≤ MP := by
    intro w hw
    calc (P w).norm ≤ (h₀ + h₁ * w).norm + (h₂ * (w * w)).norm := C2.norm_add_le _ _
      _ ≤ h₀.norm + (h₁ * w).norm + (h₂ * (w * w)).norm := add_le_add (C2.norm_add_le _ _) le_rfl
      _ = h₀.norm + h₁.norm * w.norm + h₂.norm * w.norm ^ 2 := by simp only [C2.norm_mul, sq]
      _ ≤ MP := add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_left hw (C2.norm_nonneg _)))
          (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (C2.norm_nonneg w) hw 2) (C2.norm_nonneg _))
  have hh_sq_ge : ∀ w : C2, w.norm ≤ r₀ →
      (P w).normSq - 2 * MP * K_err * w.norm ^ 3 ≤ (h (zM + w)).normSq := by
    intro w hw
    have hsub : (P w).norm - (h (zM + w) - P w).norm ≤ (h (zM + w)).norm := by
      have := C2.norm_sub_ge (P w) (P w - h (zM + w))
      have heq : P w - (P w - h (zM + w)) = h (zM + w) := by ring
      have hneg : (P w - h (zM + w)).norm = (h (zM + w) - P w).norm := by
        rw [← C2.norm_neg]; congr 1; ring
      rw [heq, hneg] at this; exact this
    have hE := htaylor w (le_trans hw (min_le_left _ _))
    have hP := hP_le w hw
    rw [← C2.norm_sq (h (zM + w)), ← C2.norm_sq (P w)]
    by_cases hpos : 0 ≤ (P w).norm - (h (zM + w) - P w).norm
    · have hsq := pow_le_pow_left₀ hpos hsub 2
      have hcross : (P w).norm * (h (zM + w) - P w).norm ≤ MP * (K_err * w.norm ^ 3) :=
        mul_le_mul hP hE (C2.norm_nonneg _) hMP_nn
      have hsqE : 0 ≤ (h (zM + w) - P w).norm ^ 2 := sq_nonneg _
      nlinarith
    · have hlt : (P w).norm ≤ (h (zM + w) - P w).norm := by linarith
      have hcross : (P w).norm * (P w).norm ≤ MP * (K_err * w.norm ^ 3) :=
        mul_le_mul hP (le_trans hlt hE) (C2.norm_nonneg _) hMP_nn
      nlinarith [sq_nonneg (h (zM + w)).norm]
  let t : ℝ := min (r₀ / 2) (δ / (8 * MP * K_err + 1))
  have hden_pos : 0 < 8 * MP * K_err + 1 := by
    have : 0 ≤ 8 * MP * K_err := mul_nonneg (mul_nonneg (by norm_num) hMP_nn) hKerr
    linarith
  have ht_pos : 0 < t := lt_min (by linarith) (div_pos hδ hden_pos)
  have ht_le : t ≤ r₀ := le_trans (min_le_left _ _) (by linarith)
  have ht_box : t ≤ r_box := le_trans ht_le (min_le_right _ _)
  have ht_l : t ≤ xM - l := le_trans ht_box (le_trans (min_le_left _ _) (min_le_left _ _))
  have ht_u : t ≤ u - xM := le_trans ht_box (le_trans (min_le_left _ _) (min_le_right _ _))
  have ht_y1 : t ≤ yM - (-R) := le_trans ht_box (le_trans (min_le_right _ _) (min_le_left _ _))
  have ht_y2 : t ≤ R - yM := le_trans ht_box (le_trans (min_le_right _ _) (min_le_right _ _))
  have hm1 := hmax (show (xM + t, yM) ∈ Set.Icc l u ×ˢ Set.Icc (-R) R from
    ⟨⟨by linarith, by linarith⟩, ⟨hy1.le, hy2.le⟩⟩)
  have hm2 := hmax (show (xM - t, yM) ∈ Set.Icc l u ×ˢ Set.Icc (-R) R from
    ⟨⟨by linarith, by linarith⟩, ⟨hy1.le, hy2.le⟩⟩)
  have hm3 := hmax (show (xM, yM + t) ∈ Set.Icc l u ×ˢ Set.Icc (-R) R from
    ⟨⟨hxl.le, hxu.le⟩, ⟨by linarith, by linarith⟩⟩)
  have hm4 := hmax (show (xM, yM - t) ∈ Set.Icc l u ×ˢ Set.Icc (-R) R from
    ⟨⟨hxl.le, hxu.le⟩, ⟨by linarith, by linarith⟩⟩)
  rw [Set.mem_setOf_eq] at hm1 hm2 hm3 hm4
  dsimp only at hm1 hm2 hm3 hm4
  have hn1 : (⟨t, 0⟩ : C2).norm = t := by simp [C2.norm, C2.normSq, Real.sqrt_sq ht_pos.le]
  have hn2 : (⟨-t, 0⟩ : C2).norm = t := by simp [C2.norm, C2.normSq, Real.sqrt_sq ht_pos.le]
  have hn3 : (⟨0, t⟩ : C2).norm = t := by simp [C2.norm, C2.normSq, Real.sqrt_sq ht_pos.le]
  have hn4 : (⟨0, -t⟩ : C2).norm = t := by simp [C2.norm, C2.normSq, Real.sqrt_sq ht_pos.le]
  have hb1 := hh_sq_ge ⟨t, 0⟩ (by rw [hn1]; exact ht_le)
  have hb2 := hh_sq_ge ⟨-t, 0⟩ (by rw [hn2]; exact ht_le)
  have hb3 := hh_sq_ge ⟨0, t⟩ (by rw [hn3]; exact ht_le)
  have hb4 := hh_sq_ge ⟨0, -t⟩ (by rw [hn4]; exact ht_le)
  rw [hn1, show zM + ⟨t, 0⟩ = ⟨xM + t, yM⟩ by ext <;> simp [zM]] at hb1
  rw [hn2, show zM + ⟨-t, 0⟩ = ⟨xM - t, yM⟩ by ext <;> simp [zM, sub_eq_add_neg]] at hb2
  rw [hn3, show zM + ⟨0, t⟩ = ⟨xM, yM + t⟩ by ext <;> simp [zM]] at hb3
  rw [hn4, show zM + ⟨0, -t⟩ = ⟨xM, yM - t⟩ by ext <;> simp [zM, sub_eq_add_neg]] at hb4
  have h4pt := quad_four_point_normSq h₀ h₁ h₂ t
  dsimp only at h4pt
  have hδ_lap : δ * (xM + t) ^ 2 + δ * (xM - t) ^ 2 + δ * xM ^ 2 + δ * xM ^ 2 - 4 * (δ * xM ^ 2) =
      2 * δ * t ^ 2 := by ring
  have h12 : 0 ≤ 4 * t ^ 2 * h₁.normSq + 4 * t ^ 4 * h₂.normSq :=
    add_nonneg (mul_nonneg (mul_nonneg (by norm_num) (sq_nonneg t)) (C2.normSq_nonneg h₁))
      (mul_nonneg (mul_nonneg (by norm_num) (pow_nonneg ht_pos.le 4)) (C2.normSq_nonneg h₂))
  have hle0 : 2 * δ * t ^ 2 - 8 * MP * K_err * t ^ 3 ≤ 0 := by
    change (P ⟨t, 0⟩).normSq + (P ⟨-t, 0⟩).normSq + (P ⟨0, t⟩).normSq + (P ⟨0, -t⟩).normSq =
      4 * h₀.normSq + 4 * t ^ 2 * h₁.normSq + 4 * t ^ 4 * h₂.normSq at h4pt
    linarith [hm1, hm2, hm3, hm4, hb1, hb2, hb3, hb4, h4pt, hδ_lap, h12]
  have ht_sm : t ≤ δ / (8 * MP * K_err + 1) := min_le_right _ _
  have h1 : t * (8 * MP * K_err + 1) ≤ δ := (le_div_iff₀ hden_pos).mp ht_sm
  have h2 : 8 * MP * K_err * t < 2 * δ := by linarith
  have hstrict : 0 < (2 * δ - 8 * MP * K_err * t) * t ^ 2 :=
    mul_pos (by linarith) (pow_pos ht_pos 2)
  linarith

/-- Self-contained Hadamard Three-Lines Theorem for finite exponential sums
`f(s) = ∑_{i ∈ I} c_i * cexp (ω_i • s)` via the 5-point discrete Laplacian maximum principle! -/
theorem hadamard_three_lines_exp_sum {ι : Type*} (I : Finset ι)
    (c : ι → C2) (ω : ι → ℝ) {l u x₀ a b M : ℝ}
    (hlu : l < u) (hx_l : l ≤ x₀) (hx_u : x₀ ≤ u)
    (ha : 0 < a) (hb : 0 < b)
    (hstrip : ∀ x y : ℝ, l ≤ x → x ≤ u → (∑ i ∈ I, c i * cexp (ω i • (⟨x, y⟩ : C2))).norm ≤ M)
    (hleft : ∀ y : ℝ, (∑ i ∈ I, c i * cexp (ω i • (⟨l, y⟩ : C2))).norm ≤ a)
    (hright : ∀ y : ℝ, (∑ i ∈ I, c i * cexp (ω i • (⟨u, y⟩ : C2))).norm ≤ b) :
    (∑ i ∈ I, c i * cexp (ω i • (⟨x₀, 0⟩ : C2))).norm ≤
      rpowa a (1 - (x₀ - l) / (u - l)) * rpowa b ((x₀ - l) / (u - l)) := by
  let f : C2 → C2 := fun s => ∑ i ∈ I, c i * cexp (ω i • s)
  let α : ℝ := (rlog a - rlog b) / (u - l)
  let β : ℝ := -(u * rlog a - l * rlog b) / (u - l)
  have hlin_val : ∀ x : ℝ,
      rexp (β + α * x) =
        (rpowa a (1 - (x - l) / (u - l)) * rpowa b ((x - l) / (u - l)))⁻¹ := by
    intro x
    unfold rpowa
    rw [← rexp_add, ← rexp_neg]
    congr 1; simp only [α, β]
    field_simp [(sub_pos.mpr hlu).ne']; ring
  have hlin_max : ∀ x : ℝ, l ≤ x → x ≤ u → rexp (β + α * x) ≤ max a⁻¹ b⁻¹ := by
    intro x hxl hxu
    rw [hlin_val x]
    have hθ0 : 0 ≤ (x - l) / (u - l) := div_nonneg (by linarith) (sub_pos.mpr hlu).le
    have hθ1 : (x - l) / (u - l) ≤ 1 := (div_le_one (sub_pos.mpr hlu)).mpr (by linarith)
    have hmin : min a b ≤ rpowa a (1 - (x - l) / (u - l)) * rpowa b ((x - l) / (u - l)) := by
      have hm_pos : 0 < min a b := lt_min ha hb
      calc min a b = rpowa (min a b) (1 - (x - l) / (u - l)) * rpowa (min a b) ((x - l) / (u - l)) := by
            rw [← rpowa_add, sub_add_cancel, rpowa_one_exp hm_pos]
        _ ≤ rpowa a (1 - (x - l) / (u - l)) * rpowa b ((x - l) / (u - l)) :=
            mul_le_mul (rpowa_le_rpowa hm_pos (min_le_left _ _) (by linarith))
              (rpowa_le_rpowa hm_pos (min_le_right _ _) hθ0) (rpowa_pos _ _).le (rpowa_pos _ _).le
    have hinv := inv_anti₀ (lt_min ha hb) hmin
    have hinv_min : (min a b)⁻¹ = max a⁻¹ b⁻¹ := by
      by_cases hab : a ≤ b
      · rw [min_eq_left hab, max_eq_left (inv_anti₀ ha hab)]
      · push_neg at hab
        rw [min_eq_right hab.le, max_eq_right (inv_anti₀ hb hab.le)]
    rwa [hinv_min] at hinv
  let Bmax : ℝ := max (l ^ 2) (u ^ 2)
  have hBmax_ge : ∀ x : ℝ, l ≤ x → x ≤ u → x ^ 2 ≤ Bmax := by
    intro x hxl hxu
    by_cases hx0 : 0 ≤ x
    · exact le_trans (by nlinarith) (le_max_right _ _)
    · exact le_trans (by nlinarith) (le_max_left _ _)
  have hfor_eps : ∀ ε : ℝ, 0 < ε →
      (f ⟨x₀, 0⟩).norm ≤
        rexp (ε * (Bmax - x₀ ^ 2)) *
          (rpowa a (1 - (x₀ - l) / (u - l)) * rpowa b ((x₀ - l) / (u - l))) := by
    intro ε hε
    let h : C2 → C2 := fun s => cexp (ε • (s * s) + α • s + C2.ofReal β) * f s
    have hh_norm : ∀ x y : ℝ,
        (h ⟨x, y⟩).norm = rexp (ε * (x ^ 2 - y ^ 2)) * rexp (β + α * x) * (f ⟨x, y⟩).norm := by
      intro x y
      simp only [h, C2.norm_mul, cNorm_cexp]
      have hre : (ε • ((⟨x, y⟩ : C2) * ⟨x, y⟩) + α • ⟨x, y⟩ + C2.ofReal β).re =
          ε * (x ^ 2 - y ^ 2) + (β + α * x) := by simp; ring
      rw [hre, rexp_add]
    let Medge : ℝ := max 1 (max a⁻¹ b⁻¹ * M)
    have hMedge_pos : 0 < Medge := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
    let R : ℝ := max 1 (Real.sqrt (rlog Medge / ε) + 1)
    have hR_pos : 0 < R := lt_of_lt_of_le zero_lt_one (le_max_left _ _)
    have hR_bound : rexp (-(ε * R ^ 2)) * (max a⁻¹ b⁻¹ * M) ≤ 1 := by
      have hR2 : rlog Medge / ε ≤ R ^ 2 := by
        have h1 : Real.sqrt (rlog Medge / ε) ≤ R := by
          have : Real.sqrt (rlog Medge / ε) + 1 ≤ R := le_max_right _ _
          linarith
        have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) h1 2
        by_cases hlog : 0 ≤ rlog Medge / ε
        · rwa [Real.sq_sqrt hlog] at hsq
        · exact le_trans (le_of_not_ge hlog) (sq_nonneg R)
      have hmul : rlog Medge ≤ ε * R ^ 2 := by
        have := (div_le_iff₀ hε).mp hR2; linarith
      have hexp : Medge ≤ rexp (ε * R ^ 2) := by
        have := rexp_strictMono.monotone hmul
        rwa [rexp_rlog hMedge_pos] at this
      rw [rexp_neg]
      calc (rexp (ε * R ^ 2))⁻¹ * (max a⁻¹ b⁻¹ * M)
        ≤ (rexp (ε * R ^ 2))⁻¹ * Medge :=
            mul_le_mul_of_nonneg_left (le_max_right _ _) (inv_nonneg.mpr (rexp_pos _).le)
        _ ≤ (rexp (ε * R ^ 2))⁻¹ * rexp (ε * R ^ 2) :=
            mul_le_mul_of_nonneg_left hexp (inv_nonneg.mpr (rexp_pos _).le)
        _ = 1 := inv_mul_cancel₀ (rexp_pos _).ne'
    have hbdry : ∀ x y : ℝ, l ≤ x → x ≤ u → -R ≤ y → y ≤ R →
        (x = l ∨ x = u ∨ y = -R ∨ y = R) → (h ⟨x, y⟩).norm ≤ rexp (ε * Bmax) := by
      intro x y hxl hxu _ _ hedge
      rw [hh_norm]
      have hx2 : x ^ 2 ≤ Bmax := hBmax_ge x hxl hxu
      rcases hedge with hxl_eq | hxu_eq | hy_bot | hy_top
      · rw [hxl_eq, hlin_val l]
        have hθ : (l - l) / (u - l) = 0 := by simp
        rw [hθ, sub_zero, rpowa_one_exp ha, rpowa_zero_exp, mul_one]
        have h1 : rexp (ε * (l ^ 2 - y ^ 2)) ≤ rexp (ε * Bmax) :=
          rexp_strictMono.monotone (by rw [hxl_eq] at hx2; nlinarith [sq_nonneg y])
        have h2 : a⁻¹ * (f ⟨l, y⟩).norm ≤ 1 := by
          calc a⁻¹ * (f ⟨l, y⟩).norm ≤ a⁻¹ * a := mul_le_mul_of_nonneg_left (hleft y) (inv_nonneg.mpr ha.le)
            _ = 1 := inv_mul_cancel₀ ha.ne'
        calc rexp (ε * (l ^ 2 - y ^ 2)) * a⁻¹ * (f ⟨l, y⟩).norm
          = rexp (ε * (l ^ 2 - y ^ 2)) * (a⁻¹ * (f ⟨l, y⟩).norm) := by ring
          _ ≤ rexp (ε * Bmax) * 1 := mul_le_mul h1 h2 (mul_nonneg (inv_nonneg.mpr ha.le) (C2.norm_nonneg _)) (rexp_pos _).le
          _ = rexp (ε * Bmax) := mul_one _
      · rw [hxu_eq, hlin_val u]
        have hθ : (u - l) / (u - l) = 1 := div_self (sub_pos.mpr hlu).ne'
        rw [hθ, sub_self, rpowa_zero_exp, rpowa_one_exp hb, one_mul]
        have h1 : rexp (ε * (u ^ 2 - y ^ 2)) ≤ rexp (ε * Bmax) :=
          rexp_strictMono.monotone (by rw [hxu_eq] at hx2; nlinarith [sq_nonneg y])
        have h2 : b⁻¹ * (f ⟨u, y⟩).norm ≤ 1 := by
          calc b⁻¹ * (f ⟨u, y⟩).norm ≤ b⁻¹ * b := mul_le_mul_of_nonneg_left (hright y) (inv_nonneg.mpr hb.le)
            _ = 1 := inv_mul_cancel₀ hb.ne'
        calc rexp (ε * (u ^ 2 - y ^ 2)) * b⁻¹ * (f ⟨u, y⟩).norm
          = rexp (ε * (u ^ 2 - y ^ 2)) * (b⁻¹ * (f ⟨u, y⟩).norm) := by ring
          _ ≤ rexp (ε * Bmax) * 1 := mul_le_mul h1 h2 (mul_nonneg (inv_nonneg.mpr hb.le) (C2.norm_nonneg _)) (rexp_pos _).le
          _ = rexp (ε * Bmax) := mul_one _
      · have hy2_eq : y ^ 2 = R ^ 2 := by rw [hy_bot]; ring
        have hsplit : rexp (ε * (x ^ 2 - y ^ 2)) = rexp (ε * x ^ 2) * rexp (-(ε * R ^ 2)) := by
          rw [hy2_eq, ← rexp_add]; congr 1; ring
        rw [hsplit]
        have hxB : rexp (ε * x ^ 2) ≤ rexp (ε * Bmax) :=
          rexp_strictMono.monotone (mul_le_mul_of_nonneg_left hx2 hε.le)
        have hmax_nn : 0 ≤ max a⁻¹ b⁻¹ := le_trans (inv_nonneg.mpr ha.le) (le_max_left _ _)
        calc rexp (ε * x ^ 2) * rexp (-(ε * R ^ 2)) * rexp (β + α * x) * (f ⟨x, y⟩).norm
          = rexp (ε * x ^ 2) * (rexp (-(ε * R ^ 2)) * (rexp (β + α * x) * (f ⟨x, y⟩).norm)) := by ring
          _ ≤ rexp (ε * Bmax) * (rexp (-(ε * R ^ 2)) * (max a⁻¹ b⁻¹ * M)) :=
              mul_le_mul hxB
                (mul_le_mul_of_nonneg_left (mul_le_mul (hlin_max x hxl hxu) (hstrip x y hxl hxu)
                  (C2.norm_nonneg _) hmax_nn) (rexp_pos _).le)
                (mul_nonneg (rexp_pos _).le (mul_nonneg (rexp_pos _).le (C2.norm_nonneg _)))
                (rexp_pos _).le
          _ ≤ rexp (ε * Bmax) * 1 := mul_le_mul_of_nonneg_left hR_bound (rexp_pos _).le
          _ = rexp (ε * Bmax) := mul_one _
      · have hy2_eq : y ^ 2 = R ^ 2 := by rw [hy_top]
        have hsplit : rexp (ε * (x ^ 2 - y ^ 2)) = rexp (ε * x ^ 2) * rexp (-(ε * R ^ 2)) := by
          rw [hy2_eq, ← rexp_add]; congr 1; ring
        rw [hsplit]
        have hxB : rexp (ε * x ^ 2) ≤ rexp (ε * Bmax) :=
          rexp_strictMono.monotone (mul_le_mul_of_nonneg_left hx2 hε.le)
        have hmax_nn : 0 ≤ max a⁻¹ b⁻¹ := le_trans (inv_nonneg.mpr ha.le) (le_max_left _ _)
        calc rexp (ε * x ^ 2) * rexp (-(ε * R ^ 2)) * rexp (β + α * x) * (f ⟨x, y⟩).norm
          = rexp (ε * x ^ 2) * (rexp (-(ε * R ^ 2)) * (rexp (β + α * x) * (f ⟨x, y⟩).norm)) := by ring
          _ ≤ rexp (ε * Bmax) * (rexp (-(ε * R ^ 2)) * (max a⁻¹ b⁻¹ * M)) :=
              mul_le_mul hxB
                (mul_le_mul_of_nonneg_left (mul_le_mul (hlin_max x hxl hxu) (hstrip x y hxl hxu)
                  (C2.norm_nonneg _) hmax_nn) (rexp_pos _).le)
                (mul_nonneg (rexp_pos _).le (mul_nonneg (rexp_pos _).le (C2.norm_nonneg _)))
                (rexp_pos _).le
          _ ≤ rexp (ε * Bmax) * 1 := mul_le_mul_of_nonneg_left hR_bound (rexp_pos _).le
          _ = rexp (ε * Bmax) := mul_one _
    have hfor_delta : ∀ δ : ℝ, 0 < δ → (h ⟨x₀, 0⟩).normSq ≤ rexp (ε * Bmax) ^ 2 + δ * Bmax := by
      intro δ hδ
      have hcont : Continuous (fun p : ℝ × ℝ => (h ⟨p.1, p.2⟩).normSq + δ * p.1 ^ 2) :=
        (continuous_exp_quad_sum I c ω ε α β).add (continuous_const.mul (continuous_fst.pow 2))
      let K : Set (ℝ × ℝ) := Set.Icc l u ×ˢ Set.Icc (-R) R
      have hK_ne : K.Nonempty := ⟨(x₀, 0), ⟨hx_l, hx_u⟩, ⟨by linarith, hR_pos.le⟩⟩
      obtain ⟨⟨xM, yM⟩, hmem, hmax⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn hK_ne hcont.continuousOn
      rcases hmem with ⟨⟨hxM_l, hxM_u⟩, ⟨hyM_1, hyM_2⟩⟩
      have hon_bdry : xM = l ∨ xM = u ∨ yM = -R ∨ yM = R := by
        by_contra hint; push_neg at hint
        rcases hint with ⟨h1, h2, h3, h4⟩
        obtain ⟨h₁, h₂, K_err, r₁, hKerr, hr₁, htaylor⟩ :=
          exp_quad_sum_local_quad I c ω hε α β ⟨xM, yM⟩
        exact no_interior_max_of_local_quad h hδ
          (lt_of_le_of_ne hxM_l (Ne.symm h1)) (lt_of_le_of_ne hxM_u h2)
          (lt_of_le_of_ne hyM_1 (Ne.symm h3)) (lt_of_le_of_ne hyM_2 h4)
          hmax hKerr hr₁ htaylor
      have hbd := hbdry xM yM hxM_l hxM_u hyM_1 hyM_2 hon_bdry
      have hbd_sq : (h ⟨xM, yM⟩).normSq ≤ rexp (ε * Bmax) ^ 2 := by
        rw [← C2.norm_sq]; exact pow_le_pow_left₀ (C2.norm_nonneg _) hbd 2
      have hmax0 := hmax (show (x₀, 0) ∈ K from ⟨⟨hx_l, hx_u⟩, ⟨by linarith, hR_pos.le⟩⟩)
      rw [Set.mem_setOf_eq] at hmax0
      dsimp only at hmax0
      have hnn0 : 0 ≤ δ * x₀ ^ 2 := mul_nonneg hδ.le (sq_nonneg x₀)
      have hδx : δ * xM ^ 2 ≤ δ * Bmax := mul_le_mul_of_nonneg_left (hBmax_ge xM hxM_l hxM_u) hδ.le
      linarith
    have hh0_sq : (h ⟨x₀, 0⟩).normSq ≤ rexp (ε * Bmax) ^ 2 := by
      by_cases hB0 : Bmax = 0
      · have h1 := hfor_delta 1 zero_lt_one
        have hzero : (1 : ℝ) * Bmax = 0 := by rw [hB0, mul_zero]
        linarith
      · have hBpos : 0 < Bmax := lt_of_le_of_ne (le_trans (sq_nonneg x₀) (hBmax_ge x₀ hx_l hx_u)) (Ne.symm hB0)
        refine le_of_forall_pos_le_add fun η hη => ?_
        have h1 := hfor_delta (η / Bmax) (div_pos hη hBpos)
        rwa [div_mul_cancel₀ _ hBpos.ne'] at h1
    have hh0_norm : (h ⟨x₀, 0⟩).norm ≤ rexp (ε * Bmax) := by
      have h1 := Real.sqrt_le_sqrt hh0_sq
      rwa [Real.sqrt_sq (rexp_pos _).le] at h1
    rw [hh_norm x₀ 0, hlin_val x₀] at hh0_norm
    simp only [zero_pow (by norm_num : 2 ≠ 0), sub_zero] at hh0_norm
    let Rval := rpowa a (1 - (x₀ - l) / (u - l)) * rpowa b ((x₀ - l) / (u - l))
    have hRval_pos : 0 < Rval := mul_pos (rpowa_pos _ _) (rpowa_pos _ _)
    have hmul := mul_le_mul_of_nonneg_left hh0_norm (mul_pos (rexp_pos (-(ε * x₀ ^ 2))) hRval_pos).le
    have hcancel_l : rexp (-(ε * x₀ ^ 2)) * Rval * (rexp (ε * x₀ ^ 2) * Rval⁻¹ * (f ⟨x₀, 0⟩).norm) =
        (f ⟨x₀, 0⟩).norm := by
      have h1 : rexp (-(ε * x₀ ^ 2)) * rexp (ε * x₀ ^ 2) = 1 := by
        rw [← rexp_add, neg_add_cancel, rexp_zero]
      have h2 : Rval * Rval⁻¹ = 1 := mul_inv_cancel₀ hRval_pos.ne'
      calc rexp (-(ε * x₀ ^ 2)) * Rval * (rexp (ε * x₀ ^ 2) * Rval⁻¹ * (f ⟨x₀, 0⟩).norm)
        = (rexp (-(ε * x₀ ^ 2)) * rexp (ε * x₀ ^ 2)) * (Rval * Rval⁻¹) * (f ⟨x₀, 0⟩).norm := by ring
        _ = (f ⟨x₀, 0⟩).norm := by rw [h1, h2, one_mul, one_mul]
    have hcancel_r : rexp (-(ε * x₀ ^ 2)) * Rval * rexp (ε * Bmax) =
        rexp (ε * (Bmax - x₀ ^ 2)) * Rval := by
      have h1 : rexp (-(ε * x₀ ^ 2)) * rexp (ε * Bmax) = rexp (ε * (Bmax - x₀ ^ 2)) := by
        rw [← rexp_add]; congr 1; ring
      calc rexp (-(ε * x₀ ^ 2)) * Rval * rexp (ε * Bmax)
        = (rexp (-(ε * x₀ ^ 2)) * rexp (ε * Bmax)) * Rval := by ring
        _ = rexp (ε * (Bmax - x₀ ^ 2)) * Rval := by rw [h1]
    rw [hcancel_l, hcancel_r] at hmul
    exact hmul
  let Rval := rpowa a (1 - (x₀ - l) / (u - l)) * rpowa b ((x₀ - l) / (u - l))
  have hlim : Tendsto (fun n : ℕ => rexp ((1 / ((n : ℝ) + 1)) * (Bmax - x₀ ^ 2)) * Rval)
      atTop (nhds (rexp 0 * Rval)) := by
    have h1 : Tendsto (fun n : ℕ => (1 / ((n : ℝ) + 1)) * (Bmax - x₀ ^ 2)) atTop (nhds (0 * (Bmax - x₀ ^ 2))) :=
      tendsto_one_div_add_atTop_nhds_zero_nat.mul_const (Bmax - x₀ ^ 2)
    rw [zero_mul] at h1
    exact (continuous_rexp.continuousAt.tendsto.comp h1).mul_const Rval
  rw [rexp_zero, one_mul] at hlim
  exact ge_of_tendsto hlim (Filter.eventually_atTop.mpr ⟨0, fun n _ => hfor_eps (1 / ((n : ℝ) + 1)) (by positivity)⟩)

/-! ## Section 6C: Finite-Block Mellin Operator and Hadamard `κ`-Growth Bound -/

/-- Hermitian inner product on `Fin m → Fin d → C2`. -/
def cVecInner {m d : ℕ} (u v : Fin m → Fin d → C2) : C2 :=
  ∑ a : Fin m, ∑ r : Fin d, (u a r).conj * v a r

/-- Squared Euclidean norm on `Fin m → Fin d → C2`. -/
def cVecNormSq {m d : ℕ} (u : Fin m → Fin d → C2) : ℝ :=
  ∑ a : Fin m, ∑ r : Fin d, (u a r).normSq

/-- Euclidean norm on `Fin m → Fin d → C2`. -/
noncomputable def cVecNorm {m d : ℕ} (u : Fin m → Fin d → C2) : ℝ :=
  Real.sqrt (cVecNormSq u)

lemma cVecNormSq_nonneg {m d : ℕ} (u : Fin m → Fin d → C2) : 0 ≤ cVecNormSq u :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => C2.normSq_nonneg _

lemma cVecNorm_nonneg {m d : ℕ} (u : Fin m → Fin d → C2) : 0 ≤ cVecNorm u :=
  Real.sqrt_nonneg _

lemma cVecNorm_sq {m d : ℕ} (u : Fin m → Fin d → C2) : (cVecNorm u) ^ 2 = cVecNormSq u :=
  Real.sq_sqrt (cVecNormSq_nonneg u)

/-- Cauchy-Schwarz inequality on `Fin m → Fin d → C2`. -/
lemma cVecInner_norm_le {m d : ℕ} (u v : Fin m → Fin d → C2) :
    (cVecInner u v).norm ≤ cVecNorm u * cVecNorm v := by
  have h1 : (cVecInner u v).norm ≤ ∑ p : Fin m × Fin d, (u p.1 p.2).norm * (v p.1 p.2).norm := by
    unfold cVecInner
    rw [Fintype.sum_prod_type]
    refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun a _ => ?_)
    refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun r _ => ?_)
    rw [C2.norm_mul, C2.norm_conj]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun p : Fin m × Fin d => (u p.1 p.2).norm) (fun p : Fin m × Fin d => (v p.1 p.2).norm)
  have hu : ∑ p : Fin m × Fin d, (u p.1 p.2).norm ^ 2 = cVecNormSq u := by
    rw [Fintype.sum_prod_type]; unfold cVecNormSq
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun r _ => C2.norm_sq _
  have hv : ∑ p : Fin m × Fin d, (v p.1 p.2).norm ^ 2 = cVecNormSq v := by
    rw [Fintype.sum_prod_type]; unfold cVecNormSq
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun r _ => C2.norm_sq _
  rw [hu, hv] at hcs
  have h2 : ∑ p : Fin m × Fin d, (u p.1 p.2).norm * (v p.1 p.2).norm ≤ cVecNorm u * cVecNorm v := by
    have hnn : 0 ≤ ∑ p : Fin m × Fin d, (u p.1 p.2).norm * (v p.1 p.2).norm :=
      Finset.sum_nonneg fun p _ => mul_nonneg (C2.norm_nonneg _) (C2.norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq hnn, Real.sqrt_mul (cVecNormSq_nonneg u)] at hsqrt
    exact hsqrt
  exact le_trans h1 h2

lemma cVecNorm_add_le {m d : ℕ} (u v : Fin m → Fin d → C2) :
    cVecNorm (fun a r => u a r + v a r) ≤ cVecNorm u + cVecNorm v := by
  have hsum_cross : ∑ p : Fin m × Fin d, (u p.1 p.2).norm * (v p.1 p.2).norm ≤
      cVecNorm u * cVecNorm v := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun p : Fin m × Fin d => (u p.1 p.2).norm) (fun p : Fin m × Fin d => (v p.1 p.2).norm)
    have hu : ∑ p : Fin m × Fin d, (u p.1 p.2).norm ^ 2 = cVecNormSq u := by
      rw [Fintype.sum_prod_type]; unfold cVecNormSq
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun r _ => C2.norm_sq _
    have hv : ∑ p : Fin m × Fin d, (v p.1 p.2).norm ^ 2 = cVecNormSq v := by
      rw [Fintype.sum_prod_type]; unfold cVecNormSq
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun r _ => C2.norm_sq _
    rw [hu, hv] at hcs
    have hnn : 0 ≤ ∑ p : Fin m × Fin d, (u p.1 p.2).norm * (v p.1 p.2).norm :=
      Finset.sum_nonneg fun p _ => mul_nonneg (C2.norm_nonneg _) (C2.norm_nonneg _)
    have hsqrt := Real.sqrt_le_sqrt hcs
    rwa [Real.sqrt_sq hnn, Real.sqrt_mul (cVecNormSq_nonneg u)] at hsqrt
  have hsq : cVecNormSq (fun a r => u a r + v a r) ≤ (cVecNorm u + cVecNorm v) ^ 2 := by
    have hpt : ∀ a r, (u a r + v a r).normSq ≤
        (u a r).normSq + (v a r).normSq + 2 * ((u a r).norm * (v a r).norm) := by
      intro a r
      have h1 := pow_le_pow_left₀ (C2.norm_nonneg _) (C2.norm_add_le (u a r) (v a r)) 2
      rw [C2.norm_sq, add_sq, C2.norm_sq, C2.norm_sq] at h1
      linarith
    have hsum1 : cVecNormSq (fun a r => u a r + v a r) ≤
        cVecNormSq u + cVecNormSq v + 2 * ∑ p : Fin m × Fin d, (u p.1 p.2).norm * (v p.1 p.2).norm := by
      unfold cVecNormSq
      rw [Fintype.sum_prod_type, Finset.mul_sum]
      simp_rw [Finset.mul_sum]
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun a _ => ?_
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun r _ => hpt a r
    rw [add_sq, cVecNorm_sq, cVecNorm_sq]
    linarith
  calc cVecNorm (fun a r => u a r + v a r)
    ≤ Real.sqrt ((cVecNorm u + cVecNorm v) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = cVecNorm u + cVecNorm v := Real.sqrt_sq (add_nonneg (cVecNorm_nonneg u) (cVecNorm_nonneg v))

lemma cVecNorm_sub_ge {m d : ℕ} (u v : Fin m → Fin d → C2) :
    cVecNorm u - cVecNorm v ≤ cVecNorm (fun a r => u a r - v a r) := by
  have h := cVecNorm_add_le (fun a r => u a r - v a r) v
  have heq : (fun a r => u a r - v a r + v a r) = u := by
    funext a r; exact sub_add_cancel _ _
  rw [heq] at h
  linarith

lemma cVecNorm_real_mul {m d : ℕ} (c : ℝ) (v : Fin m → Fin d → C2) :
    cVecNorm (fun a r => C2.ofReal c * v a r) = |c| * cVecNorm v := by
  have hsq : cVecNormSq (fun a r => C2.ofReal c * v a r) = c ^ 2 * cVecNormSq v := by
    unfold cVecNormSq
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [C2.normSq_mul]
    simp [C2.normSq, C2.ofReal]
  unfold cVecNorm
  rw [hsq, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

/-- Time index `t_a = k₀ + a + 1 ≥ 1` on the finite block `[k₀, k₀ + m)`. -/
def tVal (k₀ a : ℕ) : ℝ := ((k₀ + a + 1 : ℕ) : ℝ)

lemma tVal_pos (k₀ a : ℕ) : 0 < tVal k₀ a := by
  unfold tVal; positivity

/-- Finite-block Mellin operator `S_λ(s)` on `Fin m → Fin d → C2`:
`(S_λ(s) v)_a = ∑_{b < a} (t_b / t_a)^s K_λ(k₀ + a, k₀ + b) v_b`. -/
noncomputable def S_op {d : ℕ} (alg : NonAdaptiveAlgorithm d) (lam : ℝ)
    (k₀ m : ℕ) (s : C2) (v : Fin m → Fin d → C2) : Fin m → Fin d → C2 :=
  fun a i =>
    ∑ b : Fin m,
      if b.1 < a.1 then
        cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
          ∑ r : Fin d, C2.ofReal (K_mat alg lam (k₀ + a.1) (k₀ + b.1) i r) * v b r
      else 0

/-- Exact finite-block inverse identity from `K_mat_resolvent_kappa`:
for `w = v + (κ - 1) S_μ(s) v`, we have `w - (1 - 1/κ) S_L(s) w = v` identically! -/
lemma S_op_inverse_identity {d : ℕ} (alg : NonAdaptiveAlgorithm d) {μ L : ℝ}
    (hμ : 0 < μ) (hL : 0 < L) (k₀ m : ℕ) (s : C2) (v : Fin m → Fin d → C2) :
    let κ : ℝ := L / μ
    let w : Fin m → Fin d → C2 := fun a i => v a i + C2.ofReal (κ - 1) * S_op alg μ k₀ m s v a i
    ∀ a i, w a i - C2.ofReal (1 - 1 / κ) * S_op alg L k₀ m s w a i = v a i := by
  intro κ w a i
  have hκ_pos : 0 < κ := div_pos hL hμ
  -- First prove `S_L (v + (κ - 1) S_μ v) = S_L v + (κ - 1) S_L (S_μ v)`
  have hlin : S_op alg L k₀ m s w a i =
      S_op alg L k₀ m s v a i + C2.ofReal (κ - 1) * S_op alg L k₀ m s (S_op alg μ k₀ m s v) a i := by
    conv_lhs => rw [S_op]
    conv_rhs =>
      arg 1; rw [S_op]
    conv_rhs =>
      arg 2; arg 2; rw [S_op]
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun b _ => ?_
    by_cases hba : b.1 < a.1
    · simp only [hba, ↓reduceIte, w]
      have hinner : ∑ r : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + b.1) i r) *
            (v b r + C2.ofReal (κ - 1) * S_op alg μ k₀ m s v b r) =
          (∑ r : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + b.1) i r) * v b r) +
          C2.ofReal (κ - 1) *
            ∑ r : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + b.1) i r) * S_op alg μ k₀ m s v b r := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun r _ => by ring
      rw [hinner]; ring
    · simp only [hba, ↓reduceIte, mul_zero, add_zero]
  -- Compute `S_L (S_μ v) a i` using `cpowa_mul_base` and block restriction of `K_L * K_μ`
  have hcomp : S_op alg L k₀ m s (S_op alg μ k₀ m s v) a i =
      ∑ b : Fin m, if b.1 < a.1 then
        cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
          ∑ r : Fin d, C2.ofReal ((∑ n ∈ Finset.range (k₀ + a.1),
            K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r
      else 0 := by
    unfold S_op
    -- Expand double sum over `c < a` and `b < c`
    have hstep1 : ∀ c : Fin m,
        (if c.1 < a.1 then cpowa (tVal k₀ c.1 / tVal k₀ a.1) s *
          ∑ p : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
            ∑ b : Fin m, if b.1 < c.1 then cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
              ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r) * v b r else 0 else 0) =
        ∑ b : Fin m, if b.1 < a.1 then
          cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
            ∑ r : Fin d, (if c.1 < a.1 ∧ b.1 < c.1 then
              C2.ofReal ((K_mat alg L (k₀ + a.1) (k₀ + c.1) * K_mat alg μ (k₀ + c.1) (k₀ + b.1)) i r)
            else 0) * v b r
        else 0 := by
      intro c
      by_cases hca : c.1 < a.1
      · simp only [hca, true_and, ↓reduceIte]
        -- Push `p` sum inside `b` sum
        have hswap_p : ∑ p : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
              ∑ b : Fin m, (if b.1 < c.1 then cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r) * v b r else 0) =
            ∑ b : Fin m, if b.1 < c.1 then cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
              ∑ r : Fin d, C2.ofReal ((K_mat alg L (k₀ + a.1) (k₀ + c.1) *
                K_mat alg μ (k₀ + c.1) (k₀ + b.1)) i r) * v b r else 0 := by
          have hdist_b : ∀ p : Fin d,
              C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
                ∑ b : Fin m, (if b.1 < c.1 then cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                  ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r) * v b r else 0) =
              ∑ b : Fin m, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
                (if b.1 < c.1 then cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                  ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r) * v b r else 0) :=
            fun p => Finset.mul_sum _ _ _
          simp_rw [hdist_b]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun b _ => ?_
          by_cases hbc : b.1 < c.1
          · simp only [hbc, ↓reduceIte]
            have hpull : ∑ p : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
                  (cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                    ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r) * v b r) =
                cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                  ∑ r : Fin d, (∑ p : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
                    C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r)) * v b r := by
              rw [Finset.mul_sum]
              have hleft : ∀ p : Fin d,
                  C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
                    (cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                      ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r) * v b r) =
                  ∑ r : Fin d, cpowa (tVal k₀ b.1 / tVal k₀ c.1) s *
                    ((C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + c.1) i p) *
                      C2.ofReal (K_mat alg μ (k₀ + c.1) (k₀ + b.1) p r)) * v b r) := by
                intro p; rw [Finset.mul_sum, Finset.mul_sum]
                refine Finset.sum_congr rfl fun r _ => by ring
              simp_rw [hleft]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun r _ => ?_
              rw [Finset.sum_mul, Finset.mul_sum]
            rw [hpull]
            congr 1
            refine Finset.sum_congr rfl fun r _ => ?_
            congr 1
            rw [Matrix.mul_apply]
            have hsum_real : ∀ (f : Fin d → ℝ), C2.ofReal (∑ p : Fin d, f p) = ∑ p : Fin d, C2.ofReal (f p) := by
              intro f; ext
              · simp [C2.sum_re]
              · simp [C2.sum_im]
            rw [hsum_real]
            refine Finset.sum_congr rfl fun p _ => (C2.ofReal_mul _ _).symm
          · simp only [hbc, ↓reduceIte, mul_zero, Finset.sum_const_zero]
        rw [hswap_p, Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => ?_
        by_cases hbc : b.1 < c.1
        · have hba : b.1 < a.1 := lt_trans hbc hca
          simp only [hbc, hba, ↓reduceIte]
          rw [← mul_assoc, ← cpowa_mul_base (div_pos (tVal_pos k₀ c.1) (tVal_pos k₀ a.1))
            (div_pos (tVal_pos k₀ b.1) (tVal_pos k₀ c.1))]
          have hfrac : (tVal k₀ c.1 / tVal k₀ a.1) * (tVal k₀ b.1 / tVal k₀ c.1) =
              tVal k₀ b.1 / tVal k₀ a.1 := by
            field_simp [(tVal_pos k₀ c.1).ne']
          rw [hfrac]
        · by_cases hba : b.1 < a.1 <;> simp [hbc, hba]
      · simp only [hca, false_and, ↓reduceIte, zero_mul, Finset.sum_const_zero, mul_zero, ite_self]
    simp_rw [hstep1]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    by_cases hba : b.1 < a.1
    · simp only [hba, ↓reduceIte]
      rw [← Finset.mul_sum]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [← Finset.sum_mul]
      congr 1
      have hsum_real : ∀ (f : Fin m → ℝ),
          ∑ c : Fin m, (if c.1 < a.1 ∧ b.1 < c.1 then C2.ofReal (f c) else 0) =
          C2.ofReal (∑ c : Fin m, if c.1 < a.1 ∧ b.1 < c.1 then f c else 0) := by
        intro f; ext
        · simp only [C2.sum_re, C2.ofReal_re]
          refine Finset.sum_congr rfl fun c _ => by split_ifs <;> rfl
        · simp only [C2.sum_im, C2.ofReal_im]
          exact Finset.sum_eq_zero fun c _ => by split_ifs <;> rfl
      rw [hsum_real]
      congr 1
      -- Show `∑ c : Fin m, if c < a ∧ b < c then (K_L * K_μ) i r else 0 = (∑ n < k₀ + a, K_L * K_μ) i r`
      rw [Matrix.sum_apply, ← Finset.sum_filter]
      have hfilt_rhs : ∑ n ∈ Finset.range (k₀ + a.1),
            (K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r =
          ∑ n ∈ (Finset.range (k₀ + a.1)).filter (fun n => k₀ + b.1 < n),
            (K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r := by
        symm
        refine Finset.sum_subset (Finset.filter_subset _ _) fun n hn hnot => ?_
        have hle : n ≤ k₀ + b.1 := by
          simp only [Finset.mem_filter, hn, true_and, not_lt] at hnot; exact hnot
        rw [K_mat_eq_zero_of_le alg μ hle, Matrix.mul_zero, Matrix.zero_apply]
      rw [hfilt_rhs]
      refine Finset.sum_bij (fun (c : Fin m) _ => k₀ + c.1) ?_ ?_ ?_ ?_
      · intro c hc
        dsimp only
        have hcb := (Finset.mem_filter.mp hc).2
        exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), by omega⟩
      · intro c₁ _ c₂ _ h
        dsimp only at h; exact Fin.ext (by omega)
      · intro n hn
        rcases Finset.mem_filter.mp hn with ⟨hn1, hn2⟩
        have hlt : n < k₀ + a.1 := Finset.mem_range.mp hn1
        refine ⟨⟨n - k₀, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, ?_⟩
        dsimp only; omega
      · intro c _; rfl
    · simp [hba]
  -- Substitute `hlin` and `hcomp`, and apply `K_mat_resolvent_kappa`!
  rw [hlin, hcomp]
  have hcombine : C2.ofReal (κ - 1) * S_op alg μ k₀ m s v a i -
      C2.ofReal (1 - 1 / κ) * (S_op alg L k₀ m s v a i +
        C2.ofReal (κ - 1) * ∑ b : Fin m, if b.1 < a.1 then
          cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
            ∑ r : Fin d, C2.ofReal ((∑ n ∈ Finset.range (k₀ + a.1),
              K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r else 0) = 0 := by
    unfold S_op
    have hfactor : ∀ (c₁ c₂ c₃ : ℝ) (x y z : C2),
        C2.ofReal c₁ * x - C2.ofReal c₂ * (y + C2.ofReal c₃ * z) =
        C2.ofReal c₁ * x - C2.ofReal c₂ * y - C2.ofReal (c₂ * c₃) * z := by
      intro c₁ c₂ c₃ x y z; rw [C2.ofReal_mul]; ring
    rw [hfactor, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_eq_zero fun b _ => ?_
    by_cases hba : b.1 < a.1
    · simp only [hba, ↓reduceIte]
      have hcoeff_sum :
          C2.ofReal (κ - 1) * (cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
            ∑ r : Fin d, C2.ofReal (K_mat alg μ (k₀ + a.1) (k₀ + b.1) i r) * v b r) -
          C2.ofReal (1 - 1 / κ) * (cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
            ∑ r : Fin d, C2.ofReal (K_mat alg L (k₀ + a.1) (k₀ + b.1) i r) * v b r) -
          C2.ofReal ((1 - 1 / κ) * (κ - 1)) * (cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
            ∑ r : Fin d, C2.ofReal ((∑ n ∈ Finset.range (k₀ + a.1),
              K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r) =
          cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
            ∑ r : Fin d, C2.ofReal ((κ - 1) * K_mat alg μ (k₀ + a.1) (k₀ + b.1) i r -
              (1 - 1 / κ) * K_mat alg L (k₀ + a.1) (k₀ + b.1) i r -
              ((1 - 1 / κ) * (κ - 1)) * (∑ n ∈ Finset.range (k₀ + a.1),
                K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r := by
        simp_rw [← mul_assoc, Finset.mul_sum]
        rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun r _ => ?_
        have hsub1 : ∀ x y : ℝ, C2.ofReal (x - y) = C2.ofReal x - C2.ofReal y := by
          intro x y; ext <;> simp [C2.ofReal]
        simp only [hsub1, C2.ofReal_mul]
        ring
      rw [hcoeff_sum]
      have hzero_r : ∀ r : Fin d,
          (κ - 1) * K_mat alg μ (k₀ + a.1) (k₀ + b.1) i r -
          (1 - 1 / κ) * K_mat alg L (k₀ + a.1) (k₀ + b.1) i r -
          ((1 - 1 / κ) * (κ - 1)) * (∑ n ∈ Finset.range (k₀ + a.1),
            K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r = 0 := by
        intro r
        have hres := congrFun (congrFun (K_mat_resolvent_kappa alg hμ hL (k₀ + a.1) (k₀ + b.1)).1 i) r
        simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] at hres
        have h1 : κ - 1 = (1 - 1 / κ) * κ := by field_simp [hκ_pos.ne']
        rw [h1] at hres ⊢
        linear_combination (1 - 1 / κ) * hres
      have hsum0 : ∑ r : Fin d, C2.ofReal ((κ - 1) * K_mat alg μ (k₀ + a.1) (k₀ + b.1) i r -
            (1 - 1 / κ) * K_mat alg L (k₀ + a.1) (k₀ + b.1) i r -
            ((1 - 1 / κ) * (κ - 1)) * (∑ n ∈ Finset.range (k₀ + a.1),
              K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r = 0 := by
        refine Finset.sum_eq_zero fun r _ => ?_
        rw [hzero_r r]
        have h0 : C2.ofReal 0 = 0 := by ext <;> simp [C2.ofReal]
        rw [h0, zero_mul]
      rw [hsum0, mul_zero]
    · simp [hba]
  dsimp only [w]
  calc
    v a i + C2.ofReal (κ - 1) * S_op alg μ k₀ m s v a i -
        C2.ofReal (1 - 1 / κ) * (S_op alg L k₀ m s v a i +
          C2.ofReal (κ - 1) * ∑ b : Fin m, if b.1 < a.1 then
            cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
              ∑ r : Fin d, C2.ofReal ((∑ n ∈ Finset.range (k₀ + a.1),
                K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r else 0)
      = v a i + (C2.ofReal (κ - 1) * S_op alg μ k₀ m s v a i -
          C2.ofReal (1 - 1 / κ) * (S_op alg L k₀ m s v a i +
            C2.ofReal (κ - 1) * ∑ b : Fin m, if b.1 < a.1 then
              cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
                ∑ r : Fin d, C2.ofReal ((∑ n ∈ Finset.range (k₀ + a.1),
                  K_mat alg L (k₀ + a.1) n * K_mat alg μ n (k₀ + b.1)) i r) * v b r else 0)) := by ring
    _ = v a i + 0 := by rw [hcombine]
    _ = v a i := add_zero _

/-- Uniform operator-norm bound for the Mellin operator `S_λ(s)` on `Re(s) > 0`:
`‖S_λ(s) v‖² ≤ (V * d / (2 * Re(s))) * ‖v‖²`. -/
lemma S_op_normSq_le {d : ℕ} (alg : NonAdaptiveAlgorithm d) {lam V : ℝ}
    (hV : 0 ≤ V) (k₀ m : ℕ) {s : C2} (hs : 0 < s.re)
    (hv : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (v : Fin m → Fin d → C2) :
    cVecNormSq (S_op alg lam k₀ m s v) ≤ (V * (d : ℝ) / (2 * s.re)) * cVecNormSq v := by
  let σ : ℝ := s.re
  -- Step 1: for each `(a, i)`, apply Cauchy-Schwarz over `(b, r)` with `b < a`
  have hrow_a : ∀ a : Fin m,
      ∑ i : Fin d, (S_op alg lam k₀ m s v a i).normSq ≤
        (V * (d : ℝ) / tVal k₀ a.1) *
          ∑ b : Fin m, if b.1 < a.1 then
            rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq
          else 0 := by
    intro a
    have hpt_i : ∀ i : Fin d,
        (S_op alg lam k₀ m s v a i).normSq ≤
          (∑ b : Fin m, if b.1 < a.1 then ∑ r : Fin d, (K_mat alg lam (k₀ + a.1) (k₀ + b.1) i r) ^ 2 else 0) *
          (∑ b : Fin m, if b.1 < a.1 then
            rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq else 0) := by
      intro i
      let A : Fin m × Fin d → ℝ := fun p =>
        if p.1.1 < a.1 then |K_mat alg lam (k₀ + a.1) (k₀ + p.1.1) i p.2| else 0
      let B : Fin m × Fin d → ℝ := fun p =>
        if p.1.1 < a.1 then rpowa (tVal k₀ p.1.1 / tVal k₀ a.1) σ * (v p.1 p.2).norm else 0
      have htri : (S_op alg lam k₀ m s v a i).norm ≤ ∑ p : Fin m × Fin d, A p * B p := by
        unfold S_op
        rw [Fintype.sum_prod_type]
        refine le_trans (C2.norm_sum_le _ _) (Finset.sum_le_sum fun b _ => ?_)
        by_cases hba : b.1 < a.1
        · simp only [hba, ↓reduceIte, A, B]
          rw [C2.norm_mul, cNorm_cpowa]
          refine le_trans (mul_le_mul_of_nonneg_left (C2.norm_sum_le _ _) (rpowa_pos _ _).le) ?_
          rw [Finset.mul_sum]
          refine Finset.sum_le_sum fun r _ => ?_
          rw [C2.norm_mul, C2.norm_ofReal]
          exact le_of_eq (by ring)
        · simp only [hba, ↓reduceIte, C2.norm_zero, A, B, mul_zero, Finset.sum_const_zero, le_rfl]
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ A B
      have hsqA : ∑ p : Fin m × Fin d, (A p) ^ 2 =
          ∑ b : Fin m, if b.1 < a.1 then ∑ r : Fin d, (K_mat alg lam (k₀ + a.1) (k₀ + b.1) i r) ^ 2 else 0 := by
        rw [Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun b _ => ?_
        by_cases hba : b.1 < a.1
        · simp only [hba, ↓reduceIte, A, sq_abs]
        · simp only [hba, ↓reduceIte, A, zero_pow (by norm_num : 2 ≠ 0), Finset.sum_const_zero]
      have hsqB : ∑ p : Fin m × Fin d, (B p) ^ 2 =
          ∑ b : Fin m, if b.1 < a.1 then
            rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq else 0 := by
        rw [Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun b _ => ?_
        by_cases hba : b.1 < a.1
        · simp only [hba, ↓reduceIte, B, mul_pow, C2.norm_sq]
          rw [← Finset.mul_sum]
          congr 1
          rw [sq, ← rpowa_add, show σ + σ = 2 * σ by ring]
        · simp only [hba, ↓reduceIte, B, zero_pow (by norm_num : 2 ≠ 0), Finset.sum_const_zero]
      rw [← C2.norm_sq]
      calc (S_op alg lam k₀ m s v a i).norm ^ 2
        ≤ (∑ p : Fin m × Fin d, A p * B p) ^ 2 := pow_le_pow_left₀ (C2.norm_nonneg _) htri 2
        _ ≤ (∑ p : Fin m × Fin d, (A p) ^ 2) * ∑ p : Fin m × Fin d, (B p) ^ 2 := hcs
        _ = _ := by rw [hsqA, hsqB]
    have hsum_i := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hpt_i i
    rw [← Finset.sum_mul] at hsum_i
    have hfrob_eq : ∑ i : Fin d, ∑ b : Fin m,
          (if b.1 < a.1 then ∑ r : Fin d, (K_mat alg lam (k₀ + a.1) (k₀ + b.1) i r) ^ 2 else 0) =
        ∑ b : Fin m, if b.1 < a.1 then frobSq (K_mat alg lam (k₀ + a.1) (k₀ + b.1)) else 0 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun b _ => ?_
      by_cases hba : b.1 < a.1
      · simp only [hba, ↓reduceIte]; rfl
      · simp [hba]
    have hfrob_le : ∑ b : Fin m, (if b.1 < a.1 then frobSq (K_mat alg lam (k₀ + a.1) (k₀ + b.1)) else 0) ≤
        V * (d : ℝ) / tVal k₀ a.1 := by
      rw [← Finset.sum_filter]
      have hsub : ∑ b ∈ Finset.univ.filter (fun b : Fin m => b.1 < a.1),
            frobSq (K_mat alg lam (k₀ + a.1) (k₀ + b.1)) ≤
          ∑ j ∈ Finset.range (k₀ + a.1), frobSq (K_mat alg lam (k₀ + a.1) j) := by
        let g : Fin m → ℕ := fun b => k₀ + b.1
        have hinj : ∀ b₁ ∈ Finset.univ.filter (fun b : Fin m => b.1 < a.1),
            ∀ b₂ ∈ Finset.univ.filter (fun b : Fin m => b.1 < a.1), g b₁ = g b₂ → b₁ = b₂ := by
          intro b₁ _ b₂ _ h; dsimp only [g] at h; exact Fin.ext (by omega)
        have hmaps : (Finset.univ.filter (fun b : Fin m => b.1 < a.1)).image g ⊆ Finset.range (k₀ + a.1) := by
          rw [Finset.image_subset_iff]
          intro b hb; have hba := (Finset.mem_filter.mp hb).2
          exact Finset.mem_range.mpr (by dsimp only [g]; omega)
        have himg : ∑ b ∈ Finset.univ.filter (fun b : Fin m => b.1 < a.1),
              frobSq (K_mat alg lam (k₀ + a.1) (k₀ + b.1)) =
            ∑ j ∈ (Finset.univ.filter (fun b : Fin m => b.1 < a.1)).image g,
              frobSq (K_mat alg lam (k₀ + a.1) j) := by
          rw [Finset.sum_image (fun b₁ hb₁ b₂ hb₂ h => hinj b₁ hb₁ b₂ hb₂ h)]
        rw [himg]
        exact Finset.sum_le_sum_of_subset_of_nonneg hmaps (fun _ _ _ => frobSq_nonneg _)
      have hvk := hv (k₀ + a.1) (Nat.le_add_right k₀ a.1)
      have ht_eq : ((k₀ + a.1 : ℕ) : ℝ) + 1 = tVal k₀ a.1 := by unfold tVal; push_cast; ring
      rw [ht_eq] at hvk
      exact le_trans hsub hvk
    have hB_nn : 0 ≤ ∑ b : Fin m, if b.1 < a.1 then
        rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq else 0 := by
      refine Finset.sum_nonneg fun b _ => ?_
      split_ifs
      · exact mul_nonneg (rpowa_pos _ _).le (Finset.sum_nonneg fun _ _ => C2.normSq_nonneg _)
      · exact le_rfl
    rw [hfrob_eq] at hsum_i
    exact le_trans hsum_i (mul_le_mul_of_nonneg_right hfrob_le hB_nn)
  -- Step 2: sum over `a : Fin m`, swap sums `a ↔ b`, apply `sum_Ico_rpowa_le`!
  unfold cVecNormSq
  refine le_trans (Finset.sum_le_sum fun a _ => hrow_a a) ?_
  have hswap : ∑ a : Fin m, (V * (d : ℝ) / tVal k₀ a.1) *
        (∑ b : Fin m, if b.1 < a.1 then
          rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq else 0) =
      V * (d : ℝ) * ∑ b : Fin m, (∑ r : Fin d, (v b r).normSq) *
        (rpowa (tVal k₀ b.1) (2 * σ) *
          ∑ a : Fin m, if b.1 < a.1 then rpowa (tVal k₀ a.1) (-1 - 2 * σ) else 0) := by
    have hsplit_pow : ∀ (a b : Fin m),
        (1 / tVal k₀ a.1) * rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) =
          rpowa (tVal k₀ b.1) (2 * σ) * rpowa (tVal k₀ a.1) (-1 - 2 * σ) := by
      intro a b
      have hta := tVal_pos k₀ a.1
      have htb := tVal_pos k₀ b.1
      unfold rpowa
      rw [rlog_div htb hta, ← rexp_add]
      have hinv : 1 / tVal k₀ a.1 = rexp (-rlog (tVal k₀ a.1)) := by
        rw [rexp_neg, rexp_rlog hta, one_div]
      rw [hinv, ← rexp_add]
      congr 1; ring
    have hpull : ∀ a : Fin m,
        (V * (d : ℝ) / tVal k₀ a.1) *
          (∑ b : Fin m, if b.1 < a.1 then
            rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq else 0) =
        V * (d : ℝ) * ∑ b : Fin m, if b.1 < a.1 then
          (∑ r : Fin d, (v b r).normSq) * (rpowa (tVal k₀ b.1) (2 * σ) * rpowa (tVal k₀ a.1) (-1 - 2 * σ)) else 0 := by
      intro a
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      by_cases hba : b.1 < a.1
      · simp only [hba, ↓reduceIte]
        have hsp := hsplit_pow a b
        calc V * (d : ℝ) / tVal k₀ a.1 * (rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ) * ∑ r : Fin d, (v b r).normSq)
          = V * (d : ℝ) * ((∑ r : Fin d, (v b r).normSq) *
              ((1 / tVal k₀ a.1) * rpowa (tVal k₀ b.1 / tVal k₀ a.1) (2 * σ))) := by ring
          _ = V * (d : ℝ) * ((∑ r : Fin d, (v b r).normSq) *
              (rpowa (tVal k₀ b.1) (2 * σ) * rpowa (tVal k₀ a.1) (-1 - 2 * σ))) := by rw [hsp]
      · simp [hba]
    simp_rw [hpull]
    rw [← Finset.mul_sum, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    by_cases hba : b.1 < a.1 <;> simp [hba]
  rw [hswap]
  have htele_b : ∀ b : Fin m,
      rpowa (tVal k₀ b.1) (2 * σ) *
        (∑ a : Fin m, if b.1 < a.1 then rpowa (tVal k₀ a.1) (-1 - 2 * σ) else 0) ≤ 1 / (2 * σ) := by
    intro b
    let n₀ : ℕ := k₀ + b.1 + 1
    have hn₀ : 1 ≤ n₀ := by omega
    have hsum_eq : ∑ a : Fin m, (if b.1 < a.1 then rpowa (tVal k₀ a.1) (-1 - 2 * σ) else 0) =
        ∑ n ∈ Finset.Ico (n₀ + 1) (k₀ + m + 1), rpowa (n : ℝ) (-1 - 2 * σ) := by
      rw [← Finset.sum_filter]
      refine Finset.sum_bij (fun (a : Fin m) _ => k₀ + a.1 + 1) ?_ ?_ ?_ ?_
      · intro a ha; dsimp only
        have hba := (Finset.mem_filter.mp ha).2
        exact Finset.mem_Ico.mpr ⟨by omega, by omega⟩
      · intro a₁ _ a₂ _ h; dsimp only at h; exact Fin.ext (by omega)
      · intro n hn
        rcases Finset.mem_Ico.mp hn with ⟨h1, h2⟩
        refine ⟨⟨n - k₀ - 1, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, ?_⟩
        dsimp only; omega
      · intro a _; rfl
    rw [hsum_eq]
    have hbound := sum_Ico_rpowa_le hn₀ hs (k₀ + m + 1)
    have hcancel : rpowa (n₀ : ℝ) (2 * σ) * (rpowa (n₀ : ℝ) (-2 * σ) / (2 * σ)) = 1 / (2 * σ) := by
      have h1 : rpowa (n₀ : ℝ) (2 * σ) * rpowa (n₀ : ℝ) (-2 * σ) = 1 := by
        rw [← rpowa_add, show 2 * σ + -2 * σ = 0 by ring, rpowa_zero_exp]
      calc rpowa (n₀ : ℝ) (2 * σ) * (rpowa (n₀ : ℝ) (-2 * σ) / (2 * σ))
        = (rpowa (n₀ : ℝ) (2 * σ) * rpowa (n₀ : ℝ) (-2 * σ)) / (2 * σ) := by ring
        _ = 1 / (2 * σ) := by rw [h1]
    have ht_n0 : tVal k₀ b.1 = (n₀ : ℝ) := rfl
    rw [ht_n0]
    calc rpowa (n₀ : ℝ) (2 * σ) * ∑ n ∈ Finset.Ico (n₀ + 1) (k₀ + m + 1), rpowa (n : ℝ) (-1 - 2 * σ)
      ≤ rpowa (n₀ : ℝ) (2 * σ) * (rpowa (n₀ : ℝ) (-2 * σ) / (2 * σ)) :=
          mul_le_mul_of_nonneg_left hbound (rpowa_pos _ _).le
      _ = 1 / (2 * σ) := hcancel
  have hsum_final : ∑ b : Fin m, (∑ r : Fin d, (v b r).normSq) *
        (rpowa (tVal k₀ b.1) (2 * σ) *
          ∑ a : Fin m, if b.1 < a.1 then rpowa (tVal k₀ a.1) (-1 - 2 * σ) else 0) ≤
      (1 / (2 * σ)) * ∑ b : Fin m, ∑ r : Fin d, (v b r).normSq := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun b _ => ?_
    rw [mul_comm (1 / (2 * σ))]
    exact mul_le_mul_of_nonneg_left (htele_b b) (Finset.sum_nonneg fun _ _ => C2.normSq_nonneg _)
  calc V * (d : ℝ) * ∑ b : Fin m, (∑ r : Fin d, (v b r).normSq) *
        (rpowa (tVal k₀ b.1) (2 * σ) *
          ∑ a : Fin m, if b.1 < a.1 then rpowa (tVal k₀ a.1) (-1 - 2 * σ) else 0)
    ≤ V * (d : ℝ) * ((1 / (2 * σ)) * ∑ b : Fin m, ∑ r : Fin d, (v b r).normSq) :=
        mul_le_mul_of_nonneg_left hsum_final (mul_nonneg hV (Nat.cast_nonneg d))
    _ = V * (d : ℝ) / (2 * σ) * ∑ b : Fin m, ∑ r : Fin d, (v b r).normSq := by ring

lemma S_op_norm_le {d : ℕ} (alg : NonAdaptiveAlgorithm d) {lam V : ℝ}
    (hV : 0 ≤ V) (k₀ m : ℕ) {s : C2} (hs : 0 < s.re)
    (hv : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg lam k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (v : Fin m → Fin d → C2) :
    cVecNorm (S_op alg lam k₀ m s v) ≤ Real.sqrt (V * (d : ℝ) / (2 * s.re)) * cVecNorm v := by
  unfold cVecNorm
  rw [← Real.sqrt_mul (div_nonneg (mul_nonneg hV (Nat.cast_nonneg d)) (by linarith))]
  exact Real.sqrt_le_sqrt (S_op_normSq_le alg hV k₀ m hs hv v)

/-- Divergence of the shifted harmonic sum `∑ a : Fin m, 1 / (k₀ + a + 1)` as `m → ∞`. -/
lemma harmonicTail_diverges (k₀ : ℕ) (R : ℝ) :
    ∃ m : ℕ, 1 ≤ m ∧ R < ∑ a : Fin m, 1 / tVal k₀ a := by
  obtain ⟨p, hp⟩ := exists_nat_gt (2 * (R + (k₀ : ℝ)))
  refine ⟨2 ^ p, Nat.one_le_two_pow, ?_⟩
  have hsum_eq : ∑ a : Fin (2 ^ p), 1 / tVal k₀ a =
      ∑ n ∈ Finset.Ico k₀ (k₀ + 2 ^ p), 1 / ((n : ℝ) + 1) := by
    rw [Fin.sum_univ_eq_sum_range (fun a => 1 / tVal k₀ a)]
    refine Finset.sum_bij (fun a _ => k₀ + a) ?_ ?_ ?_ ?_
    · intro a ha; dsimp only; exact Finset.mem_Ico.mpr ⟨by omega, by have := Finset.mem_range.mp ha; omega⟩
    · intro a₁ _ a₂ _ h; dsimp only at h; omega
    · intro n hn
      rcases Finset.mem_Ico.mp hn with ⟨h1, h2⟩
      refine ⟨n - k₀, Finset.mem_range.mpr (by omega), ?_⟩; dsimp only; omega
    · intro a _; unfold tVal; push_cast; ring
  have hprefix : ∑ n ∈ Finset.range k₀, 1 / ((n : ℝ) + 1) ≤ (k₀ : ℝ) := by
    calc ∑ n ∈ Finset.range k₀, 1 / ((n : ℝ) + 1)
      ≤ ∑ _n ∈ Finset.range k₀, (1 : ℝ) := Finset.sum_le_sum fun n _ => by
          exact (div_le_one (by positivity : (0 : ℝ) < (n : ℝ) + 1)).mpr (by linarith [Nat.cast_nonneg (α := ℝ) n])
      _ = (k₀ : ℝ) := by simp
  have htotal : ∑ n ∈ Finset.range (2 ^ p), 1 / ((n : ℝ) + 1) ≤
      (∑ n ∈ Finset.range k₀, 1 / ((n : ℝ) + 1)) + ∑ n ∈ Finset.Ico k₀ (k₀ + 2 ^ p), 1 / ((n : ℝ) + 1) := by
    rw [Finset.sum_range_add_sum_Ico _ (Nat.le_add_right k₀ (2 ^ p))]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.le_add_left (2 ^ p) k₀))
      (fun n _ _ => by positivity)
  have horesme := harmonic_two_pow_ge p
  rw [hsum_eq]
  linarith

/-- Lower bound on the Mellin test function at `s = 1 / 2`:
`∑_{a < m} (1 / t_a) * ∑_{b < a} K_μ(k₀ + a, k₀ + b)_{0,0} ≥ Z_sq - 3 * (B + √(k₀ V d))`. -/
lemma mellin_test_at_half_ge {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ V B : ℝ} (hd : 0 < d) (hV : 0 ≤ V) (hB : 0 ≤ B) (k₀ m : ℕ)
    (hv_μ : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg μ k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (hb_μ : ∀ k ≥ k₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1)) :
    (∑ a : Fin m, 1 / tVal k₀ a) - 3 * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) ≤
      ∑ a : Fin m, (1 / tVal k₀ a) *
        ∑ b : Fin m, if b.1 < a.1 then K_mat alg μ (k₀ + a.1) (k₀ + b.1) ⟨0, hd⟩ ⟨0, hd⟩ else 0 := by
  let i0 : Fin d := ⟨0, hd⟩
  have hrow_a : ∀ a : Fin m,
      1 - (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / Real.sqrt (tVal k₀ a.1) ≤
        ∑ b : Fin m, if b.1 < a.1 then K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0 else 0 := by
    intro a
    have hta : 0 < tVal k₀ a.1 := tVal_pos k₀ a.1
    have ht_eq : ((k₀ + a.1 : ℕ) : ℝ) + 1 = tVal k₀ a.1 := by unfold tVal; push_cast; ring
    -- Split `1 - C_mat(k₀ + a)_{0,0} = ∑_{j < k₀} K + ∑_{b < a} K`
    have hC_id : (C_mat alg μ (k₀ + a.1)) i0 i0 =
        1 - ∑ j ∈ Finset.range (k₀ + a.1), K_mat alg μ (k₀ + a.1) j i0 i0 := by
      unfold C_mat
      rw [Matrix.sub_apply, Matrix.one_apply_eq, Matrix.sum_apply]
    have hsplit : ∑ j ∈ Finset.range (k₀ + a.1), K_mat alg μ (k₀ + a.1) j i0 i0 =
        (∑ j ∈ Finset.range k₀, K_mat alg μ (k₀ + a.1) j i0 i0) +
        ∑ b : Fin m, if b.1 < a.1 then K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0 else 0 := by
      rw [← Finset.sum_range_add_sum_Ico _ (Nat.le_add_right k₀ a.1)]
      congr 1
      rw [← Finset.sum_filter]
      symm
      refine Finset.sum_bij (fun (b : Fin m) _ => k₀ + b.1) ?_ ?_ ?_ ?_
      · intro b hb; dsimp only; have hba := (Finset.mem_filter.mp hb).2
        exact Finset.mem_Ico.mpr ⟨by omega, by omega⟩
      · intro b₁ _ b₂ _ h; dsimp only at h; exact Fin.ext (by omega)
      · intro j hj
        rcases Finset.mem_Ico.mp hj with ⟨h1, h2⟩
        refine ⟨⟨j - k₀, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, ?_⟩
        dsimp only; omega
      · intro b _; rfl
    -- Bound 1: `|C_mat(k₀ + a)_{0,0}| ≤ B / √(t_a)`
    have hC_bound : |(C_mat alg μ (k₀ + a.1)) i0 i0| ≤ B / Real.sqrt (tVal k₀ a.1) := by
      have hsq : ((C_mat alg μ (k₀ + a.1)) i0 i0) ^ 2 ≤ B ^ 2 / tVal k₀ a.1 := by
        have h1 : ((C_mat alg μ (k₀ + a.1)) i0 i0) ^ 2 ≤ frobSq (C_mat alg μ (k₀ + a.1)) := by
          unfold frobSq
          exact le_trans (Finset.single_le_sum (fun j _ => sq_nonneg _) (Finset.mem_univ i0))
            (Finset.single_le_sum (fun i _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ i0))
        have h2 := hb_μ (k₀ + a.1) (Nat.le_add_right k₀ a.1)
        rw [ht_eq] at h2
        exact le_trans h1 h2
      have hsqrt := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq_eq_abs, Real.sqrt_div (sq_nonneg B), Real.sqrt_sq hB] at hsqrt
    -- Bound 2: `|∑_{j < k₀} K_μ(k₀ + a, j)_{0,0}| ≤ √(k₀ V d) / √(t_a)`
    have hpref_bound : |∑ j ∈ Finset.range k₀, K_mat alg μ (k₀ + a.1) j i0 i0| ≤
        Real.sqrt ((k₀ : ℝ) * V * (d : ℝ)) / Real.sqrt (tVal k₀ a.1) := by
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range k₀)
        (fun _ => (1 : ℝ)) (fun j => K_mat alg μ (k₀ + a.1) j i0 i0)
      have hsq_le : (∑ j ∈ Finset.range k₀, K_mat alg μ (k₀ + a.1) j i0 i0) ^ 2 ≤
          ((k₀ : ℝ) * V * (d : ℝ)) / tVal k₀ a.1 := by
        have hsum_k : ∑ j ∈ Finset.range k₀, (K_mat alg μ (k₀ + a.1) j i0 i0) ^ 2 ≤
            V * (d : ℝ) / tVal k₀ a.1 := by
          have h1 : ∑ j ∈ Finset.range k₀, (K_mat alg μ (k₀ + a.1) j i0 i0) ^ 2 ≤
              ∑ j ∈ Finset.range k₀, frobSq (K_mat alg μ (k₀ + a.1) j) :=
            Finset.sum_le_sum fun j _ => by
              unfold frobSq
              exact le_trans (Finset.single_le_sum (fun r _ => sq_nonneg _) (Finset.mem_univ i0))
                (Finset.single_le_sum (fun i _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ i0))
          have h2 : ∑ j ∈ Finset.range k₀, frobSq (K_mat alg μ (k₀ + a.1) j) ≤
              ∑ j ∈ Finset.range (k₀ + a.1), frobSq (K_mat alg μ (k₀ + a.1) j) :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.le_add_right k₀ a.1))
              (fun _ _ _ => frobSq_nonneg _)
          have h3 := hv_μ (k₀ + a.1) (Nat.le_add_right k₀ a.1)
          rw [ht_eq] at h3
          exact le_trans h1 (le_trans h2 h3)
        simp only [one_mul, one_pow, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one] at hcs
        calc (∑ j ∈ Finset.range k₀, K_mat alg μ (k₀ + a.1) j i0 i0) ^ 2
          ≤ (k₀ : ℝ) * ∑ j ∈ Finset.range k₀, (K_mat alg μ (k₀ + a.1) j i0 i0) ^ 2 := hcs
          _ ≤ (k₀ : ℝ) * (V * (d : ℝ) / tVal k₀ a.1) := mul_le_mul_of_nonneg_left hsum_k (Nat.cast_nonneg k₀)
          _ = ((k₀ : ℝ) * V * (d : ℝ)) / tVal k₀ a.1 := by ring
      have hsqrt := Real.sqrt_le_sqrt hsq_le
      rwa [Real.sqrt_sq_eq_abs, Real.sqrt_div (mul_nonneg (mul_nonneg (Nat.cast_nonneg k₀) hV) (Nat.cast_nonneg d))] at hsqrt
    have h1 := (abs_le.mp hC_bound).2
    have h2 := (abs_le.mp hpref_bound).2
    have hdiv_add : (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / Real.sqrt (tVal k₀ a.1) =
        B / Real.sqrt (tVal k₀ a.1) + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ)) / Real.sqrt (tVal k₀ a.1) := by ring
    linarith
  have hsum_step :
      (∑ a : Fin m, 1 / tVal k₀ a) -
        (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) *
          ∑ a : Fin m, 1 / (tVal k₀ a * Real.sqrt (tVal k₀ a)) ≤
      ∑ a : Fin m, (1 / tVal k₀ a) *
        ∑ b : Fin m, if b.1 < a.1 then K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0 else 0 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun a _ => ?_
    have hmul := mul_le_mul_of_nonneg_left (hrow_a a) (div_nonneg zero_le_one (tVal_pos k₀ a.1).le)
    have hlhs : 1 / tVal k₀ a.1 - (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) *
          (1 / (tVal k₀ a.1 * Real.sqrt (tVal k₀ a.1))) =
        1 / tVal k₀ a.1 * (1 - (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / Real.sqrt (tVal k₀ a.1)) := by ring
    rwa [hlhs]
  have h3halves : ∑ a : Fin m, 1 / (tVal k₀ a * Real.sqrt (tVal k₀ a)) ≤ 3 := by
    have hsub : ∑ a : Fin m, 1 / (tVal k₀ a * Real.sqrt (tVal k₀ a)) ≤
        ∑ n ∈ Finset.Ico 1 (k₀ + m + 1), 1 / ((n : ℝ) * Real.sqrt (n : ℝ)) := by
      let g : Fin m → ℕ := fun a => k₀ + a.1 + 1
      have hinj : ∀ a₁ ∈ (Finset.univ : Finset (Fin m)), ∀ a₂ ∈ (Finset.univ : Finset (Fin m)),
          g a₁ = g a₂ → a₁ = a₂ := by intro a₁ _ a₂ _ h; dsimp only [g] at h; exact Fin.ext (by omega)
      have hmaps : Finset.univ.image g ⊆ Finset.Ico 1 (k₀ + m + 1) := by
        rw [Finset.image_subset_iff]
        intro a _; exact Finset.mem_Ico.mpr ⟨by dsimp only [g]; omega, by dsimp only [g]; omega⟩
      have himg : ∑ a : Fin m, 1 / (tVal k₀ a * Real.sqrt (tVal k₀ a)) =
          ∑ n ∈ Finset.univ.image g, 1 / ((n : ℝ) * Real.sqrt (n : ℝ)) := by
        rw [Finset.sum_image (fun a₁ ha₁ a₂ ha₂ h => hinj a₁ ha₁ a₂ ha₂ h)]; rfl
      rw [himg]
      exact Finset.sum_le_sum_of_subset_of_nonneg hmaps (fun _ _ _ => by positivity)
    exact le_trans hsub (sum_Ico_rpow_neg_three_halves_le (k₀ + m + 1))
  have hCnn : 0 ≤ B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ)) := add_nonneg hB (Real.sqrt_nonneg _)
  have hmul3 := mul_le_mul_of_nonneg_left h3halves hCnn
  linarith

/-- Fixed-block Hadamard inequality for `g_m(s) = ⟨U_m, (I + (κ - 1) S_μ(s)) U_m⟩`. -/
lemma mellin_hadamard_block_bound {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L V B : ℝ} (hd : 0 < d) (hμ : 0 < μ) (hμL : μ < L) (hV : 1 ≤ V) (hB : 0 ≤ B)
    (k₀ m : ℕ) (hm : 1 ≤ m)
    (hv_μ : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg μ k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (hv_L : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg L k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (hb_μ : ∀ k ≥ k₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1)) :
    let κ : ℝ := L / μ
    let θ : ℝ := (1 / 2 - 1 / 4) / (2 * V * (d : ℝ) - 1 / 4)
    κ - 3 * (κ - 1) * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / (∑ a : Fin m, 1 / tVal k₀ a) ≤
      rpowa (κ * Real.sqrt (2 * V * (d : ℝ))) (1 - θ) * rpowa 2 θ := by
  intro κ θ
  have hL : 0 < L := lt_trans hμ hμL
  have hκ_gt1 : 1 < κ := (one_lt_div hμ).mpr hμL
  have hd_ge1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have h2Vd_ge2 : (2 : ℝ) ≤ 2 * V * (d : ℝ) := by nlinarith
  have hZ_pos : 0 < ∑ a : Fin m, 1 / tVal k₀ a := by
    let a0 : Fin m := ⟨0, hm⟩
    exact lt_of_lt_of_le (div_pos zero_lt_one (tVal_pos k₀ 0))
      (Finset.single_le_sum (fun a _ => div_nonneg zero_le_one (tVal_pos k₀ a.1).le) (Finset.mem_univ a0))
  let Z_sq : ℝ := ∑ a : Fin m, 1 / tVal k₀ a
  let Z : ℝ := Real.sqrt Z_sq
  have hZ_sq : Z ^ 2 = Z_sq := Real.sq_sqrt hZ_pos.le
  have hZ_gt0 : 0 < Z := Real.sqrt_pos.mpr hZ_pos
  let i0 : Fin d := ⟨0, hd⟩
  let U : Fin m → Fin d → C2 := fun a r =>
    if r = i0 then C2.ofReal (1 / (Real.sqrt (tVal k₀ a.1) * Z)) else 0
  have hU_normSq : cVecNormSq U = 1 := by
    unfold cVecNormSq
    have hinner : ∀ a : Fin m, ∑ r : Fin d, (U a r).normSq = (1 / tVal k₀ a.1) / Z_sq := by
      intro a
      rw [Finset.sum_eq_single i0]
      · simp only [U, ↓reduceIte, C2.normSq, C2.ofReal_re, C2.ofReal_im, zero_pow (by norm_num : 2 ≠ 0), add_zero]
        rw [div_pow, one_pow, mul_pow, Real.sq_sqrt (tVal_pos k₀ a.1).le, hZ_sq]
        ring
      · intro r _ hne; simp [U, hne, C2.normSq_zero]
      · intro h; exact absurd (Finset.mem_univ i0) h
    simp_rw [hinner, div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ hZ_pos.ne'
  have hU_norm : cVecNorm U = 1 := by unfold cVecNorm; rw [hU_normSq, Real.sqrt_one]
  -- Define finite exponential sum `g(s) = ∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • s)`
  let c_idx : Option (Fin m × Fin m) → C2 := fun
    | none => 1
    | some p =>
        if p.2.1 < p.1.1 then
          C2.ofReal ((κ - 1) * K_mat alg μ (k₀ + p.1.1) (k₀ + p.2.1) i0 i0 /
            (Real.sqrt (tVal k₀ p.1.1) * Real.sqrt (tVal k₀ p.2.1) * Z_sq))
        else 0
  let ω_idx : Option (Fin m × Fin m) → ℝ := fun
    | none => 0
    | some p => rlog (tVal k₀ p.2.1 / tVal k₀ p.1.1)
  have hg_eq : ∀ s : C2,
      ∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • s) =
        cVecInner U (fun a i => U a i + C2.ofReal (κ - 1) * S_op alg μ k₀ m s U a i) := by
    intro s
    rw [Fintype.sum_option, Fintype.sum_prod_type]
    have hnone : c_idx none * cexp (ω_idx none • s) = 1 := by
      simp [c_idx, ω_idx, cexp_zero]
    rw [hnone]
    have hinner_split : cVecInner U (fun a i => U a i + C2.ofReal (κ - 1) * S_op alg μ k₀ m s U a i) =
        1 + C2.ofReal (κ - 1) * cVecInner U (S_op alg μ k₀ m s U) := by
      unfold cVecInner
      have hUU : ∑ a : Fin m, ∑ r : Fin d, (U a r).conj * U a r = 1 := by
        have hpt : ∀ a r, (U a r).conj * U a r = C2.ofReal ((U a r).normSq) := by
          intro a r; ext <;> (simp [C2.normSq, C2.ofReal]; ring)
        simp_rw [hpt]
        ext
        · simp only [C2.sum_re, C2.ofReal_re, C2.one_re]; exact hU_normSq
        · simp only [C2.sum_im, C2.ofReal_im, C2.one_im, Finset.sum_const_zero]
      rw [← hUU, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun r _ => by ring
    rw [hinner_split]
    congr 1
    unfold cVecInner S_op
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_eq_single i0]
    · have hconj_real : ∀ x : ℝ, (C2.ofReal x).conj = C2.ofReal x := fun x => by
        ext <;> simp [C2.ofReal]
      simp only [U, ↓reduceIte, hconj_real]
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      by_cases hba : b.1 < a.1
      · simp only [hba, ↓reduceIte, c_idx, ω_idx]
        rw [Finset.sum_eq_single i0]
        · simp only [↓reduceIte]
          change C2.ofReal ((κ - 1) * K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0 /
              (Real.sqrt (tVal k₀ a.1) * Real.sqrt (tVal k₀ b.1) * Z_sq)) *
              cpowa (tVal k₀ b.1 / tVal k₀ a.1) s =
            C2.ofReal (κ - 1) * (C2.ofReal (1 / (Real.sqrt (tVal k₀ a.1) * Z)) *
              (cpowa (tVal k₀ b.1 / tVal k₀ a.1) s *
                (C2.ofReal (K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0) *
                  C2.ofReal (1 / (Real.sqrt (tVal k₀ b.1) * Z)))))
          have hcoeff : C2.ofReal ((κ - 1) * K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0 /
                (Real.sqrt (tVal k₀ a.1) * Real.sqrt (tVal k₀ b.1) * Z_sq)) =
              C2.ofReal (κ - 1) * C2.ofReal (1 / (Real.sqrt (tVal k₀ a.1) * Z)) *
                C2.ofReal (K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0) *
                C2.ofReal (1 / (Real.sqrt (tVal k₀ b.1) * Z)) := by
            rw [← C2.ofReal_mul, ← C2.ofReal_mul, ← C2.ofReal_mul]
            congr 1
            have hta := Real.sqrt_pos.mpr (tVal_pos k₀ a.1)
            have htb := Real.sqrt_pos.mpr (tVal_pos k₀ b.1)
            rw [← hZ_sq]
            field_simp [hta.ne', htb.ne', hZ_gt0.ne']
          rw [hcoeff]; ring
        · intro r _ hne; simp only [hne, ↓reduceIte, mul_zero]
        · intro h; exact absurd (Finset.mem_univ i0) h
      · simp only [hba, ↓reduceIte, c_idx, zero_mul, mul_zero]
    · intro r _ hne
      simp only [U, hne, ↓reduceIte]
      have h0 : (0 : C2).conj = 0 := by ext <;> simp
      rw [h0, zero_mul]
    · intro h; exact absurd (Finset.mem_univ i0) h
  -- Verify strip bound and left-line bound: `‖g(x, y)‖ ≤ κ * √(2 V d)` for `x ≥ 1/4`
  have hbound_strip : ∀ x y : ℝ, (1 / 4 : ℝ) ≤ x →
      (∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • (⟨x, y⟩ : C2))).norm ≤
        κ * Real.sqrt (2 * V * (d : ℝ)) := by
    intro x y hx
    rw [hg_eq ⟨x, y⟩]
    let w : Fin m → Fin d → C2 := fun a i => U a i + C2.ofReal (κ - 1) * S_op alg μ k₀ m ⟨x, y⟩ U a i
    have hcs := cVecInner_norm_le U w
    rw [hU_norm, one_mul] at hcs
    have htri := cVecNorm_add_le U (fun a i => C2.ofReal (κ - 1) * S_op alg μ k₀ m ⟨x, y⟩ U a i)
    rw [hU_norm, cVecNorm_real_mul, abs_of_pos (by linarith : 0 < κ - 1)] at htri
    have hS := S_op_norm_le alg (by linarith) k₀ m (s := ⟨x, y⟩) (by dsimp only; linarith) hv_μ U
    rw [hU_norm, mul_one] at hS
    have hsqrt_le : Real.sqrt (V * (d : ℝ) / (2 * x)) ≤ Real.sqrt (2 * V * (d : ℝ)) := by
      apply Real.sqrt_le_sqrt
      have h1 : V * (d : ℝ) / (2 * x) ≤ V * (d : ℝ) / (2 * (1 / 4 : ℝ)) :=
        div_le_div_of_nonneg_left (mul_nonneg (by linarith) (Nat.cast_nonneg d)) (by norm_num) (by linarith)
      have h2 : V * (d : ℝ) / (2 * (1 / 4 : ℝ)) = 2 * V * (d : ℝ) := by ring
      linarith
    have h1_le : (1 : ℝ) ≤ Real.sqrt (2 * V * (d : ℝ)) := by
      rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt (by linarith)
    calc (cVecInner U w).norm
      ≤ cVecNorm w := hcs
      _ ≤ 1 + (κ - 1) * cVecNorm (S_op alg μ k₀ m ⟨x, y⟩ U) := htri
      _ ≤ 1 + (κ - 1) * Real.sqrt (2 * V * (d : ℝ)) := by
          have := le_trans hS hsqrt_le
          linarith [mul_le_mul_of_nonneg_left this (by linarith : 0 ≤ κ - 1)]
      _ ≤ Real.sqrt (2 * V * (d : ℝ)) + (κ - 1) * Real.sqrt (2 * V * (d : ℝ)) := by linarith
      _ = κ * Real.sqrt (2 * V * (d : ℝ)) := by ring
  -- Verify right-line bound at `x = 2 V d`: `‖g(2 V d, y)‖ ≤ 2`
  have hbound_right : ∀ y : ℝ,
      (∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • (⟨2 * V * (d : ℝ), y⟩ : C2))).norm ≤ 2 := by
    intro y
    rw [hg_eq ⟨2 * V * (d : ℝ), y⟩]
    let w : Fin m → Fin d → C2 := fun a i =>
      U a i + C2.ofReal (κ - 1) * S_op alg μ k₀ m ⟨2 * V * (d : ℝ), y⟩ U a i
    have hinv : (fun a i => w a i - C2.ofReal (1 - 1 / κ) * S_op alg L k₀ m ⟨2 * V * (d : ℝ), y⟩ w a i) = U := by
      funext a i; exact S_op_inverse_identity alg hμ hL k₀ m ⟨2 * V * (d : ℝ), y⟩ U a i
    have hSL := S_op_norm_le alg (by linarith) k₀ m (s := ⟨2 * V * (d : ℝ), y⟩) (by dsimp only; linarith) hv_L w
    have hfrac : V * (d : ℝ) / (2 * (2 * V * (d : ℝ))) = 1 / 4 := by
      have hpos : 0 < V * (d : ℝ) := by positivity
      field_simp [hpos.ne']; ring
    dsimp only at hSL
    rw [hfrac, show Real.sqrt (1 / 4 : ℝ) = 1 / 2 by
      rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]] at hSL
    have hrev := cVecNorm_sub_ge w (fun a i => C2.ofReal (1 - 1 / κ) * S_op alg L k₀ m ⟨2 * V * (d : ℝ), y⟩ w a i)
    rw [hinv, hU_norm, cVecNorm_real_mul] at hrev
    have h1κ_pos : 0 < 1 - 1 / κ := sub_pos.mpr ((div_lt_one (by linarith)).mpr hκ_gt1)
    have h1κ_le1 : 1 - 1 / κ ≤ 1 := by linarith [div_pos zero_lt_one (by linarith : 0 < κ)]
    rw [abs_of_pos h1κ_pos] at hrev
    have hmul_le : (1 - 1 / κ) * cVecNorm (S_op alg L k₀ m ⟨2 * V * (d : ℝ), y⟩ w) ≤ (1 / 2) * cVecNorm w := by
      calc (1 - 1 / κ) * cVecNorm (S_op alg L k₀ m ⟨2 * V * (d : ℝ), y⟩ w)
        ≤ 1 * ((1 / 2) * cVecNorm w) := mul_le_mul h1κ_le1 hSL (cVecNorm_nonneg _) zero_le_one
        _ = (1 / 2) * cVecNorm w := one_mul _
    have hw_le2 : cVecNorm w ≤ 2 := by linarith
    have hcs := cVecInner_norm_le U w
    rw [hU_norm, one_mul] at hcs
    exact le_trans hcs hw_le2
  -- Apply `hadamard_three_lines_exp_sum` on `[1/4, 2 V d]` at `x₀ = 1/2`!
  have hhad := hadamard_three_lines_exp_sum (Finset.univ : Finset (Option (Fin m × Fin m))) c_idx ω_idx
    (l := 1 / 4) (u := 2 * V * (d : ℝ)) (x₀ := 1 / 2)
    (a := κ * Real.sqrt (2 * V * (d : ℝ))) (b := 2) (M := κ * Real.sqrt (2 * V * (d : ℝ)))
    (by linarith) (by norm_num) (by linarith)
    (mul_pos (by linarith) (Real.sqrt_pos.mpr (by linarith))) (by norm_num)
    (fun x y hx _ => hbound_strip x y hx)
    (fun y => hbound_strip (1 / 4) y le_rfl)
    hbound_right
  -- Lower bound LHS at `s = ⟨1/2, 0⟩` via `mellin_test_at_half_ge`!
  have hlhs_re : (∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • (⟨1 / 2, 0⟩ : C2))).re =
      1 + (κ - 1) / Z_sq * ∑ a : Fin m, (1 / tVal k₀ a) *
        ∑ b : Fin m, if b.1 < a.1 then K_mat alg μ (k₀ + a.1) (k₀ + b.1) i0 i0 else 0 := by
    rw [Fintype.sum_option, Fintype.sum_prod_type]
    have hnone : c_idx none * cexp (ω_idx none • (⟨1 / 2, 0⟩ : C2)) = 1 := by
      simp [c_idx, ω_idx, cexp_zero]
    rw [hnone, C2.add_re, C2.one_re, C2.sum_re]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [C2.sum_re, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    by_cases hba : b.1 < a.1
    · simp only [hba, ↓reduceIte, c_idx, ω_idx]
      have hcp : cexp (rlog (tVal k₀ b.1 / tVal k₀ a.1) • (⟨1 / 2, 0⟩ : C2)) =
          C2.ofReal (Real.sqrt (tVal k₀ b.1) / Real.sqrt (tVal k₀ a.1)) := by
        have h1 := cpowa_half (div_pos (tVal_pos k₀ b.1) (tVal_pos k₀ a.1))
        unfold cpowa at h1
        rw [h1, Real.sqrt_div (tVal_pos k₀ b.1).le]
      rw [hcp, ← C2.ofReal_mul, C2.ofReal_re]
      have htb_ne : Real.sqrt (tVal k₀ b.1) ≠ 0 := (Real.sqrt_pos.mpr (tVal_pos k₀ b.1)).ne'
      have hta_ne : Real.sqrt (tVal k₀ a.1) ≠ 0 := (Real.sqrt_pos.mpr (tVal_pos k₀ a.1)).ne'
      have hZ_ne : Z_sq ≠ 0 := hZ_pos.ne'
      field_simp [htb_ne, hta_ne, hZ_ne, (tVal_pos k₀ a.1).ne']
      rw [Real.sq_sqrt (tVal_pos k₀ a.1).le]
    · simp only [hba, ↓reduceIte, c_idx, zero_mul, mul_zero, C2.zero_re]
  have hge_half := mellin_test_at_half_ge alg hd (by linarith) hB k₀ m hv_μ hb_μ
  have hlhs_ge : κ - 3 * (κ - 1) * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / Z_sq ≤
      (∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • (⟨1 / 2, 0⟩ : C2))).norm := by
    have h1 : κ - 3 * (κ - 1) * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / Z_sq ≤
        (∑ idx : Option (Fin m × Fin m), c_idx idx * cexp (ω_idx idx • (⟨1 / 2, 0⟩ : C2))).re := by
      rw [hlhs_re]
      have hmul := mul_le_mul_of_nonneg_left hge_half (div_nonneg (by linarith : 0 ≤ κ - 1) hZ_pos.le)
      have hZ_ne : Z_sq ≠ 0 := hZ_pos.ne'
      have hsimp : 1 + (κ - 1) / Z_sq * (Z_sq - 3 * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ)))) =
          κ - 3 * (κ - 1) * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ))) / Z_sq := by
        field_simp [hZ_ne]; ring
      linarith
    exact le_trans h1 (le_trans (le_abs_self _) (C2.abs_re_le_norm _))
  exact le_trans hlhs_ge hhad

/-- **Tier 2 — Hadamard Three-Lines `κ`-Growth Bound:**
for any non-adaptive algorithm whose row Frobenius norms at `μ` and `L` are `≤ V * d / (k + 1)`
(`1 ≤ V`, `k ≥ k₀`) and whose bias at `μ` decays as `B² / (k + 1)`, the condition number `L / μ`
is bounded above by a finite explicit function of `V * d`:
`L / μ ≤ 2 * (2 * V * d) ^ (4 * V * d - 1)`. -/
theorem hadamard_kappa_bound {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L V B : ℝ} (hd : 0 < d) (hμ : 0 < μ) (hμL : μ < L) (hV : 1 ≤ V) (hB : 0 ≤ B)
    (k₀ : ℕ)
    (hv_μ : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg μ k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (hv_L : ∀ k ≥ k₀, ∑ j ∈ Finset.range k, frobSq (K_mat alg L k j) ≤ V * (d : ℝ) / ((k : ℝ) + 1))
    (hb_μ : ∀ k ≥ k₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1)) :
    L / μ ≤ 2 * rpowa (2 * V * (d : ℝ)) (4 * V * (d : ℝ) - 1) := by
  let κ : ℝ := L / μ
  let θ : ℝ := (1 / 2 - 1 / 4) / (2 * V * (d : ℝ) - 1 / 4)
  have hκ_gt1 : 1 < κ := (one_lt_div hμ).mpr hμL
  have hκ_pos : 0 < κ := by linarith
  have hd_ge1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have h2Vd_ge2 : (2 : ℝ) ≤ 2 * V * (d : ℝ) := by nlinarith
  have h2Vd_pos : 0 < 2 * V * (d : ℝ) := by linarith
  have hθ_eq : θ = 1 / (8 * V * (d : ℝ) - 1) := by
    dsimp only [θ]
    have h1 : 2 * V * (d : ℝ) - 1 / 4 ≠ 0 := by linarith
    have h2 : 8 * V * (d : ℝ) - 1 ≠ 0 := by linarith
    field_simp [h1, h2]; ring
  have hθ_pos : 0 < θ := by rw [hθ_eq]; exact div_pos zero_lt_one (by linarith)
  -- Step 1: send `m → ∞` using `harmonicTail_diverges`
  have hlim_le : κ ≤ rpowa (κ * Real.sqrt (2 * V * (d : ℝ))) (1 - θ) * rpowa 2 θ := by
    refine le_of_forall_pos_le_add fun η hη => ?_
    let C_err : ℝ := 3 * (κ - 1) * (B + Real.sqrt ((k₀ : ℝ) * V * (d : ℝ)))
    have hCerr_nn : 0 ≤ C_err := mul_nonneg (mul_nonneg (by norm_num) (by linarith))
      (add_nonneg hB (Real.sqrt_nonneg _))
    obtain ⟨m, hm1, hmR⟩ := harmonicTail_diverges k₀ (C_err / η)
    have hblock : κ - C_err / (∑ a : Fin m, 1 / tVal k₀ a) ≤
        rpowa (κ * Real.sqrt (2 * V * (d : ℝ))) (1 - θ) * rpowa 2 θ :=
      mellin_hadamard_block_bound alg hd hμ hμL hV hB k₀ m hm1 hv_μ hv_L hb_μ
    have hZ_pos : 0 < ∑ a : Fin m, 1 / tVal k₀ a := lt_of_le_of_lt (div_nonneg hCerr_nn hη.le) hmR
    have hdiv_le : C_err / (∑ a : Fin m, 1 / tVal k₀ a) ≤ η := by
      rw [div_le_iff₀ hZ_pos]
      have h1 : C_err < (∑ a : Fin m, 1 / tVal k₀ a) * η := (div_lt_iff₀ hη).mp hmR
      linarith
    linarith
  -- Step 2: cancel `κ ^ (1 - θ)` and raise to the power `1 / θ = 8 * V * d - 1`!
  have hsplit : rpowa (κ * Real.sqrt (2 * V * (d : ℝ))) (1 - θ) =
      rpowa κ (1 - θ) * rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) := by
    rw [rpowa_mul_base hκ_pos (Real.sqrt_pos.mpr h2Vd_pos), ← rpowa_half h2Vd_pos, rpowa_mul_exp]
    congr 2; ring
  rw [hsplit] at hlim_le
  have hmul := mul_le_mul_of_nonneg_left hlim_le (rpowa_pos κ (-(1 - θ))).le
  have hlhs_pow : rpowa κ (-(1 - θ)) * κ = rpowa κ θ := by
    conv_lhs => arg 2; rw [← rpowa_one_exp hκ_pos]
    rw [← rpowa_add]
    congr 1; ring
  have hrhs_pow : rpowa κ (-(1 - θ)) * (rpowa κ (1 - θ) * rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) * rpowa 2 θ) =
      rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) * rpowa 2 θ := by
    have h1 : rpowa κ (-(1 - θ)) * rpowa κ (1 - θ) = 1 := by
      rw [← rpowa_add, neg_add_cancel, rpowa_zero_exp]
    calc rpowa κ (-(1 - θ)) * (rpowa κ (1 - θ) * rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) * rpowa 2 θ)
      = (rpowa κ (-(1 - θ)) * rpowa κ (1 - θ)) * (rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) * rpowa 2 θ) := by ring
      _ = rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) * rpowa 2 θ := by rw [h1, one_mul]
  rw [hlhs_pow, hrhs_pow] at hmul
  have hraise := rpowa_le_rpowa (rpowa_pos κ θ) hmul (div_nonneg zero_le_one hθ_pos.le)
  have hlhs_fin : rpowa (rpowa κ θ) (1 / θ) = κ := by
    rw [rpowa_mul_exp, mul_one_div_cancel hθ_pos.ne', rpowa_one_exp hκ_pos]
  have hrhs_fin : rpowa (rpowa (2 * V * (d : ℝ)) ((1 - θ) / 2) * rpowa 2 θ) (1 / θ) =
      2 * rpowa (2 * V * (d : ℝ)) (4 * V * (d : ℝ) - 1) := by
    rw [rpowa_mul_base (rpowa_pos _ _) (rpowa_pos _ _), rpowa_mul_exp, rpowa_mul_exp,
      mul_one_div_cancel hθ_pos.ne', rpowa_one_exp (by norm_num : (0 : ℝ) < 2), mul_comm]
    congr 2
    rw [hθ_eq]
    have hden : 8 * V * (d : ℝ) - 1 ≠ 0 := by linarith
    field_simp [hden]; ring
  rw [hlhs_fin, hrhs_fin] at hraise
  exact hraise

/-! ## Section 7: Main Theorems (Claim (I), Claim (II), `κ`-Growth, and `κ = 1` Sharpness) -/

/-- **Strongly Convex Hadamard `κ`-Growth Bound:**
for `0 < μ < L`, `1 ≤ V`, if a non-adaptive algorithm has asymptotic excess-risk ratio strictly
below `V` on `InLSClass d μ L D σ`, then `L / μ ≤ 2 * (2 * V * d) ^ (4 * V * d - 1)`. -/
theorem stronglyConvex_hadamard_kappa_bound {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {μ L D σ V : ℝ} (hd : 0 < d) (hμ : 0 < μ) (hμL : μ < L) (hD : 0 < D) (hσ : 0 < σ)
    (hV : 1 ≤ V)
    (hlim : Filter.limsup (fun t : ℕ =>
      supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
        minimaxRate d (InLSClass d μ L D σ) (t + 1)) Filter.atTop < ENNReal.ofReal V) :
    L / μ ≤ 2 * rpowa (2 * V * (d : ℝ)) (4 * V * (d : ℝ) - 1) := by
  have hL : 0 < L := lt_trans hμ hμL
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  let Lval : ENNReal := Filter.limsup (fun t : ℕ =>
    supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
      minimaxRate d (InLSClass d μ L D σ) (t + 1)) Filter.atTop
  have hLval_ne_top : Lval ≠ ⊤ := ne_top_of_lt hlim
  have hLval_lt_V : Lval.toReal < V := by
    have h1 := ENNReal.toReal_strict_mono ENNReal.ofReal_ne_top hlim
    rwa [ENNReal.toReal_ofReal (by linarith : 0 ≤ V)] at h1
  let r : ℝ := (Lval.toReal + V) / 2
  have hr_pos : 0 < r := by
    have : 0 ≤ Lval.toReal := ENNReal.toReal_nonneg
    dsimp only [r]; linarith
  have hr_lt_V : r < V := by dsimp only [r]; linarith
  have hLval_lt_r : Lval < ENNReal.ofReal r := by
    rw [← ENNReal.ofReal_toReal hLval_ne_top]
    exact (ENNReal.ofReal_lt_ofReal_iff hr_pos).mpr (by dsimp only [r]; linarith)
  have hev : ∀ᶠ t : ℕ in Filter.atTop,
      supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
        minimaxRate d (InLSClass d μ L D σ) (t + 1) < ENNReal.ofReal r :=
    Filter.eventually_lt_of_limsup_lt hLval_lt_r
  rw [Filter.eventually_atTop] at hev
  obtain ⟨T₁, hT₁⟩ := hev
  obtain ⟨T₂, hT₂⟩ := exists_nat_gt (r * (L ^ 2 * D ^ 2) / ((V - r) * (μ * σ ^ 2 * (d : ℝ))))
  let k₀ : ℕ := max T₁ T₂
  have hsup_k : ∀ k ≥ k₀,
      supNonAdaptiveRisk alg (InLSClass d μ L D σ) (k + 1) ≤
        ENNReal.ofReal (V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1))) := by
    intro k hk
    have hk_T1 : T₁ ≤ k := le_trans (le_max_left _ _) hk
    have hk_T2 : T₂ ≤ k := le_trans (le_max_right _ _) hk
    have hdiv_lt := hT₁ k hk_T1
    have hR_pos := minimaxRate_pos (μ := μ) (L := L) (D := D) (σ := σ)
      hd (Nat.succ_pos k) hL hμL.le hD hσ
    have hR_le := minimaxRate_le_stronglyConvex (d := d) (t := k + 1) (D := D) (σ := σ)
      (Nat.succ_pos k) hμ hL
    have hR_ne_top : minimaxRate d (InLSClass d μ L D σ) (k + 1) ≠ ⊤ :=
      ne_top_of_le_ne_top ENNReal.ofReal_ne_top hR_le
    have hmul_le : supNonAdaptiveRisk alg (InLSClass d μ L D σ) (k + 1) ≤
        ENNReal.ofReal r * minimaxRate d (InLSClass d μ L D σ) (k + 1) :=
      (ENNReal.div_le_iff hR_pos.ne' hR_ne_top).mp hdiv_lt.le
    have hprod_le : ENNReal.ofReal r * minimaxRate d (InLSClass d μ L D σ) (k + 1) ≤
        ENNReal.ofReal (r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
          L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2))) := by
      calc ENNReal.ofReal r * minimaxRate d (InLSClass d μ L D σ) (k + 1)
        ≤ ENNReal.ofReal r * ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * ((k + 1 : ℕ) : ℝ)) +
            L ^ 2 * D ^ 2 / (2 * μ * ((k + 1 : ℕ) : ℝ) ^ 2)) := mul_le_mul_right hR_le _
        _ = ENNReal.ofReal (r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
            L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2))) := by
            rw [← ENNReal.ofReal_mul hr_pos.le]; push_cast; rfl
    have hreal_le :
        r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
          L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2)) ≤
        V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by
      have hk1_pos : (0 : ℝ) < (k : ℝ) + 1 := by positivity
      have hgt : r * (L ^ 2 * D ^ 2) / ((V - r) * (μ * σ ^ 2 * (d : ℝ))) < (k : ℝ) + 1 := by
        have : (T₂ : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hk_T2
        linarith
      have hden : 0 < (V - r) * (μ * σ ^ 2 * (d : ℝ)) :=
        mul_pos (sub_pos.mpr hr_lt_V) (by positivity)
      have h1 : r * (L ^ 2 * D ^ 2) ≤ ((k : ℝ) + 1) * ((V - r) * (μ * σ ^ 2 * (d : ℝ))) :=
        ((div_lt_iff₀ hden).mp hgt).le
      have hdiff : V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) -
          r * (σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) +
            L ^ 2 * D ^ 2 / (2 * μ * ((k : ℝ) + 1) ^ 2)) =
          (((k : ℝ) + 1) * ((V - r) * (μ * σ ^ 2 * (d : ℝ))) - r * (L ^ 2 * D ^ 2)) /
            (2 * μ * ((k : ℝ) + 1) ^ 2) := by
        field_simp [hμ.ne', hk1_pos.ne']; ring
      have hnn : 0 ≤ (((k : ℝ) + 1) * ((V - r) * (μ * σ ^ 2 * (d : ℝ))) - r * (L ^ 2 * D ^ 2)) /
          (2 * μ * ((k : ℝ) + 1) ^ 2) := div_nonneg (by linarith) (by positivity)
      linarith
    exact le_trans hmul_le (le_trans hprod_le (ENNReal.ofReal_le_ofReal hreal_le))
  let B : ℝ := Real.sqrt (V * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2))
  have hBsq : B ^ 2 = V * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2) := Real.sq_sqrt (by positivity)
  have hμ_ext := fun k hk => extract_row_and_bias_bounds alg hd hμ le_rfl hμL.le hD hσ
    (by linarith : 0 ≤ V) (hsup_k k hk)
  have hL_ext := fun k hk => extract_row_and_bias_bounds alg hd hL hμL.le le_rfl hD hσ
    (by linarith : 0 ≤ V) (hsup_k k hk)
  have hbias_μ : ∀ k ≥ k₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1) := by
    intro k hk; rw [hBsq, div_div]; exact (hμ_ext k hk).2.2
  exact hadamard_kappa_bound alg hd hμ hμL hV (Real.sqrt_nonneg _) k₀
    (fun k hk => (hμ_ext k hk).1) (fun k hk => (hL_ext k hk).1) hbias_μ

/-- **Claim (I) — Unbounded Suboptimality Gap on Smooth Least Squares (`μ = 0`):**
for every non-adaptive algorithm `alg`, every constant `C ∈ ℝ`, and every horizon `T₀`,
there exists `t ≥ max T₀ 1` with `sup_{P ∈ P_LS(0, L, D, σ)} 𝔼[F(w_t) - F(w*)] > C * R_t*`. -/
theorem smooth_unbounded_gap {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {L D σ : ℝ} (hd : 0 < d) (hL : 0 < L) (hD : 0 < D) (hσ : 0 < σ)
    (C : ℝ) (T₀ : ℕ) :
    ∃ t : ℕ, T₀ ≤ t ∧ 1 ≤ t ∧
      ENNReal.ofReal C * minimaxRate d (InLSClass d 0 L D σ) t <
        supNonAdaptiveRisk alg (InLSClass d 0 L D σ) t := by
  by_contra hno
  push_neg at hno
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  let Cpos : ℝ := max 1 C
  have hCpos_ge1 : 1 ≤ Cpos := le_max_left _ _
  let V : ℝ := Cpos * ((L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (σ ^ 2 * (d : ℝ)))
  have hratio_ge1 : 1 ≤ (L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (σ ^ 2 * (d : ℝ)) := by
    rw [one_le_div (by positivity)]; nlinarith [sq_pos_of_pos hD]
  have hV_ge1 : 1 ≤ V := by
    dsimp only [V]; nlinarith
  have hsup_k : ∀ k ≥ T₀,
      supNonAdaptiveRisk alg (InLSClass d 0 L D σ) (k + 1) ≤
        ENNReal.ofReal (V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1))) := by
    intro k hk
    have h1 := hno (k + 1) (by omega) (Nat.succ_pos k)
    have hC_le : ENNReal.ofReal C ≤ ENNReal.ofReal Cpos := ENNReal.ofReal_le_ofReal (le_max_right _ _)
    have hR_le := minimaxRate_le_smooth (d := d) (t := k + 1) (L := L) (D := D) (σ := σ)
      (Nat.succ_pos k) hL
    have heq : Cpos * ((L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (2 * ((k + 1 : ℕ) : ℝ))) =
        V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1)) := by
      dsimp only [V]
      push_cast
      have hpos : σ ^ 2 * (d : ℝ) ≠ 0 := by positivity
      have hk1 : (k : ℝ) + 1 ≠ 0 := by positivity
      field_simp [hpos, hk1]
    calc supNonAdaptiveRisk alg (InLSClass d 0 L D σ) (k + 1)
      ≤ ENNReal.ofReal C * minimaxRate d (InLSClass d 0 L D σ) (k + 1) := h1
      _ ≤ ENNReal.ofReal Cpos * ENNReal.ofReal ((L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (2 * ((k + 1 : ℕ) : ℝ))) :=
          mul_le_mul hC_le hR_le (zero_le _) (zero_le _)
      _ = ENNReal.ofReal (Cpos * ((L * D ^ 2 + σ ^ 2 * (d : ℝ)) / (2 * ((k + 1 : ℕ) : ℝ)))) := by
          rw [ENNReal.ofReal_mul (by linarith)]
      _ = ENNReal.ofReal (V * σ ^ 2 * (d : ℝ) / (2 * ((k : ℝ) + 1))) := by rw [heq]
  -- Pick `κ := 2 * rpowa (2 * V * d) (4 * V * d - 1) + 1 > 1` and `μ := L / κ ∈ (0, L)`!
  let κ : ℝ := 2 * rpowa (2 * V * (d : ℝ)) (4 * V * (d : ℝ) - 1) + 1
  have hκ_gt1 : 1 < κ := by
    have hpos := rpowa_pos (2 * V * (d : ℝ)) (4 * V * (d : ℝ) - 1)
    dsimp only [κ]; linarith
  let μ : ℝ := L / κ
  have hμ_pos : 0 < μ := div_pos hL (by linarith)
  have hμL : μ < L := (div_lt_iff₀ (by linarith : 0 < κ)).mpr (by nlinarith)
  have hL_div_μ : L / μ = κ := by
    dsimp only [μ]; field_simp [hL.ne', (by linarith : κ ≠ 0)]
  let B : ℝ := Real.sqrt (V * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2))
  have hBsq : B ^ 2 = V * σ ^ 2 * (d : ℝ) ^ 2 / (μ * D ^ 2) := Real.sq_sqrt (by positivity)
  have hμ_ext := fun k hk => extract_row_and_bias_bounds alg hd hμ_pos hμ_pos.le hμL.le hD hσ
    (by linarith : 0 ≤ V) (hsup_k k hk)
  have hL_ext := fun k hk => extract_row_and_bias_bounds alg hd hL hL.le le_rfl hD hσ
    (by linarith : 0 ≤ V) (hsup_k k hk)
  have hbias_μ : ∀ k ≥ T₀, frobSq (C_mat alg μ k) ≤ B ^ 2 / ((k : ℝ) + 1) := by
    intro k hk; rw [hBsq, div_div]; exact (hμ_ext k hk).2.2
  have hcontra := hadamard_kappa_bound alg hd hμ_pos hμL hV_ge1 (Real.sqrt_nonneg _) T₀
    (fun k hk => (hμ_ext k hk).1) (fun k hk => (hL_ext k hk).1) hbias_μ
  rw [hL_div_μ] at hcontra
  dsimp only [κ] at hcontra
  linarith

/-- **Claim (II) — Infinite Asymptotic Ratio on Smooth Least Squares (`μ = 0`):**
for every non-adaptive algorithm `alg`,
`limsup_{t → ∞} (sup_{P ∈ P_LS(0, L, D, σ)} 𝔼[F(w_t) - F(w*)] / R_t*) = ⊤` (in particular `> 1`). -/
theorem smooth_limsup_eq_top {d : ℕ} (alg : NonAdaptiveAlgorithm d)
    {L D σ : ℝ} (hd : 0 < d) (hL : 0 < L) (hD : 0 < D) (hσ : 0 < σ) :
    Filter.limsup (fun t : ℕ =>
      supNonAdaptiveRisk alg (InLSClass d 0 L D σ) (t + 1) /
        minimaxRate d (InLSClass d 0 L D σ) (t + 1)) Filter.atTop = ⊤ := by
  by_contra hne
  let Lval : ENNReal := Filter.limsup (fun t : ℕ =>
    supNonAdaptiveRisk alg (InLSClass d 0 L D σ) (t + 1) /
      minimaxRate d (InLSClass d 0 L D σ) (t + 1)) Filter.atTop
  have hLval_ne_top : Lval ≠ ⊤ := hne
  let C : ℝ := Lval.toReal + 1
  have hC_pos : 0 < C := by
    have : 0 ≤ Lval.toReal := ENNReal.toReal_nonneg
    dsimp only [C]; linarith
  have hLval_lt : Lval < ENNReal.ofReal C := by
    rw [← ENNReal.ofReal_toReal hLval_ne_top]
    exact (ENNReal.ofReal_lt_ofReal_iff hC_pos).mpr (by dsimp only [C]; linarith)
  have hev : ∀ᶠ t : ℕ in Filter.atTop,
      supNonAdaptiveRisk alg (InLSClass d 0 L D σ) (t + 1) /
        minimaxRate d (InLSClass d 0 L D σ) (t + 1) < ENNReal.ofReal C :=
    Filter.eventually_lt_of_limsup_lt hLval_lt
  rw [Filter.eventually_atTop] at hev
  obtain ⟨T₀, hT₀⟩ := hev
  obtain ⟨t, ht_ge, ht1, hstrict⟩ := smooth_unbounded_gap alg hd hL hD hσ C (T₀ + 1)
  have hk_ge : T₀ ≤ t - 1 := by omega
  have ht_eq : (t - 1) + 1 = t := Nat.sub_add_cancel ht1
  have hdiv := hT₀ (t - 1) hk_ge
  rw [ht_eq] at hdiv
  have hR_pos := minimaxRate_pos (μ := 0) (L := L) (D := D) (σ := σ) hd ht1 hL hL.le hD hσ
  have hR_ne_top : minimaxRate d (InLSClass d 0 L D σ) t ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.ofReal_ne_top (minimaxRate_le_smooth ht1 hL)
  have hle : supNonAdaptiveRisk alg (InLSClass d 0 L D σ) t ≤
      ENNReal.ofReal C * minimaxRate d (InLSClass d 0 L D σ) t :=
    (ENNReal.div_le_iff hR_pos.ne' hR_ne_top).mp hdiv.le
  exact not_le_of_gt hstrict hle

/-- Boundary-sharp non-adaptive harmonic-stepsize SGD for well-conditioned least squares (`κ = 1`, `μ = L`):
`w_k = -(1/L) ∑_{j < k} (1 / (j + 1)) g_j`. -/
noncomputable def sgdHarmonic (d : ℕ) (L : ℝ) : NonAdaptiveAlgorithm d where
  b := fun _ _ => 0
  A := fun k j => if j < k then (-(1 / (L * ((j : ℝ) + 1)))) • (1 : Matrix (Fin d) (Fin d) ℝ) else 0

/-- **Boundary Sharpness at `κ = 1` (`μ = L`):**
when `μ = L`, the explicit non-adaptive algorithm `sgdHarmonic d L` has exact zero bias for every
query `k + 1` (`k ≥ 1`) and worst-case expected excess risk `≤ σ² d / (2 k)` uniformly over
`InLSClass d L L D σ`, proving the condition `μ < L` (`κ > 1`) is sharp. -/
theorem kappa_eq_one_sharpness {d : ℕ} {L D σ : ℝ} (hL : 0 < L) :
    ∀ k : ℕ, 1 ≤ k →
      supNonAdaptiveRisk (sgdHarmonic d L) (InLSClass d L L D σ) (k + 1) ≤
        ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * (k : ℝ))) := by
  intro k hk
  refine iSup₂_le fun P hP => ?_
  apply ENNReal.ofReal_le_ofReal
  rcases hP with ⟨H, Q, eig, eps, hQTQ, _, heig, hH, _, hexcess, hgrad, hmean, hcov⟩
  -- Since `L ≤ eig r ≤ L`, `eig r = L` and `H = L • 1`!
  have heig_eq : ∀ r : Fin d, eig r = L := fun r => le_antisymm (heig r).2.2 (heig r).2.1
  have hH_eq : H = L • (1 : Matrix (Fin d) (Fin d) ℝ) := by
    have hdiag : Matrix.diagonal eig = L • (1 : Matrix (Fin d) (Fin d) ℝ) := by
      ext i j
      by_cases hij : i = j
      · subst hij; simp [Matrix.diagonal, heig_eq i]
      · simp [Matrix.diagonal, hij]
    rw [hH, hdiag, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hQTQ]
  have hgrad_iso : ∀ w ξ, P.grad_f w ξ = L • (w - P.w_star) - eps ξ := by
    intro w ξ; rw [hgrad w ξ, hH_eq, Matrix.smul_mulVec, Matrix.one_mulVec]
  have hexcess_iso : ∀ w, P.excess w = (L / 2) * normSq (w - P.w_star) := by
    intro w
    rw [hexcess w, hH_eq, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, smul_eq_mul,
      ← normSq_eq_dotProduct]
    ring
  have hvar_coord : ∀ i : Fin d, ∑ ξ : P.Xi, P.prob ξ * (eps ξ i) ^ 2 ≤ σ ^ 2 * L := by
    intro i
    have hc := hcov (Pi.single i 1)
    rw [hH_eq, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_smul, smul_eq_mul,
      ← normSq_eq_dotProduct, normSq_single, one_pow, mul_one] at hc
    have hdot : ∀ ξ : P.Xi, dotProduct (eps ξ) (Pi.single i (1 : ℝ)) = eps ξ i := by
      intro ξ; simp [dotProduct, Pi.single_apply]
    simp_rw [hdot] at hc
    exact hc
  -- Prove by induction on `m` (`1 ≤ m ≤ k`) that `w_m - w* = (1 / (L * m)) • ∑_{j < m} eps(ξs j)`
  have herr : ∀ (ξs : Fin k → P.Xi) (m : ℕ) (hm1 : 1 ≤ m) (hmk : m ≤ k),
      nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hmk - P.w_star =
        (1 / (L * (m : ℝ))) • ∑ j : Fin m, eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hmk⟩) := by
    intro ξs m
    induction m with
    | zero => intro hm1; omega
    | succ m ih =>
        intro _ hmk
        by_cases hm0 : m = 0
        · subst hm0
          have hw0 : nonAdaptiveQueryFin (sgdHarmonic d L) P ξs 0 (Nat.zero_le k) = 0 := by
            rw [nonAdaptiveQueryFin_eq]; ext r; simp [sgdHarmonic]
          change nonAdaptiveQueryFin (sgdHarmonic d L) P ξs 1 hmk - P.w_star =
            (1 / (L * ((1 : ℕ) : ℝ))) • ∑ j : Fin 1, eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hmk⟩)
          rw [nonAdaptiveQueryFin_eq, Fin.sum_univ_one, Fin.sum_univ_one]
          simp only [Fin.val_zero, hw0, hgrad_iso]
          ext i
          simp only [sgdHarmonic, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
            Nat.zero_lt_one, ↓reduceIte, Matrix.smul_mulVec, Matrix.one_mulVec, Pi.neg_apply,
            zero_sub, zero_add, Nat.cast_zero, Nat.cast_one, mul_one]
          field_simp [hL.ne']; ring
        · have hm1 : 1 ≤ m := Nat.pos_of_ne_zero hm0
          have hm_le : m ≤ k := Nat.le_of_succ_le hmk
          have hstep : nonAdaptiveQueryFin (sgdHarmonic d L) P ξs (m + 1) hmk =
              nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le +
                (-(1 / (L * ((m : ℝ) + 1)))) •
                  P.grad_f (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le) (ξs ⟨m, hmk⟩) := by
            rw [nonAdaptiveQueryFin_eq, Fin.sum_univ_castSucc]
            simp only [Fin.val_castSucc, Fin.val_last]
            have hprefix : ∑ j : Fin m,
                  (sgdHarmonic d L).A (m + 1) j.1 *ᵥ
                    P.grad_f (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs j.1 (le_trans (Nat.le_of_lt (lt_trans j.2 (Nat.lt_succ_self m))) hmk))
                      (ξs ⟨j.1, lt_of_lt_of_le (lt_trans j.2 (Nat.lt_succ_self m)) hmk⟩) =
                nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le := by
              rw [nonAdaptiveQueryFin_eq]
              have hb0 : (sgdHarmonic d L).b m = 0 := rfl
              rw [hb0, zero_add]
              refine Finset.sum_congr rfl fun j _ => ?_
              have hAeq : (sgdHarmonic d L).A (m + 1) j.1 = (sgdHarmonic d L).A m j.1 := by
                simp only [sgdHarmonic, j.2, lt_trans j.2 (Nat.lt_succ_self m), ↓reduceIte]
              rw [hAeq]
            have hb0' : (sgdHarmonic d L).b (m + 1) = 0 := rfl
            rw [hb0', zero_add, hprefix]
            congr 1
            simp only [sgdHarmonic, Nat.lt_succ_self, ↓reduceIte, Matrix.smul_mulVec,
              Matrix.one_mulVec]
          rw [hstep, hgrad_iso, Fin.sum_univ_castSucc]
          simp only [Fin.val_castSucc, Fin.val_last]
          have hih := ih hm1 hm_le
          have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm1
          have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
          ext i
          have hihi := congrFun hih i
          simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply,
            Nat.cast_add, Nat.cast_one] at hihi ⊢
          have hdiff : nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i - P.w_star i =
              1 / (L * (m : ℝ)) * ∑ x : Fin m, eps (ξs ⟨x.1, lt_of_lt_of_le x.2 hm_le⟩) i := hihi
          have hrw_lhs :
              nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i +
                -(1 / (L * ((m : ℝ) + 1))) *
                  (L * (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i - P.w_star i) -
                    eps (ξs ⟨m, hmk⟩) i) - P.w_star i =
              (1 - 1 / ((m : ℝ) + 1)) * (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i - P.w_star i) +
                (1 / (L * ((m : ℝ) + 1))) * eps (ξs ⟨m, hmk⟩) i := by
            field_simp [hL.ne', hm1_pos.ne']; ring
          rw [hrw_lhs, hdiff]
          field_simp [hL.ne', hm_pos.ne', hm1_pos.ne']
          ring
  -- Compute expected excess risk via `sum_trajProb_affine_sq`!
  change ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
      P.excess (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs k le_rfl) ≤ _
  have hterm : ∀ ξs : Fin k → P.Xi,
      P.excess (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs k le_rfl) =
        (L / 2) * ∑ i : Fin d,
          (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 := by
    intro ξs
    rw [hexcess_iso, herr ξs k hk le_rfl]
    unfold normSq
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul, Finset.sum_apply, Fin.eta, zero_add, Finset.mul_sum]
  simp_rw [hterm]
  have hpull : ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        ((L / 2) * ∑ i : Fin d, (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2) =
      (L / 2) * ∑ i : Fin d, ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 := by
    have h1 : ∀ ξs : Fin k → P.Xi,
        trajProb P k ξs * ((L / 2) * ∑ i : Fin d, (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2) =
        (L / 2) * ∑ i : Fin d, trajProb P k ξs * (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 := by
      intro ξs; rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by ring
    simp_rw [h1]
    rw [← Finset.mul_sum, Finset.sum_comm]
  rw [hpull]
  have hcoord_le : ∀ i : Fin d,
      ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 ≤
      σ ^ 2 / (L * (k : ℝ)) := by
    intro i
    have hzero : ∀ _j : Fin k, ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) = 0 := by
      intro _
      have h1 : ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) =
          (1 / (L * (k : ℝ))) * ∑ ξ : P.Xi, P.prob ξ * eps ξ i := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ξ _ => by ring
      rw [h1, hmean i, mul_zero]
    rw [sum_trajProb_affine_sq P k 0 (fun _ ξ => (1 / (L * (k : ℝ))) * eps ξ i) hzero]
    simp only [zero_pow (by norm_num : 2 ≠ 0), zero_add]
    have hsingle : ∀ _j : Fin k,
        ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) ^ 2 ≤
          (1 / (L * (k : ℝ))) ^ 2 * (σ ^ 2 * L) := by
      intro _
      have h1 : ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) ^ 2 =
          (1 / (L * (k : ℝ))) ^ 2 * ∑ ξ : P.Xi, P.prob ξ * (eps ξ i) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ξ _ => by ring
      rw [h1]
      exact mul_le_mul_of_nonneg_left (hvar_coord i) (sq_nonneg _)
    have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
    calc ∑ j : Fin k, ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) ^ 2
      ≤ ∑ _j : Fin k, ((1 / (L * (k : ℝ))) ^ 2 * (σ ^ 2 * L)) := Finset.sum_le_sum fun j _ => hsingle j
      _ = (k : ℝ) * ((1 / (L * (k : ℝ))) ^ 2 * (σ ^ 2 * L)) := by
          simp [Finset.sum_const, nsmul_eq_mul]
      _ = σ ^ 2 / (L * (k : ℝ)) := by field_simp [hL.ne', hk_pos.ne']
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  calc (L / 2) * ∑ i : Fin d, ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2
    ≤ (L / 2) * ∑ _i : Fin d, (σ ^ 2 / (L * (k : ℝ))) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hcoord_le i) (by positivity)
    _ = (L / 2) * ((d : ℝ) * (σ ^ 2 / (L * (k : ℝ)))) := by
        simp [Finset.sum_const, nsmul_eq_mul]
    _ = σ ^ 2 * (d : ℝ) / (2 * (k : ℝ)) := by field_simp [hL.ne', hk_pos.ne']

/-! ### Section 7B: Exact `κ = 1` Risk and Elementary Discrete van Trees Lower Bound -/

/-- Exact expected excess risk of `sgdHarmonic d L` on `rademacherLSInstance d hL 0 σ` at query
`k + 1` (`k ≥ 1`): equals `σ² d / (2 k)` with zero bias. -/
lemma sgdHarmonic_rademacher_zero_risk {d : ℕ} {L σ : ℝ} (hL : 0 < L)
    {k : ℕ} (hk : 1 ≤ k) :
    nonAdaptiveQueryRisk (sgdHarmonic d L) (rademacherLSInstance d hL 0 σ) (k + 1) =
      σ ^ 2 * (d : ℝ) / (2 * (k : ℝ)) := by
  let P := rademacherLSInstance d hL 0 σ
  let eps : (Fin d → Bool) → Fin d → ℝ := fun ξ i => σ * Real.sqrt L * radSign (ξ i)
  have hgrad_iso : ∀ w ξ, P.grad_f w ξ = L • (w - P.w_star) - eps ξ := by
    intro w ξ; ext i; simp [P, rademacherLSInstance, eps]
  have hexcess_iso : ∀ w, P.excess w = (L / 2) * normSq (w - P.w_star) :=
    fun w => rademacherLSInstance_excess hL 0 σ w
  have herr : ∀ (ξs : Fin k → P.Xi) (m : ℕ) (hm1 : 1 ≤ m) (hmk : m ≤ k),
      nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hmk - P.w_star =
        (1 / (L * (m : ℝ))) • ∑ j : Fin m, eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hmk⟩) := by
    intro ξs m
    induction m with
    | zero => intro hm1; omega
    | succ m ih =>
        intro _ hmk
        by_cases hm0 : m = 0
        · subst hm0
          have hw0 : nonAdaptiveQueryFin (sgdHarmonic d L) P ξs 0 (Nat.zero_le k) = 0 := by
            rw [nonAdaptiveQueryFin_eq]; ext r; simp [sgdHarmonic]
          change nonAdaptiveQueryFin (sgdHarmonic d L) P ξs 1 hmk - P.w_star =
            (1 / (L * ((1 : ℕ) : ℝ))) • ∑ j : Fin 1, eps (ξs ⟨j.1, lt_of_lt_of_le j.2 hmk⟩)
          rw [nonAdaptiveQueryFin_eq, Fin.sum_univ_one, Fin.sum_univ_one]
          simp only [Fin.val_zero, hw0, hgrad_iso]
          ext i
          simp only [sgdHarmonic, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
            Nat.zero_lt_one, ↓reduceIte, Matrix.smul_mulVec, Matrix.one_mulVec, Pi.neg_apply,
            zero_sub, zero_add, Nat.cast_zero, Nat.cast_one, mul_one]
          field_simp [hL.ne']; ring
        · have hm1 : 1 ≤ m := Nat.pos_of_ne_zero hm0
          have hm_le : m ≤ k := Nat.le_of_succ_le hmk
          have hstep : nonAdaptiveQueryFin (sgdHarmonic d L) P ξs (m + 1) hmk =
              nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le +
                (-(1 / (L * ((m : ℝ) + 1)))) •
                  P.grad_f (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le) (ξs ⟨m, hmk⟩) := by
            rw [nonAdaptiveQueryFin_eq, Fin.sum_univ_castSucc]
            simp only [Fin.val_castSucc, Fin.val_last]
            have hprefix : ∑ j : Fin m,
                  (sgdHarmonic d L).A (m + 1) j.1 *ᵥ
                    P.grad_f (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs j.1
                      (le_trans (Nat.le_of_lt (lt_trans j.2 (Nat.lt_succ_self m))) hmk))
                      (ξs ⟨j.1, lt_of_lt_of_le (lt_trans j.2 (Nat.lt_succ_self m)) hmk⟩) =
                nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le := by
              rw [nonAdaptiveQueryFin_eq]
              have hb0 : (sgdHarmonic d L).b m = 0 := rfl
              rw [hb0, zero_add]
              refine Finset.sum_congr rfl fun j _ => ?_
              have hAeq : (sgdHarmonic d L).A (m + 1) j.1 = (sgdHarmonic d L).A m j.1 := by
                simp only [sgdHarmonic, j.2, lt_trans j.2 (Nat.lt_succ_self m), ↓reduceIte]
              rw [hAeq]
            have hb0' : (sgdHarmonic d L).b (m + 1) = 0 := rfl
            rw [hb0', zero_add, hprefix]
            congr 1
            simp only [sgdHarmonic, Nat.lt_succ_self, ↓reduceIte, Matrix.smul_mulVec,
              Matrix.one_mulVec]
          rw [hstep, hgrad_iso, Fin.sum_univ_castSucc]
          simp only [Fin.val_castSucc, Fin.val_last]
          have hih := ih hm1 hm_le
          have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm1
          have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
          ext i
          have hihi := congrFun hih i
          simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply,
            Nat.cast_add, Nat.cast_one] at hihi ⊢
          have hrw_lhs :
              nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i +
                -(1 / (L * ((m : ℝ) + 1))) *
                  (L * (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i - P.w_star i) -
                    eps (ξs ⟨m, hmk⟩) i) - P.w_star i =
              (1 - 1 / ((m : ℝ) + 1)) * (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs m hm_le i - P.w_star i) +
                (1 / (L * ((m : ℝ) + 1))) * eps (ξs ⟨m, hmk⟩) i := by
            field_simp [hL.ne', hm1_pos.ne']; ring
          rw [hrw_lhs, hihi]
          field_simp [hL.ne', hm_pos.ne', hm1_pos.ne']
          ring
  change ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
      P.excess (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs k le_rfl) = _
  have hterm : ∀ ξs : Fin k → P.Xi,
      P.excess (nonAdaptiveQueryFin (sgdHarmonic d L) P ξs k le_rfl) =
        (L / 2) * ∑ i : Fin d,
          (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 := by
    intro ξs
    rw [hexcess_iso, herr ξs k hk le_rfl]
    unfold normSq
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.smul_apply, smul_eq_mul, Finset.sum_apply, Fin.eta, zero_add, Finset.mul_sum]
  simp_rw [hterm]
  have hpull : ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        ((L / 2) * ∑ i : Fin d, (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2) =
      (L / 2) * ∑ i : Fin d, ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 := by
    have h1 : ∀ ξs : Fin k → P.Xi,
        trajProb P k ξs * ((L / 2) * ∑ i : Fin d, (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2) =
        (L / 2) * ∑ i : Fin d, trajProb P k ξs * (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 := by
      intro ξs; rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by ring
    simp_rw [h1]
    rw [← Finset.mul_sum, Finset.sum_comm]
  rw [hpull]
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hcoord_eq : ∀ i : Fin d,
      ∑ ξs : Fin k → P.Xi, trajProb P k ξs *
        (0 + ∑ j : Fin k, (1 / (L * (k : ℝ))) * eps (ξs j) i) ^ 2 =
      σ ^ 2 / (L * (k : ℝ)) := by
    intro i
    have hzero : ∀ _j : Fin k, ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) = 0 := by
      intro _
      have h1 : ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) =
          (1 / (L * (k : ℝ))) * (σ * Real.sqrt L) *
            ∑ ξ : Fin d → Bool, (1 / (2 : ℝ) ^ d) * radSign (ξ i) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ξ _ => ?_
        dsimp only [P, rademacherLSInstance, eps]; ring
      rw [h1, sum_uniform_radSign, mul_zero]
    rw [sum_trajProb_affine_sq P k 0 (fun _ ξ => (1 / (L * (k : ℝ))) * eps ξ i) hzero]
    simp only [zero_pow (by norm_num : 2 ≠ 0), zero_add]
    have hsingle : ∀ _j : Fin k,
        ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) ^ 2 =
          (1 / (L * (k : ℝ))) ^ 2 * (σ ^ 2 * L) := by
      intro _
      have hsq : ∀ ξ : Fin d → Bool, (eps ξ i) ^ 2 = σ ^ 2 * L := by
        intro ξ
        dsimp only [eps]
        rw [mul_pow, mul_pow, Real.sq_sqrt hL.le, radSign_sq, mul_one]
      have h1 : ∑ ξ : P.Xi, P.prob ξ * ((1 / (L * (k : ℝ))) * eps ξ i) ^ 2 =
          ((1 / (L * (k : ℝ))) ^ 2 * (σ ^ 2 * L)) * ∑ ξ : P.Xi, P.prob ξ := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ξ _ => ?_
        rw [mul_pow, hsq ξ]; ring
      rw [h1, P.prob_sum, mul_one]
    rw [Finset.sum_congr rfl fun j _ => hsingle j]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hL.ne', hk_pos.ne']
  rw [Finset.sum_congr rfl fun i _ => hcoord_eq i]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hL.ne', hk_pos.ne']

/-- Exact worst-case risk equality for `sgdHarmonic d L` at `κ = 1` (`μ = L`). -/
theorem kappa_eq_one_risk_eq {d : ℕ} {L D σ : ℝ} (hL : 0 < L) :
    ∀ k : ℕ, 1 ≤ k →
      supNonAdaptiveRisk (sgdHarmonic d L) (InLSClass d L L D σ) (k + 1) =
        ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * (k : ℝ))) := by
  intro k hk
  refine le_antisymm (kappa_eq_one_sharpness hL k hk) ?_
  have hP_in : InLSClass d L L D σ (rademacherLSInstance d hL 0 σ) :=
    rademacherLSInstance_inLSClass hL le_rfl le_rfl (by simp [normSq]; positivity)
  unfold supNonAdaptiveRisk
  refine le_iSup₂_of_le (rademacherLSInstance d hL 0 σ) hP_in ?_
  rw [sgdHarmonic_rademacher_zero_risk hL hk]

/-- Unnormalized discrete van Trees triangular-squared prior weights `w(m)` supported on
`{1, ..., 2M - 1}` with `w(0) = w(2M) = 0`. -/
def vtWeight (M m : ℕ) : ℝ :=
  if m ≤ M then (m : ℝ) ^ 2
  else if m ≤ 2 * M then ((2 * M - m : ℕ) : ℝ) ^ 2
  else 0

lemma vtWeight_nonneg (M m : ℕ) : 0 ≤ vtWeight M m := by
  unfold vtWeight
  split_ifs <;> positivity

lemma vtWeight_zero (M : ℕ) : vtWeight M 0 = 0 := by
  simp [vtWeight]

lemma vtWeight_two_mul (M : ℕ) : vtWeight M (2 * M) = 0 := by
  unfold vtWeight
  by_cases hM : M = 0
  · subst hM; simp
  · have h1 : ¬ (2 * M ≤ M) := by omega
    simp [h1]

lemma vtWeight_pos {M m : ℕ} (hm1 : 1 ≤ m) (hm2 : m < 2 * M) : 0 < vtWeight M m := by
  unfold vtWeight
  split_ifs with h1 h2
  · have : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
    positivity
  · have : (0 : ℝ) < ((2 * M - m : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    positivity
  · omega

/-- Uniform discrete Fisher score bound for the prior weights:
`(w(m + 1) - w(m))² / w(m) ≤ 9` for all `1 ≤ m < 2M`. -/
lemma vtWeight_diff_sq_div_le {M m : ℕ} (hm1 : 1 ≤ m) (hm2 : m < 2 * M) :
    (vtWeight M (m + 1) - vtWeight M m) ^ 2 / vtWeight M m ≤ 9 := by
  have hpos : 0 < vtWeight M m := vtWeight_pos hm1 hm2
  rw [div_le_iff₀ hpos]
  by_cases h1 : m + 1 ≤ M
  · have hmM : m ≤ M := by omega
    simp only [vtWeight, h1, hmM, ↓reduceIte]
    have hm_ge : (1 : ℝ) ≤ (m : ℝ) := Nat.one_le_cast.mpr hm1
    push_cast
    nlinarith
  · by_cases h2 : m ≤ M
    · have hm_eq : m = M := by omega
      have h1' : ¬ (M + 1 ≤ M) := by omega
      have hsucc_le : M + 1 ≤ 2 * M := by omega
      rw [hm_eq]
      simp only [vtWeight, h1', le_rfl, hsucc_le, ↓reduceIte]
      have hsub : 2 * M - (M + 1) = M - 1 := by omega
      rw [hsub]
      have hM1 : 1 ≤ M := by omega
      have hcast : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by rw [Nat.cast_sub hM1, Nat.cast_one]
      rw [hcast]
      have hM_ge : (1 : ℝ) ≤ (M : ℝ) := Nat.one_le_cast.mpr hM1
      nlinarith
    · have hm_le : m ≤ 2 * M := by omega
      have hsucc_le : m + 1 ≤ 2 * M := by omega
      simp only [vtWeight, h1, h2, hm_le, hsucc_le, ↓reduceIte]
      have hsub : 2 * M - (m + 1) = (2 * M - m) - 1 := by omega
      rw [hsub]
      have hge1 : 1 ≤ 2 * M - m := by omega
      have hcast : (((2 * M - m) - 1 : ℕ) : ℝ) = ((2 * M - m : ℕ) : ℝ) - 1 := by
        rw [Nat.cast_sub hge1, Nat.cast_one]
      rw [hcast]
      have hr_ge : (1 : ℝ) ≤ ((2 * M - m : ℕ) : ℝ) := Nat.one_le_cast.mpr hge1
      nlinarith

/-- Elementary sum-of-squares lower bound `M³ / 3 ≤ ∑_{k < M} (k + 1)²`. -/
lemma sum_sq_ge_cube_div_three (M : ℕ) :
    (M : ℝ) ^ 3 / 3 ≤ ∑ k ∈ Finset.range M, ((k : ℝ) + 1) ^ 2 := by
  induction M with
  | zero => simp
  | succ M ih =>
      rw [Finset.sum_range_succ]
      have hM0 : (0 : ℝ) ≤ (M : ℝ) := Nat.cast_nonneg M
      push_cast
      nlinarith

lemma sum_div_const {ι : Type*} (s : Finset ι) (f : ι → ℝ) (c : ℝ) :
    (∑ i ∈ s, f i) / c = ∑ i ∈ s, f i / c := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

/-- Normalization constant `Z_M = ∑_{m=1}^{2M-1} w(m)`. -/
def vtZ (M : ℕ) : ℝ := ∑ k ∈ Finset.range (2 * M - 1), vtWeight M (k + 1)

lemma vtZ_ge {M : ℕ} (hM : 1 ≤ M) : (M : ℝ) ^ 3 / 3 ≤ vtZ M := by
  unfold vtZ
  have hsub : Finset.range M ⊆ Finset.range (2 * M - 1) :=
    Finset.range_mono (by omega)
  calc
    (M : ℝ) ^ 3 / 3
      ≤ ∑ k ∈ Finset.range M, ((k : ℝ) + 1) ^ 2 := sum_sq_ge_cube_div_three M
    _ = ∑ k ∈ Finset.range M, vtWeight M (k + 1) := by
        refine Finset.sum_congr rfl fun k hk => ?_
        have hle : k + 1 ≤ M := by
          have := Finset.mem_range.mp hk; omega
        simp [vtWeight, hle]
    _ ≤ ∑ k ∈ Finset.range (2 * M - 1), vtWeight M (k + 1) :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub fun k _ _ => vtWeight_nonneg M (k + 1)

lemma vtZ_pos {M : ℕ} (hM : 1 ≤ M) : 0 < vtZ M := by
  have h1 := vtZ_ge hM
  have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have : (0 : ℝ) < (M : ℝ) ^ 3 / 3 := by positivity
  linarith

/-- Normalized discrete van Trees prior `π(m) = w(m) / Z_M`. -/
noncomputable def vtPi (M m : ℕ) : ℝ := vtWeight M m / vtZ M

/-- Exact 1-bit Bernoulli `χ²` divergence identity:
`∑_{b : Bool} bernBitProb(u + h, b)² / bernBitProb(u, b) = 1 + 4 h² / (1 - 4 u²)`. -/
lemma bernBitProb_chi2_step {u h : ℝ} (hu : |u| < 1 / 2) :
    ∑ b : Bool, (bernBitProb (u + h) b) ^ 2 / bernBitProb u b =
      1 + 4 * h ^ 2 / (1 - 4 * u ^ 2) := by
  have h1 : -1 / 2 < u ∧ u < 1 / 2 := by
    have := abs_lt.mp hu; constructor <;> linarith
  have hp : (0 : ℝ) < 1 / 2 + u := by linarith
  have hq : (0 : ℝ) < 1 / 2 - u := by linarith
  have h1m4 : (0 : ℝ) < 1 - 4 * u ^ 2 := by nlinarith
  rw [Fintype.sum_bool]
  unfold bernBitProb
  simp only [↓reduceIte, Bool.false_eq_true]
  rw [div_add_div _ _ hp.ne' hq.ne']
  have hrhs : 1 + 4 * h ^ 2 / (1 - 4 * u ^ 2) = (1 - 4 * u ^ 2 + 4 * h ^ 2) / (1 - 4 * u ^ 2) := by
    rw [add_div, div_self h1m4.ne']
  rw [hrhs, div_eq_div_iff (mul_ne_zero hp.ne' hq.ne') h1m4.ne']
  ring

/-- Elementary binomial upper bound without calculus:
for `0 ≤ α` and `t * α < 1`, `(1 + α)^t - 1 ≤ t * α / (1 - t * α)`. -/
lemma one_add_pow_sub_one_le {t : ℕ} {α : ℝ} (ht : 1 ≤ t) (hα0 : 0 ≤ α)
    (htα : (t : ℝ) * α < 1) :
    (1 + α) ^ t - 1 ≤ (t : ℝ) * α / (1 - (t : ℝ) * α) := by
  have ht1 : (1 : ℝ) ≤ (t : ℝ) := Nat.one_le_cast.mpr ht
  have hα1 : α ≤ 1 := by nlinarith
  have hbern := one_sub_mul_le_pow_self hα0 hα1 t
  have h1m_pos : 0 < 1 - (t : ℝ) * α := by linarith
  have hprod_le1 : (1 - (t : ℝ) * α) * (1 + α) ^ t ≤ 1 := by
    calc
      (1 - (t : ℝ) * α) * (1 + α) ^ t
        ≤ (1 - α) ^ t * (1 + α) ^ t :=
            mul_le_mul_of_nonneg_right hbern (pow_nonneg (by linarith) t)
      _ = ((1 - α) * (1 + α)) ^ t := (mul_pow _ _ t).symm
      _ = (1 - α ^ 2) ^ t := by ring_nf
      _ ≤ 1 ^ t := pow_le_pow_left₀ (by nlinarith) (by nlinarith) t
      _ = 1 := one_pow t
  have hpow_le : (1 + α) ^ t ≤ 1 / (1 - (t : ℝ) * α) :=
    (le_div_iff₀ h1m_pos).mpr (by linarith)
  have hrw : 1 / (1 - (t : ℝ) * α) - 1 = (t : ℝ) * α / (1 - (t : ℝ) * α) := by
    field_simp [h1m_pos.ne']; ring
  linarith

/-- **1D Elementary Discrete van Trees Inequality for `t` i.i.d. Bernoulli bits:**
for `t ≥ 1`, `0 < δ₀ < 1/2`, `M ≥ 2`, `h = δ₀ / M`, and `α = 4 h² / (1 - 4 δ₀²)` with `t α < 1`,
every estimator `a : (Fin t → Bool) → ℝ` has Bayes MSE under the normalized probability prior
`π̃(k) = (π(k+1) + 1_{k=0} π(1)) / (1 + π(1))` on `Fin (2M - 1)` bounded below by the sharp
Fisher-information van Trees rate. -/
theorem discrete_van_trees_1d_bernoulli {t M : ℕ} {δ₀ : ℝ}
    (ht : 1 ≤ t) (hM : 2 ≤ M) (hδ0 : 0 < δ₀) (hδ1 : δ₀ < 1 / 2)
    (htα : (t : ℝ) * (4 * (δ₀ / (M : ℝ)) ^ 2 / (1 - 4 * δ₀ ^ 2)) < 1)
    (a : (Fin t → Bool) → ℝ) :
    let h := δ₀ / (M : ℝ)
    let α := 4 * h ^ 2 / (1 - 4 * δ₀ ^ 2)
    let u : ℕ → ℝ := fun m => ((m : ℝ) - (M : ℝ)) * h
    let piTilde : Fin (2 * M - 1) → ℝ :=
      fun k => (vtPi M (k.1 + 1) + (if k.1 = 0 then vtPi M 1 else 0)) / (1 + vtPi M 1)
    (1 - vtPi M 1) ^ 2 /
      ((1 + vtPi M 1) *
        (vtPi M 1 / h ^ 2 + 54 / δ₀ ^ 2 +
          (1 + 54 / (M : ℝ) ^ 2) * (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α))))) ≤
      ∑ k : Fin (2 * M - 1), piTilde k *
        ∑ x : Fin t → Bool, (∏ j : Fin t, bernBitProb (u (k.1 + 1)) (x j)) *
          (a x - u (k.1 + 1)) ^ 2 := by
  intro h α u piTilde
  have hM1 : 1 ≤ M := by omega
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM1
  have hZ_pos : 0 < vtZ M := vtZ_pos hM1
  have hZ_ge : (M : ℝ) ^ 3 / 3 ≤ vtZ M := vtZ_ge hM1
  have hh_pos : 0 < h := div_pos hδ0 hM_pos
  have h1m4 : 0 < 1 - 4 * δ₀ ^ 2 := by nlinarith
  have hα_pos : 0 < α := by dsimp only [α]; positivity
  have h1mtα : 0 < 1 - (t : ℝ) * α := by linarith
  -- Basic properties of `u`, `P`, `vtPi`, `g`, `v`, `den`
  have hu_step : ∀ m : ℕ, u (m + 1) = u m + h := fun m => by
    dsimp only [u]; push_cast; ring
  have hu_abs_le : ∀ m : ℕ, m ≤ 2 * M → |u m| ≤ δ₀ := by
    intro m hm
    dsimp only [u]
    rw [abs_mul, abs_of_pos hh_pos]
    have hdiff : |(m : ℝ) - (M : ℝ)| ≤ (M : ℝ) := by
      rw [abs_le]
      have hm_le : (m : ℝ) ≤ 2 * (M : ℝ) := by exact_mod_cast hm
      have hm_nn : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
      constructor <;> linarith
    calc |(m : ℝ) - (M : ℝ)| * h ≤ (M : ℝ) * (δ₀ / (M : ℝ)) :=
          mul_le_mul_of_nonneg_right hdiff hh_pos.le
      _ = δ₀ := mul_div_cancel₀ δ₀ hM_pos.ne'
  have hu_abs_lt : ∀ m : ℕ, m ≤ 2 * M → |u m| < 1 / 2 :=
    fun m hm => lt_of_le_of_lt (hu_abs_le m hm) hδ1
  let P : ℕ → (Fin t → Bool) → ℝ := fun m x => ∏ j : Fin t, bernBitProb (u m) (x j)
  have hP_pos : ∀ m : ℕ, m ≤ 2 * M → ∀ x : Fin t → Bool, 0 < P m x := by
    intro m hm x
    refine Finset.prod_pos fun j _ => ?_
    have hlt := abs_lt.mp (hu_abs_lt m hm)
    cases x j <;> simp [bernBitProb] <;> linarith
  have hP_sum : ∀ m : ℕ, ∑ x : Fin t → Bool, P m x = 1 := by
    intro m
    dsimp only [P]
    rw [← Fintype.prod_sum (fun (_ : Fin t) b => bernBitProb (u m) b)]
    exact Finset.prod_eq_one fun _ _ => sum_bernBitProb (u m)
  have hpi_zero : vtPi M 0 = 0 := by simp [vtPi, vtWeight_zero]
  have hpi_top : vtPi M (2 * M) = 0 := by simp [vtPi, vtWeight_two_mul]
  have hpi_pos : ∀ m : ℕ, 1 ≤ m → m < 2 * M → 0 < vtPi M m := fun m h1 h2 =>
    div_pos (vtWeight_pos h1 h2) hZ_pos
  have hpi_sum : ∑ k : Fin (2 * M - 1), vtPi M (k.1 + 1) = 1 := by
    rw [Fin.sum_univ_eq_sum_range (fun k => vtPi M (k + 1))]
    unfold vtPi
    rw [← sum_div_const]
    exact div_self hZ_pos.ne'
  have hpi1_pos : 0 < vtPi M 1 := hpi_pos 1 le_rfl (by omega)
  let g : ℕ → (Fin t → Bool) → ℝ := fun m x => vtPi M m * P m x
  let v : Fin (2 * M) → ℝ := fun m => if m.1 = 0 then u 1 else u m.1
  let den : Fin (2 * M) → (Fin t → Bool) → ℝ := fun m x => if m.1 = 0 then g 1 x else g m.1 x
  have hden_pos : ∀ (m : Fin (2 * M)) (x : Fin t → Bool), 0 < den m x := by
    intro m x
    dsimp only [den, g]
    split_ifs with h0
    · exact mul_pos hpi1_pos (hP_pos 1 (by omega) x)
    · exact mul_pos (hpi_pos m.1 (by omega) m.2) (hP_pos m.1 (by omega) x)
  -- Step 1: Exact telescoping summation by parts for each fixed `x`
  have htelescope : ∀ x : Fin t → Bool,
      ∑ m : Fin (2 * M), (a x - v m) * (g (m.1 + 1) x - g m.1 x) =
        h * ∑ k : Fin (2 * M - 1), (if k.1 = 0 then 0 else g (k.1 + 1) x) := by
    intro x
    -- Switch to `Finset.range (2 * M)` and split off `m = 0`
    rw [Fin.sum_univ_eq_sum_range (fun m =>
      (a x - (if m = 0 then u 1 else u m)) * (g (m + 1) x - g m x))]
    have h2M_eq : 2 * M = (2 * M - 1) + 1 := by omega
    rw [h2M_eq, Finset.sum_range_succ']
    simp only [↓reduceIte, Nat.succ_ne_zero]
    have hg0 : g 0 x = 0 := by simp [g, hpi_zero]
    have hg2M : g (2 * M) x = 0 := by simp [g, hpi_top]
    rw [hg0, sub_zero]
    -- Expand `∑ k ∈ range (2M-1), (a x - u (k+1)) * (g (k+2) x - g (k+1) x)`
    -- using exact finite-difference telescoping:
    have hsplit : ∑ k ∈ Finset.range (2 * M - 1),
          (a x - u (k + 1)) * (g (k + 2) x - g (k + 1) x) =
        (∑ k ∈ Finset.range (2 * M - 1), ((a x - u (k + 2)) * g (k + 2) x -
          (a x - u (k + 1)) * g (k + 1) x)) +
        ∑ k ∈ Finset.range (2 * M - 1), h * g (k + 2) x := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [hu_step (k + 1)]; ring
    rw [hsplit, Finset.sum_range_sub (fun k => (a x - u (k + 1)) * g (k + 1) x) (2 * M - 1)]
    have hidx : (2 * M - 1) + 1 = 2 * M := by omega
    rw [hidx, hg2M, mul_zero, zero_sub]
    -- Now cancel `(a x - u 1) * g 1 x` and re-index `∑ k ∈ range (2M-1), h * g (k+2) x`
    have hcancel :
        (-(a x - u 1) * g 1 x + ∑ k ∈ Finset.range (2 * M - 1), h * g (k + 2) x) +
          (a x - u 1) * g 1 x =
        h * ∑ k ∈ Finset.range (2 * M - 1), g (k + 2) x := by
      rw [Finset.mul_sum]; ring
    have hcancel' :
        (-((a x - u (0 + 1)) * g (0 + 1) x) + ∑ k ∈ Finset.range (2 * M - 1), h * g (k + 2) x) +
          (a x - u 1) * g 1 x =
        h * ∑ k ∈ Finset.range (2 * M - 1), g (k + 2) x := by
      simp only [zero_add]; linarith
    rw [hcancel']
    congr 1
    -- Show `∑ k ∈ range (2M-1), g (k+2) x = ∑ k : Fin (2M-1), if k.1 = 0 then 0 else g (k.1+1) x`
    rw [Fin.sum_univ_eq_sum_range (fun k => if k = 0 then 0 else g (k + 1) x)]
    have h2M1_eq : 2 * M - 1 = (2 * M - 2) + 1 := by omega
    conv_lhs => rw [h2M1_eq, Finset.sum_range_succ]
    conv_rhs => rw [h2M1_eq, Finset.sum_range_succ']
    have hidx2 : (2 * M - 2) + 2 = 2 * M := by omega
    rw [hidx2, hg2M, add_zero]
    simp only [↓reduceIte, Nat.succ_ne_zero, add_zero]
  -- Sum telescoping identity over `x`
  have hS_sum :
      ∑ p : Fin (2 * M) × (Fin t → Bool),
        (a p.2 - v p.1) * (g (p.1.1 + 1) p.2 - g p.1.1 p.2) =
      h * (1 - vtPi M 1) := by
    rw [Fintype.sum_prod_type_right]
    simp_rw [htelescope, ← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm]
    have hinner : ∀ k : Fin (2 * M - 1),
        ∑ x : Fin t → Bool, (if k.1 = 0 then (0 : ℝ) else g (k.1 + 1) x) =
          if k.1 = 0 then 0 else vtPi M (k.1 + 1) := by
      intro k
      split_ifs with h0
      · simp
      · dsimp only [g]; rw [← Finset.mul_sum, hP_sum, mul_one]
    simp_rw [hinner]
    have hsub : ∑ k : Fin (2 * M - 1), (if k.1 = 0 then (0 : ℝ) else vtPi M (k.1 + 1)) +
        vtPi M 1 = ∑ k : Fin (2 * M - 1), vtPi M (k.1 + 1) := by
      have h0mem : (⟨0, by omega⟩ : Fin (2 * M - 1)) ∈ Finset.univ := Finset.mem_univ _
      have hdiff : ∑ k : Fin (2 * M - 1),
          (vtPi M (k.1 + 1) - (if k.1 = 0 then 0 else vtPi M (k.1 + 1))) = vtPi M 1 := by
        have hpt : ∀ k : Fin (2 * M - 1),
            vtPi M (k.1 + 1) - (if k.1 = 0 then 0 else vtPi M (k.1 + 1)) =
              if k = ⟨0, by omega⟩ then vtPi M 1 else 0 := by
          intro k
          by_cases hk0 : k.1 = 0
          · have hkeq : k = ⟨0, by omega⟩ := Fin.ext hk0
            simp [hkeq]
          · have hkne : k ≠ ⟨0, by omega⟩ := fun hc => hk0 (congrArg Fin.val hc)
            simp [hk0, hkne]
        simp_rw [hpt]
        simp
      rw [Finset.sum_sub_distrib] at hdiff
      linarith
    linarith [hpi_sum]
  -- Step 2: Cauchy-Schwarz on `Fin (2*M) × (Fin t → Bool)`
  let A_mse : ℝ := ∑ p : Fin (2 * M) × (Fin t → Bool), (a p.2 - v p.1) ^ 2 * den p.1 p.2
  let J : ℝ := ∑ p : Fin (2 * M) × (Fin t → Bool),
    (g (p.1.1 + 1) p.2 - g p.1.1 p.2) ^ 2 / den p.1 p.2
  have hcs_ineq : (h * (1 - vtPi M 1)) ^ 2 ≤ A_mse * J := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin (2 * M) × (Fin t → Bool)))
      (fun p => (a p.2 - v p.1) * Real.sqrt (den p.1 p.2))
      (fun p => (g (p.1.1 + 1) p.2 - g p.1.1 p.2) / Real.sqrt (den p.1 p.2))
    have hlhs : ∑ p : Fin (2 * M) × (Fin t → Bool),
        ((a p.2 - v p.1) * Real.sqrt (den p.1 p.2)) *
          ((g (p.1.1 + 1) p.2 - g p.1.1 p.2) / Real.sqrt (den p.1 p.2)) =
        h * (1 - vtPi M 1) := by
      rw [← hS_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      have hrt : Real.sqrt (den p.1 p.2) ≠ 0 := (Real.sqrt_pos.mpr (hden_pos p.1 p.2)).ne'
      field_simp [hrt]
    have hA : ∑ p : Fin (2 * M) × (Fin t → Bool),
        ((a p.2 - v p.1) * Real.sqrt (den p.1 p.2)) ^ 2 = A_mse := by
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [mul_pow, Real.sq_sqrt (hden_pos p.1 p.2).le]
    have hJ : ∑ p : Fin (2 * M) × (Fin t → Bool),
        ((g (p.1.1 + 1) p.2 - g p.1.1 p.2) / Real.sqrt (den p.1 p.2)) ^ 2 = J := by
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [div_pow, Real.sq_sqrt (hden_pos p.1 p.2).le]
    rw [hlhs, hA, hJ] at hcs
    exact hcs
  -- Step 3: Rewrite `A_mse` in terms of `piTilde`
  have hA_eq : A_mse = (1 + vtPi M 1) *
      ∑ k : Fin (2 * M - 1), piTilde k *
        ∑ x : Fin t → Bool, P (k.1 + 1) x * (a x - u (k.1 + 1)) ^ 2 := by
    dsimp only [A_mse, piTilde]
    rw [Fintype.sum_prod_type]
    rw [Fin.sum_univ_eq_sum_range (fun m => ∑ x : Fin t → Bool,
      (a x - (if m = 0 then u 1 else u m)) ^ 2 * (if m = 0 then g 1 x else g m x))]
    have h2M_eq : 2 * M = (2 * M - 1) + 1 := by omega
    conv_lhs => rw [h2M_eq, Finset.sum_range_succ']
    simp only [↓reduceIte, Nat.succ_ne_zero]
    conv_rhs =>
      rw [Finset.mul_sum, Fin.sum_univ_eq_sum_range (fun k =>
        (1 + vtPi M 1) * ((vtPi M (k + 1) + (if k = 0 then vtPi M 1 else 0)) / (1 + vtPi M 1) *
          ∑ x : Fin t → Bool, P (k + 1) x * (a x - u (k + 1)) ^ 2))]
    have h1pi : (1 + vtPi M 1) ≠ 0 := by linarith
    have h2M1_eq : 2 * M - 1 = (2 * M - 2) + 1 := by omega
    conv_lhs => rw [h2M1_eq, Finset.sum_range_succ']
    conv_rhs => rw [h2M1_eq, Finset.sum_range_succ']
    simp only [↓reduceIte, Nat.succ_ne_zero, zero_add, add_zero]
    have htail :
        ∑ k ∈ Finset.range (2 * M - 2), ∑ x : Fin t → Bool,
          (a x - u (k + 1 + 1)) ^ 2 * g (k + 1 + 1) x =
        ∑ k ∈ Finset.range (2 * M - 2), (1 + vtPi M 1) *
          (vtPi M (k + 1 + 1) / (1 + vtPi M 1) *
            ∑ x : Fin t → Bool, P (k + 1 + 1) x * (a x - u (k + 1 + 1)) ^ 2) := by
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [← mul_assoc, mul_div_cancel₀ _ h1pi, Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => ?_
      dsimp only [g]; ring
    have hhead :
        (∑ x : Fin t → Bool, (a x - u 1) ^ 2 * g 1 x) +
          (∑ x : Fin t → Bool, (a x - u 1) ^ 2 * g 1 x) =
        (1 + vtPi M 1) * ((vtPi M 1 + vtPi M 1) / (1 + vtPi M 1) *
          ∑ x : Fin t → Bool, P 1 x * (a x - u 1) ^ 2) := by
      rw [← mul_assoc, mul_div_cancel₀ _ h1pi, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      dsimp only [g]; ring
    linarith only [htail, hhead]
  -- Step 4: Upper bound `J`
  have hJ_le : J ≤ vtPi M 1 + 54 / (M : ℝ) ^ 2 +
      (1 + 54 / (M : ℝ) ^ 2) * ((t : ℝ) * α / (1 - (t : ℝ) * α)) := by
    dsimp only [J]
    rw [Fintype.sum_prod_type]
    rw [Fin.sum_univ_eq_sum_range (fun m => ∑ x : Fin t → Bool,
      (g (m + 1) x - g m x) ^ 2 / (if m = 0 then g 1 x else g m x))]
    have h2M_eq : 2 * M = (2 * M - 1) + 1 := by omega
    rw [h2M_eq, Finset.sum_range_succ']
    simp only [↓reduceIte, Nat.succ_ne_zero]
    have hg0 : ∀ x, g 0 x = 0 := fun x => by simp [g, hpi_zero]
    have hterm0 : ∑ x : Fin t → Bool, (g 1 x - g 0 x) ^ 2 / g 1 x = vtPi M 1 := by
      have h1 : ∀ x : Fin t → Bool, (g 1 x - g 0 x) ^ 2 / g 1 x = g 1 x := by
        intro x
        rw [hg0 x, sub_zero, sq]
        have hg1_pos : 0 < g 1 x := mul_pos hpi1_pos (hP_pos 1 (by omega) x)
        exact mul_div_cancel_right₀ (g 1 x) hg1_pos.ne'
      simp_rw [h1]
      dsimp only [g]
      rw [← Finset.mul_sum, hP_sum 1, mul_one]
    rw [hterm0]
    -- Decompose each `m = k + 1` (`k < 2M - 1`) term
    have hterm_m : ∀ k ∈ Finset.range (2 * M - 1),
        ∑ x : Fin t → Bool, (g (k + 2) x - g (k + 1) x) ^ 2 / g (k + 1) x ≤
          (vtPi M (k + 2) - vtPi M (k + 1)) ^ 2 / vtPi M (k + 1) +
          ((vtPi M (k + 2)) ^ 2 / vtPi M (k + 1)) * ((t : ℝ) * α / (1 - (t : ℝ) * α)) := by
      intro k hk
      have hk_lt : k < 2 * M - 1 := Finset.mem_range.mp hk
      have hpm_pos : 0 < vtPi M (k + 1) := hpi_pos (k + 1) (by omega) (by omega)
      have hexp : ∑ x : Fin t → Bool, (g (k + 2) x - g (k + 1) x) ^ 2 / g (k + 1) x =
          (vtPi M (k + 2) - vtPi M (k + 1)) ^ 2 / vtPi M (k + 1) +
          ((vtPi M (k + 2)) ^ 2 / vtPi M (k + 1)) *
            ((∑ x : Fin t → Bool, (P (k + 2) x) ^ 2 / P (k + 1) x) - 1) := by
        have hpt : ∀ x : Fin t → Bool,
            (g (k + 2) x - g (k + 1) x) ^ 2 / g (k + 1) x =
              ((vtPi M (k + 2)) ^ 2 / vtPi M (k + 1)) * ((P (k + 2) x) ^ 2 / P (k + 1) x) -
              2 * vtPi M (k + 2) * P (k + 2) x + vtPi M (k + 1) * P (k + 1) x := by
          intro x
          have hPx : 0 < P (k + 1) x := hP_pos (k + 1) (by omega) x
          dsimp only [g]
          field_simp [hpm_pos.ne', hPx.ne']
          ring
        simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
          hP_sum (k + 2), hP_sum (k + 1), mul_one]
        field_simp [hpm_pos.ne']
        ring
      rw [hexp]
      -- Compute `∑ x, P(k+2, x)² / P(k+1, x)` via `Fintype.prod_sum`
      have hchi2 : ∑ x : Fin t → Bool, (P (k + 2) x) ^ 2 / P (k + 1) x =
          (1 + 4 * h ^ 2 / (1 - 4 * (u (k + 1)) ^ 2)) ^ t := by
        have hprod_pt : ∀ x : Fin t → Bool,
            (P (k + 2) x) ^ 2 / P (k + 1) x =
              ∏ j : Fin t, (bernBitProb (u (k + 1) + h) (x j)) ^ 2 / bernBitProb (u (k + 1)) (x j) := by
          intro x
          dsimp only [P]
          rw [← Finset.prod_pow, ← Finset.prod_div_distrib]
          refine Finset.prod_congr rfl fun j _ => ?_
          rw [hu_step (k + 1)]
        simp_rw [hprod_pt]
        rw [← Fintype.prod_sum (fun (_ : Fin t) b =>
          (bernBitProb (u (k + 1) + h) b) ^ 2 / bernBitProb (u (k + 1)) b)]
        have hstep := bernBitProb_chi2_step (u := u (k + 1)) (h := h) (hu_abs_lt (k + 1) (by omega))
        simp_rw [hstep, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
      rw [hchi2]
      have hu_sq : (u (k + 1)) ^ 2 ≤ δ₀ ^ 2 := by
        have habs := hu_abs_le (k + 1) (by omega)
        exact sq_le_sq.mpr (by rw [abs_of_pos hδ0]; exact habs)
      have hden_ge : 1 - 4 * δ₀ ^ 2 ≤ 1 - 4 * (u (k + 1)) ^ 2 := by linarith only [hu_sq]
      have hden_pos : 0 < 1 - 4 * (u (k + 1)) ^ 2 := by linarith only [h1m4, hden_ge]
      have hbase_le : 1 + 4 * h ^ 2 / (1 - 4 * (u (k + 1)) ^ 2) ≤ 1 + α := by
        dsimp only [α]
        have hdiv : 4 * h ^ 2 / (1 - 4 * (u (k + 1)) ^ 2) ≤ 4 * h ^ 2 / (1 - 4 * δ₀ ^ 2) :=
          div_le_div_of_nonneg_left (by positivity) h1m4 hden_ge
        linarith only [hdiv]
      have hpow_le : (1 + 4 * h ^ 2 / (1 - 4 * (u (k + 1)) ^ 2)) ^ t - 1 ≤
          (t : ℝ) * α / (1 - (t : ℝ) * α) := by
        have hbase_nn : 0 ≤ 1 + 4 * h ^ 2 / (1 - 4 * (u (k + 1)) ^ 2) :=
          add_nonneg zero_le_one (div_nonneg (by positivity) hden_pos.le)
        have h1 : (1 + 4 * h ^ 2 / (1 - 4 * (u (k + 1)) ^ 2)) ^ t ≤ (1 + α) ^ t :=
          pow_le_pow_left₀ hbase_nn hbase_le t
        have h2 := one_add_pow_sub_one_le ht hα_pos.le htα
        linarith only [h1, h2]
      have hcoeff_nn : 0 ≤ (vtPi M (k + 2)) ^ 2 / vtPi M (k + 1) :=
        div_nonneg (sq_nonneg _) hpm_pos.le
      have hmul := mul_le_mul_of_nonneg_left hpow_le hcoeff_nn
      linarith only [hmul]
    have hsum_le :
        ∑ k ∈ Finset.range (2 * M - 1),
          ∑ x : Fin t → Bool, (g (k + 2) x - g (k + 1) x) ^ 2 / g (k + 1) x ≤
        (∑ k ∈ Finset.range (2 * M - 1), (vtPi M (k + 2) - vtPi M (k + 1)) ^ 2 / vtPi M (k + 1)) +
        (∑ k ∈ Finset.range (2 * M - 1), (vtPi M (k + 2)) ^ 2 / vtPi M (k + 1)) *
          ((t : ℝ) * α / (1 - (t : ℝ) * α)) := by
      rw [Finset.sum_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum hterm_m
    -- Bound the two prior sums via `vtWeight_diff_sq_div_le` and `vtZ_ge`
    have hprior1 : ∑ k ∈ Finset.range (2 * M - 1),
        (vtPi M (k + 2) - vtPi M (k + 1)) ^ 2 / vtPi M (k + 1) ≤ 54 / (M : ℝ) ^ 2 := by
      have hrw : ∀ k ∈ Finset.range (2 * M - 1),
          (vtPi M (k + 2) - vtPi M (k + 1)) ^ 2 / vtPi M (k + 1) =
            ((vtWeight M (k + 2) - vtWeight M (k + 1)) ^ 2 / vtWeight M (k + 1)) / vtZ M := by
        intro k hk
        have hwk : 0 < vtWeight M (k + 1) :=
          vtWeight_pos (by omega) (by have := Finset.mem_range.mp hk; omega)
        dsimp only [vtPi]
        field_simp [hZ_pos.ne', hwk.ne']
      rw [Finset.sum_congr rfl hrw, ← sum_div_const]
      have hnum : ∑ k ∈ Finset.range (2 * M - 1),
          (vtWeight M (k + 2) - vtWeight M (k + 1)) ^ 2 / vtWeight M (k + 1) ≤ 18 * (M : ℝ) := by
        calc
          ∑ k ∈ Finset.range (2 * M - 1),
              (vtWeight M (k + 2) - vtWeight M (k + 1)) ^ 2 / vtWeight M (k + 1)
            ≤ ∑ _k ∈ Finset.range (2 * M - 1), (9 : ℝ) :=
              Finset.sum_le_sum fun k hk =>
                vtWeight_diff_sq_div_le (by omega) (by have := Finset.mem_range.mp hk; omega)
          _ = ((2 * M - 1 : ℕ) : ℝ) * 9 := by simp
          _ ≤ (2 * (M : ℝ)) * 9 := by
              have hle : ((2 * M - 1 : ℕ) : ℝ) ≤ (2 * (M : ℝ)) := by
                have : 2 * M - 1 ≤ 2 * M := Nat.sub_le _ _
                exact_mod_cast this
              linarith
          _ = 18 * (M : ℝ) := by ring
      calc
        (∑ k ∈ Finset.range (2 * M - 1),
            (vtWeight M (k + 2) - vtWeight M (k + 1)) ^ 2 / vtWeight M (k + 1)) / vtZ M
          ≤ (18 * (M : ℝ)) / ((M : ℝ) ^ 3 / 3) :=
              div_le_div₀ (by positivity) hnum (by positivity) hZ_ge
        _ = 54 / (M : ℝ) ^ 2 := by field_simp [hM_pos.ne']; ring
    have hprior2 : ∑ k ∈ Finset.range (2 * M - 1),
        (vtPi M (k + 2)) ^ 2 / vtPi M (k + 1) ≤ 1 + 54 / (M : ℝ) ^ 2 := by
      have hid : ∀ k ∈ Finset.range (2 * M - 1),
          (vtPi M (k + 2)) ^ 2 / vtPi M (k + 1) =
            vtPi M (k + 1) + 2 * (vtPi M (k + 2) - vtPi M (k + 1)) +
              (vtPi M (k + 2) - vtPi M (k + 1)) ^ 2 / vtPi M (k + 1) := by
        intro k hk
        have hpm : 0 < vtPi M (k + 1) :=
          hpi_pos (k + 1) (by omega) (by have := Finset.mem_range.mp hk; omega)
        field_simp [hpm.ne']; ring
      rw [Finset.sum_congr rfl hid, Finset.sum_add_distrib, Finset.sum_add_distrib,
        ← Finset.mul_sum, Finset.sum_range_sub (fun k => vtPi M (k + 1)) (2 * M - 1)]
      have hidx : (2 * M - 1) + 1 = 2 * M := by omega
      have hsum1 : ∑ k ∈ Finset.range (2 * M - 1), vtPi M (k + 1) = 1 := by
        rw [← Fin.sum_univ_eq_sum_range]; exact hpi_sum
      rw [hsum1, hidx, hpi_top, zero_add]
      linarith [hprior1, hpi1_pos]
    have hfrac_nn : 0 ≤ (t : ℝ) * α / (1 - (t : ℝ) * α) := div_nonneg (by positivity) h1mtα.le
    have hmul_p2 := mul_le_mul_of_nonneg_right hprior2 hfrac_nn
    linarith only [hsum_le, hprior1, hmul_p2]
  -- Step 5: Combine `hcs_ineq`, `hA_eq`, and `hJ_le`, dividing through by `h²`
  let Jbar : ℝ := vtPi M 1 / h ^ 2 + 54 / δ₀ ^ 2 +
    (1 + 54 / (M : ℝ) ^ 2) * (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α)))
  have hJbar_pos : 0 < Jbar := by
    dsimp only [Jbar]
    have h1 : 0 < 54 / δ₀ ^ 2 := by positivity
    have h2 : 0 ≤ vtPi M 1 / h ^ 2 := by positivity
    have h3 : 0 ≤ (1 + 54 / (M : ℝ) ^ 2) *
        (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α))) := by positivity
    linarith
  have hJ_le_h2 : J ≤ h ^ 2 * Jbar := by
    have hrw : h ^ 2 * Jbar = vtPi M 1 + 54 / (M : ℝ) ^ 2 +
        (1 + 54 / (M : ℝ) ^ 2) * ((t : ℝ) * α / (1 - (t : ℝ) * α)) := by
      dsimp only [Jbar, α, h]
      field_simp [hh_pos.ne', hδ0.ne', hM_pos.ne', h1m4.ne', h1mtα.ne']
    linarith [hJ_le]
  have hA_nn : 0 ≤ A_mse :=
    Finset.sum_nonneg fun p _ => mul_nonneg (sq_nonneg _) (hden_pos p.1 p.2).le
  have hprod : (h * (1 - vtPi M 1)) ^ 2 ≤ A_mse * (h ^ 2 * Jbar) :=
    le_trans hcs_ineq (mul_le_mul_of_nonneg_left hJ_le_h2 hA_nn)
  have hcancel_h2 : (1 - vtPi M 1) ^ 2 ≤ A_mse * Jbar := by
    have h1 : h ^ 2 * (1 - vtPi M 1) ^ 2 ≤ h ^ 2 * (A_mse * Jbar) := by linarith [mul_pow h (1 - vtPi M 1) 2]
    exact le_of_mul_le_mul_left h1 (sq_pos_of_pos hh_pos)
  rw [hA_eq] at hcancel_h2
  have hden_pos' : 0 < (1 + vtPi M 1) * Jbar := mul_pos (by linarith) hJbar_pos
  rw [div_le_iff₀ hden_pos']
  linarith

/-- Deterministic `d`-dimensional discrete van Trees lower bound on `InLSClass d μ L D σ`
for any fixed grid size `M ≥ 2` satisfying `t * α < 1`. -/
theorem det_minimax_lower_bound_van_trees {d t M : ℕ} {μ L D σ δ₀ : ℝ}
    (_hd : 0 < d) (ht : 1 ≤ t) (hM : 2 ≤ M) (hL : 0 < L) (hμL : μ ≤ L) (hσ : 0 < σ)
    (hδ0 : 0 < δ₀) (hδ1 : δ₀ < 1 / 2)
    (hδD : 4 * σ ^ 2 * (d : ℝ) / L * δ₀ ^ 2 ≤ D ^ 2)
    (htα : (t : ℝ) * (4 * (δ₀ / (M : ℝ)) ^ 2 / (1 - 4 * δ₀ ^ 2)) < 1) :
    let h := δ₀ / (M : ℝ)
    let α := 4 * h ^ 2 / (1 - 4 * δ₀ ^ 2)
    let u : ℕ → ℝ := fun m => ((m : ℝ) - (M : ℝ)) * h
    let piTilde : Fin (2 * M - 1) → ℝ :=
      fun k => (vtPi M (k.1 + 1) + (if k.1 = 0 then vtPi M 1 else 0)) / (1 + vtPi M 1)
    let c := (1 - vtPi M 1) ^ 2 /
      ((1 + vtPi M 1) *
        (vtPi M 1 / h ^ 2 + 54 / δ₀ ^ 2 +
          (1 + 54 / (M : ℝ) ^ 2) * (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α)))))
    ∃ (hu : ∀ s : Fin d → Fin (2 * M - 1), ∀ i : Fin d, |u ((s i).1 + 1)| ≤ 1 / 2),
      (∀ s : Fin d → Fin (2 * M - 1),
        InLSClass d μ L D σ (bernoulliLSInstance d hL σ (hu s))) ∧
      (∀ s : Fin d → Fin (2 * M - 1), 0 ≤ ∏ r : Fin d, piTilde (s r)) ∧
      (∑ s : Fin d → Fin (2 * M - 1), ∏ r : Fin d, piTilde (s r) = 1) ∧
      ∀ A : FirstOrderAlgorithm d t,
        2 * σ ^ 2 * (d : ℝ) * c ≤
          ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
            detAlgoRisk A (bernoulliLSInstance d hL σ (hu s)) := by
  intro h α u piTilde c
  have hM1 : 1 ≤ M := by omega
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM1
  have hZ_pos : 0 < vtZ M := vtZ_pos hM1
  have hh_pos : 0 < h := div_pos hδ0 hM_pos
  have hpi1_pos : 0 < vtPi M 1 := div_pos (vtWeight_pos le_rfl (by omega)) hZ_pos
  have hpi_sum : ∑ k : Fin (2 * M - 1), vtPi M (k.1 + 1) = 1 := by
    rw [Fin.sum_univ_eq_sum_range (fun k => vtPi M (k + 1))]
    unfold vtPi; rw [← sum_div_const]; exact div_self hZ_pos.ne'
  have hpiTilde_nn : ∀ k : Fin (2 * M - 1), 0 ≤ piTilde k := by
    intro k
    dsimp only [piTilde]
    refine div_nonneg (add_nonneg (div_nonneg (vtWeight_nonneg _ _) hZ_pos.le) ?_) (by linarith)
    split_ifs <;> linarith
  have hpiTilde_sum : ∑ k : Fin (2 * M - 1), piTilde k = 1 := by
    dsimp only [piTilde]
    rw [← sum_div_const, Finset.sum_add_distrib, hpi_sum]
    have hite : ∑ k : Fin (2 * M - 1), (if k.1 = 0 then vtPi M 1 else (0 : ℝ)) = vtPi M 1 := by
      have hpt : ∀ k : Fin (2 * M - 1),
          (if k.1 = 0 then vtPi M 1 else (0 : ℝ)) =
            if k = ⟨0, by omega⟩ then vtPi M 1 else 0 := by
        intro k
        by_cases hk0 : k.1 = 0
        · have hkeq : k = ⟨0, by omega⟩ := Fin.ext hk0; simp [hkeq]
        · have hkne : k ≠ ⟨0, by omega⟩ := fun hc => hk0 (congrArg Fin.val hc); simp [hk0, hkne]
      simp_rw [hpt]
      simp
    rw [hite]
    exact div_self (by linarith)
  have hu_le_δ0 : ∀ k : Fin (2 * M - 1), |u (k.1 + 1)| ≤ δ₀ := by
    intro k
    dsimp only [u]
    rw [abs_mul, abs_of_pos hh_pos]
    have hdiff : |((k.1 + 1 : ℕ) : ℝ) - (M : ℝ)| ≤ (M : ℝ) := by
      rw [abs_le]
      have hle : ((k.1 + 1 : ℕ) : ℝ) ≤ 2 * (M : ℝ) := by
        have : k.1 + 1 ≤ 2 * M := by omega
        exact_mod_cast this
      have hnn : (0 : ℝ) ≤ ((k.1 + 1 : ℕ) : ℝ) := Nat.cast_nonneg _
      constructor <;> linarith
    calc |((k.1 + 1 : ℕ) : ℝ) - (M : ℝ)| * h ≤ (M : ℝ) * (δ₀ / (M : ℝ)) :=
          mul_le_mul_of_nonneg_right hdiff hh_pos.le
      _ = δ₀ := mul_div_cancel₀ δ₀ hM_pos.ne'
  have hu_bound : ∀ s : Fin d → Fin (2 * M - 1), ∀ i : Fin d, |u ((s i).1 + 1)| ≤ 1 / 2 :=
    fun s i => le_trans (hu_le_δ0 (s i)) hδ1.le
  have hw_bound : ∀ s : Fin d → Fin (2 * M - 1),
      normSq (fun i => (2 * σ / Real.sqrt L) * u ((s i).1 + 1)) ≤ D ^ 2 := by
    intro s
    unfold normSq
    have hterm : ∀ i : Fin d,
        ((2 * σ / Real.sqrt L) * u ((s i).1 + 1)) ^ 2 ≤ (4 * σ ^ 2 / L) * δ₀ ^ 2 := by
      intro i
      have hsqL : Real.sqrt L ^ 2 = L := Real.sq_sqrt hL.le
      have husq : (u ((s i).1 + 1)) ^ 2 ≤ δ₀ ^ 2 := by
        have habs := hu_le_δ0 (s i)
        nlinarith [abs_le.mp habs]
      have hrew : ((2 * σ / Real.sqrt L) * u ((s i).1 + 1)) ^ 2 =
          (4 * σ ^ 2 / L) * (u ((s i).1 + 1)) ^ 2 := by
        rw [mul_pow, div_pow, mul_pow, hsqL]; ring
      rw [hrew]
      exact mul_le_mul_of_nonneg_left husq (by positivity)
    calc
      ∑ i : Fin d, ((2 * σ / Real.sqrt L) * u ((s i).1 + 1)) ^ 2
        ≤ ∑ _i : Fin d, ((4 * σ ^ 2 / L) * δ₀ ^ 2) := Finset.sum_le_sum fun i _ => hterm i
      _ = 4 * σ ^ 2 * (d : ℝ) / L * δ₀ ^ 2 := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
      _ ≤ D ^ 2 := hδD
  have hW_nn : ∀ s : Fin d → Fin (2 * M - 1), 0 ≤ ∏ r : Fin d, piTilde (s r) :=
    fun s => Finset.prod_nonneg fun r _ => hpiTilde_nn (s r)
  have hW_sum : ∑ s : Fin d → Fin (2 * M - 1), ∏ r : Fin d, piTilde (s r) = 1 := by
    rw [← Fintype.prod_sum (fun (_ : Fin d) k => piTilde k)]
    exact Finset.prod_eq_one fun _ _ => hpiTilde_sum
  refine ⟨hu_bound,
    fun s => bernoulliLSInstance_inLSClass hL hμL le_rfl (hu_bound s) (hw_bound s),
    hW_nn, hW_sum, ?_⟩
  intro A
  have hu0 : ∀ _i : Fin d, |(0 : ℝ)| ≤ 1 / 2 := fun _ => by norm_num
  let wHat : (Fin t → Fin d → Bool) → Fin d → ℝ :=
    fun ξs => execOutput A (bernoulliLSInstance d hL σ hu0) ξs
  have hwHat_eq : ∀ (s : Fin d → Fin (2 * M - 1)) (ξs : Fin t → Fin d → Bool),
      execOutput A (bernoulliLSInstance d hL σ (hu_bound s)) ξs = wHat ξs := fun s ξs =>
    execOutput_bernoulli_indep hL σ (hu_bound s) hu0 A ξs
  let aHat : (Fin t → Fin d → Bool) → Fin d → ℝ :=
    fun ξs i => (Real.sqrt L / (2 * σ)) * wHat ξs i
  have hexcess_rw : ∀ (s : Fin d → Fin (2 * M - 1)) (ξs : Fin t → Fin d → Bool),
      (bernoulliLSInstance d hL σ (hu_bound s)).excess (wHat ξs) =
        2 * σ ^ 2 * ∑ i : Fin d, (aHat ξs i - u ((s i).1 + 1)) ^ 2 := by
    intro s ξs
    rw [bernoulliLSInstance_excess]
    unfold normSq
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.sub_apply, aHat]
    have hsqL : Real.sqrt L ^ 2 = L := Real.sq_sqrt hL.le
    have h3 : Real.sqrt L ^ 3 = L * Real.sqrt L := by rw [pow_succ, hsqL]
    have h4 : Real.sqrt L ^ 4 = L ^ 2 := by rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, hsqL]
    have hrtL : Real.sqrt L ≠ 0 := (Real.sqrt_pos.mpr hL).ne'
    field_simp [hσ.ne', hrtL]
    ring_nf
    simp only [hsqL, h3, h4]
    ring
  let colProb : Fin (2 * M - 1) → (Fin t → Bool) → ℝ :=
    fun k x => ∏ j : Fin t, bernBitProb (u (k.1 + 1)) (x j)
  have htraj_factor : ∀ (s : Fin d → Fin (2 * M - 1)) (ξs : Fin t → Fin d → Bool),
      trajProb (bernoulliLSInstance d hL σ (hu_bound s)) t ξs =
        ∏ r : Fin d, colProb (s r) (fun j => ξs j r) := by
    intro s ξs
    unfold trajProb bernoulliLSInstance bernVecProb colProb
    dsimp only
    exact Finset.prod_comm
  -- Coordinate-wise discrete van Trees lower bound
  have hcoord_lb : ∀ i : Fin d,
      c ≤ ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
        ∑ ξs : Fin t → Fin d → Bool,
          (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
            (aHat ξs i - u ((s i).1 + 1)) ^ 2 := by
    intro i
    let eS := splitCoordEquiv (α := Fin (2 * M - 1)) i
    let eX : (Fin t → Fin d → Bool) ≃ (Fin t → Bool) × ({r : Fin d // r ≠ i} → Fin t → Bool) :=
      (Equiv.piComm (fun _ _ => Bool)).trans (splitCoordEquiv (α := Fin t → Bool) i)
    have hsum_split :
        ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
          ∑ ξs : Fin t → Fin d → Bool,
            (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
              (aHat ξs i - u ((s i).1 + 1)) ^ 2 =
        ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
          ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
            ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
             (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) *
            ∑ k : Fin (2 * M - 1), piTilde k *
              ∑ x_i : Fin t → Bool,
                colProb k x_i * (aHat (eX.symm (x_i, x')) i - u (k.1 + 1)) ^ 2 := by
      have hlhs_eq :
          ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
            ∑ ξs : Fin t → Fin d → Bool,
              (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
                (aHat ξs i - u ((s i).1 + 1)) ^ 2 =
          ∑ k : Fin (2 * M - 1), ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
            ∑ x_i : Fin t → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              (∏ r : Fin d, piTilde (eS.symm (k, s') r)) *
                ((∏ r : Fin d, colProb (eS.symm (k, s') r) (fun j => eX.symm (x_i, x') j r)) *
                  (aHat (eX.symm (x_i, x')) i - u ((eS.symm (k, s') i).1 + 1)) ^ 2) := by
        simp_rw [Finset.mul_sum]
        rw [← Equiv.sum_comp eS.symm]
        simp_rw [← Equiv.sum_comp eX.symm]
        rw [Fintype.sum_prod_type]
        simp_rw [Fintype.sum_prod_type]
      rw [hlhs_eq]
      calc
        ∑ k : Fin (2 * M - 1), ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
            ∑ x_i : Fin t → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              (∏ r : Fin d, piTilde (eS.symm (k, s') r)) *
                ((∏ r : Fin d, colProb (eS.symm (k, s') r) (fun j => eX.symm (x_i, x') j r)) *
                  (aHat (eX.symm (x_i, x')) i - u ((eS.symm (k, s') i).1 + 1)) ^ 2)
          = ∑ k : Fin (2 * M - 1), ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
              ∑ x_i : Fin t → Bool, ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
                 (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) *
                  (piTilde k * (colProb k x_i * (aHat (eX.symm (x_i, x')) i - u (k.1 + 1)) ^ 2)) := by
            refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun s' _ =>
              Finset.sum_congr rfl fun x_i _ => Finset.sum_congr rfl fun x' _ => ?_
            have hsi : eS.symm (k, s') i = k := by simp [eS, splitCoordEquiv]
            have hprod_pi : ∏ r : Fin d, piTilde (eS.symm (k, s') r) =
                piTilde k * ∏ r : {r : Fin d // r ≠ i}, piTilde (s' r) := by
              rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i), hsi]
              congr 1
              refine Finset.prod_bij (fun (r : Fin d) hr =>
                  (⟨r, Finset.ne_of_mem_erase hr⟩ : {r : Fin d // r ≠ i})) ?_ ?_ ?_ ?_
              · intro r _; exact Finset.mem_univ _
              · intro r₁ _ r₂ _ h; exact congrArg Subtype.val h
              · intro r _; exact ⟨r.1, Finset.mem_erase.mpr ⟨r.2, Finset.mem_univ _⟩, rfl⟩
              · intro r hr
                have hri : r ≠ i := Finset.ne_of_mem_erase hr
                simp [eS, splitCoordEquiv, hri]
            have hprod_col : ∏ r : Fin d, colProb (eS.symm (k, s') r)
                (fun j => eX.symm (x_i, x') j r) =
                colProb k x_i * ∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r) := by
              rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
              congr 1
              · have hxi : (fun j => eX.symm (x_i, x') j i) = x_i := by
                  ext j; simp [eX, splitCoordEquiv, Function.swap]
                rw [hsi, hxi]
              · refine Finset.prod_bij (fun (r : Fin d) hr =>
                    (⟨r, Finset.ne_of_mem_erase hr⟩ : {r : Fin d // r ≠ i})) ?_ ?_ ?_ ?_
                · intro r _; exact Finset.mem_univ _
                · intro r₁ _ r₂ _ h; exact congrArg Subtype.val h
                · intro r _; exact ⟨r.1, Finset.mem_erase.mpr ⟨r.2, Finset.mem_univ _⟩, rfl⟩
                · intro r hr
                  have hri : r ≠ i := Finset.ne_of_mem_erase hr
                  have hsr : eS.symm (k, s') r = s' ⟨r, hri⟩ := by
                    simp [eS, splitCoordEquiv, hri]
                  have hxr : (fun j => eX.symm (x_i, x') j r) = x' ⟨r, hri⟩ := by
                    ext j; simp [eX, splitCoordEquiv, Function.swap, hri]
                  rw [hsr, hxr]
            rw [hsi, hprod_pi, hprod_col]
            ring
        _ = ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
              ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
                 (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) *
                ∑ k : Fin (2 * M - 1), piTilde k *
                  ∑ x_i : Fin t → Bool,
                    colProb k x_i * (aHat (eX.symm (x_i, x')) i - u (k.1 + 1)) ^ 2 := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun s' _ => ?_
            have hstep1 :
                ∑ k : Fin (2 * M - 1), ∑ x_i : Fin t → Bool,
                    ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                      ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
                       (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) *
                        (piTilde k * (colProb k x_i * (aHat (eX.symm (x_i, x')) i - u (k.1 + 1)) ^ 2)) =
                ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                    ∑ k : Fin (2 * M - 1), ∑ x_i : Fin t → Bool,
                      ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
                       (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) *
                        (piTilde k * (colProb k x_i * (aHat (eX.symm (x_i, x')) i - u (k.1 + 1)) ^ 2)) := by
              calc
                ∑ k, ∑ x_i, ∑ x', _ = ∑ k, ∑ x', ∑ x_i, _ :=
                  Finset.sum_congr rfl fun _ _ => Finset.sum_comm
                _ = ∑ x', ∑ k, ∑ x_i, _ := Finset.sum_comm
            rw [hstep1]
            refine Finset.sum_congr rfl fun x' _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum]
    rw [hsum_split]
    have hinner : ∀ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
        c ≤ ∑ k : Fin (2 * M - 1), piTilde k *
          ∑ x_i : Fin t → Bool,
            colProb k x_i * (aHat (eX.symm (x_i, x')) i - u (k.1 + 1)) ^ 2 := fun x' =>
      discrete_van_trees_1d_bernoulli ht hM hδ0 hδ1 htα (fun x_i => aHat (eX.symm (x_i, x')) i)
    have hrest_nn : ∀ (s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1))
        (x' : {r : Fin d // r ≠ i} → Fin t → Bool),
        0 ≤ (∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
            (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r)) := fun s' x' =>
      mul_nonneg (Finset.prod_nonneg fun r _ => hpiTilde_nn (s' r))
        (Finset.prod_nonneg fun r _ => Finset.prod_nonneg fun j _ =>
          bernBitProb_nonneg (hu_bound (fun _ => s' r) i) (x' r j))
    have hsum_x' : ∀ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
        ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
          ∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r) = 1 := by
      intro s'
      rw [← Fintype.prod_sum (fun r x => colProb (s' r) x)]
      refine Finset.prod_eq_one fun r _ => ?_
      dsimp only [colProb]
      rw [← Fintype.prod_sum (fun (_ : Fin t) b => bernBitProb (u ((s' r).1 + 1)) b)]
      exact Finset.prod_eq_one fun _ _ => sum_bernBitProb _
    have hsum_s' : ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
        ∏ r : {r : Fin d // r ≠ i}, piTilde (s' r) = 1 := by
      rw [← Fintype.prod_sum (fun (_ : {r : Fin d // r ≠ i}) k => piTilde k)]
      exact Finset.prod_eq_one fun _ _ => hpiTilde_sum
    calc
      c = ∑ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
            ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
              ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
               (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) * c := by
            symm
            have h1 : ∀ s' : {r : Fin d // r ≠ i} → Fin (2 * M - 1),
                ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                  ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
                   (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) * c =
                (∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) * c := fun s' => by
              have hpull : ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                  ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) *
                   (∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r))) * c =
                  ((∏ r : {r : Fin d // r ≠ i}, piTilde (s' r)) * c) *
                    ∑ x' : {r : Fin d // r ≠ i} → Fin t → Bool,
                      ∏ r : {r : Fin d // r ≠ i}, colProb (s' r) (x' r) := by
                rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x' _ => by ring
              rw [hpull, hsum_x' s', mul_one]
            simp_rw [h1, ← Finset.sum_mul, hsum_s', one_mul]
      _ ≤ _ := Finset.sum_le_sum fun s' _ => Finset.sum_le_sum fun x' _ =>
            mul_le_mul_of_nonneg_left (hinner x') (hrest_nn s' x')
  -- Sum over all `i : Fin d`
  have hdet_rw : ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
        detAlgoRisk A (bernoulliLSInstance d hL σ (hu_bound s)) =
      (2 * σ ^ 2) * ∑ i : Fin d,
        ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
          ∑ ξs : Fin t → Fin d → Bool,
            (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
              (aHat ξs i - u ((s i).1 + 1)) ^ 2 := by
    unfold detAlgoRisk
    simp_rw [hwHat_eq, hexcess_rw, htraj_factor]
    symm
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun ξs _ => ?_
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hdet_rw]
  calc
    2 * σ ^ 2 * (d : ℝ) * c
      = (2 * σ ^ 2) * ∑ _i : Fin d, c := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
    _ ≤ (2 * σ ^ 2) * ∑ i : Fin d,
          ∑ s : Fin d → Fin (2 * M - 1), (∏ r : Fin d, piTilde (s r)) *
            ∑ ξs : Fin t → Fin d → Bool,
              (∏ r : Fin d, colProb (s r) (fun j => ξs j r)) *
                (aHat ξs i - u ((s i).1 + 1)) ^ 2 :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hcoord_lb i) (by positivity)

/-- Lift the finite-grid discrete van Trees lower bound to `minimaxRate` over all randomized
adaptive `t`-query algorithms. -/
lemma minimaxRate_ge_van_trees_M {d t M : ℕ} {μ L D σ δ₀ : ℝ}
    (hd : 0 < d) (ht : 1 ≤ t) (hM : 2 ≤ M) (hL : 0 < L) (hμL : μ ≤ L) (hσ : 0 < σ)
    (hδ0 : 0 < δ₀) (hδ1 : δ₀ < 1 / 2)
    (hδD : 4 * σ ^ 2 * (d : ℝ) / L * δ₀ ^ 2 ≤ D ^ 2)
    (htα : (t : ℝ) * (4 * (δ₀ / (M : ℝ)) ^ 2 / (1 - 4 * δ₀ ^ 2)) < 1) :
    let h := δ₀ / (M : ℝ)
    let α := 4 * h ^ 2 / (1 - 4 * δ₀ ^ 2)
    let c := (1 - vtPi M 1) ^ 2 /
      ((1 + vtPi M 1) *
        (vtPi M 1 / h ^ 2 + 54 / δ₀ ^ 2 +
          (1 + 54 / (M : ℝ) ^ 2) * (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α)))))
    ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) * c) ≤ minimaxRate d (InLSClass d μ L D σ) t := by
  intro h α c
  let piTilde : Fin (2 * M - 1) → ℝ :=
    fun k => (vtPi M (k.1 + 1) + (if k.1 = 0 then vtPi M 1 else 0)) / (1 + vtPi M 1)
  obtain ⟨hu, hP_in, hW_nn, hW_sum, hdet⟩ :=
    det_minimax_lower_bound_van_trees hd ht hM hL hμL hσ hδ0 hδ1 hδD htα
  refine le_iInf fun A => ?_
  let W : (Fin d → Fin (2 * M - 1)) → ℝ := fun s => ∏ r : Fin d, piTilde (s r)
  have hW_enn_sum : ∑ s : Fin d → Fin (2 * M - 1), ENNReal.ofReal (W s) = 1 := by
    rw [← ENNReal.ofReal_sum_of_nonneg (fun s _ => hW_nn s), hW_sum, ENNReal.ofReal_one]
  have hsup_ge_avg :
      ∑ s : Fin d → Fin (2 * M - 1),
        ENNReal.ofReal (W s) * randAlgoRisk A (bernoulliLSInstance d hL σ (hu s)) ≤
      ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
    calc
      ∑ s : Fin d → Fin (2 * M - 1),
          ENNReal.ofReal (W s) * randAlgoRisk A (bernoulliLSInstance d hL σ (hu s))
        ≤ ∑ s : Fin d → Fin (2 * M - 1),
            ENNReal.ofReal (W s) *
              ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
          refine Finset.sum_le_sum fun s _ => mul_le_mul_right ?_ (ENNReal.ofReal (W s))
          exact le_iSup₂_of_le (bernoulliLSInstance d hL σ (hu s)) (hP_in s) le_rfl
      _ = (∑ s : Fin d → Fin (2 * M - 1), ENNReal.ofReal (W s)) *
            ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
          rw [Finset.sum_mul]
      _ = ⨆ (P : StochConvexProblem d) (_ : InLSClass d μ L D σ P), randAlgoRisk A P := by
          rw [hW_enn_sum, one_mul]
  refine le_trans ?_ hsup_ge_avg
  unfold randAlgoRisk
  simp_rw [← ENNReal.tsum_mul_left]
  have htsum_fin : ∀ (S : Finset (Fin d → Fin (2 * M - 1)))
      (F : (Fin d → Fin (2 * M - 1)) → A.Seed → ENNReal),
      ∑ s ∈ S, ∑' ω : A.Seed, F s ω = ∑' ω : A.Seed, ∑ s ∈ S, F s ω := by
    intro S F
    induction S using Finset.cons_induction with
    | empty => simp
    | cons a s ha ih => simp only [Finset.sum_cons, ih, ENNReal.tsum_add]
  rw [htsum_fin Finset.univ]
  have hterm : ∀ ω : A.Seed,
      A.weight ω * ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) * c) ≤
        ∑ s : Fin d → Fin (2 * M - 1),
          ENNReal.ofReal (W s) * (A.weight ω * ENNReal.ofReal
            (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) := by
    intro ω
    have hrw : ∑ s : Fin d → Fin (2 * M - 1),
        ENNReal.ofReal (W s) * (A.weight ω * ENNReal.ofReal
          (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) =
        A.weight ω * ENNReal.ofReal (∑ s : Fin d → Fin (2 * M - 1),
          W s * detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s))) := by
      have hcomm : ∀ s : Fin d → Fin (2 * M - 1),
          ENNReal.ofReal (W s) * (A.weight ω * ENNReal.ofReal
            (detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s)))) =
          A.weight ω * ENNReal.ofReal
            (W s * detAlgoRisk (A.algo ω) (bernoulliLSInstance d hL σ (hu s))) := fun s => by
        rw [ENNReal.ofReal_mul (hW_nn s)]; ring
      simp_rw [hcomm, ← Finset.mul_sum]
      congr 1
      rw [ENNReal.ofReal_sum_of_nonneg (fun s _ => mul_nonneg (hW_nn s) (detAlgoRisk_nonneg _ _))]
    rw [hrw]
    exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (hdet (A.algo ω))) (A.weight ω)
  calc
    ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) * c)
      = (∑' ω : A.Seed, A.weight ω) * ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) * c) := by
          rw [A.weight_sum, one_mul]
    _ = ∑' ω : A.Seed, A.weight ω * ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) * c) := by
          rw [ENNReal.tsum_mul_right]
    _ ≤ _ := ENNReal.tsum_le_tsum hterm

/-- **Sharp Fisher-Information Minimax Lower Bound (Discrete van Trees limit `M → ∞`):**
for all `d ≥ 1`, `t ≥ 1`, `L > 0`, `μ ≤ L`, `σ > 0`, and `0 < δ₀ < 1/2` with
`(4 σ² d / L) δ₀² ≤ D²`,
`R_t*(μ) ≥ 2 σ² d / (4 t / (1 - 4 δ₀²) + 54 / δ₀²)`,
matching the Polyak--Ruppert leading constant `σ² d / (2 t)` up to `1 - 4 δ₀²`. -/
theorem minimaxRate_ge_van_trees {d t : ℕ} {μ L D σ δ₀ : ℝ}
    (hd : 0 < d) (ht : 1 ≤ t) (hL : 0 < L) (hμL : μ ≤ L) (hD : 0 < D) (hσ : 0 < σ)
    (hδ0 : 0 < δ₀) (hδ1 : δ₀ < 1 / 2)
    (hδD : 4 * σ ^ 2 * (d : ℝ) / L * δ₀ ^ 2 ≤ D ^ 2) :
    ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) / (4 * (t : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2)) ≤
      minimaxRate d (InLSClass d μ L D σ) t := by
  by_contra hlt
  push_neg at hlt
  have hR_ne_top : minimaxRate d (InLSClass d μ L D σ) t ≠ ⊤ := ne_top_of_lt hlt
  have hR_pos_enn : 0 < minimaxRate d (InLSClass d μ L D σ) t :=
    minimaxRate_pos hd ht hL hμL hD hσ
  have hR_pos : 0 < (minimaxRate d (InLSClass d μ L D σ) t).toReal :=
    ENNReal.toReal_pos hR_pos_enn.ne' hR_ne_top
  let A : ℝ := 4 * (t : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2
  have h1m4 : 0 < 1 - 4 * δ₀ ^ 2 := by nlinarith
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht
  have hA_pos : 0 < A := by dsimp only [A]; positivity
  have hR_lt : (minimaxRate d (InLSClass d μ L D σ) t).toReal < 2 * σ ^ 2 * (d : ℝ) / A := by
    have h1 := ENNReal.toReal_strict_mono ENNReal.ofReal_ne_top hlt
    rwa [ENNReal.toReal_ofReal (by positivity)] at h1
  let R : ℝ := (minimaxRate d (InLSClass d μ L D σ) t).toReal
  have hA_lt_B : A < 2 * σ ^ 2 * (d : ℝ) / R := by
    rw [lt_div_iff₀ hR_pos]
    have h1 := (lt_div_iff₀ hA_pos).mp hR_lt
    linarith
  let eps : ℝ := 2 * σ ^ 2 * (d : ℝ) / R - A
  have heps_pos : 0 < eps := by dsimp only [eps]; linarith
  let C1 : ℝ := 4 * (t : ℝ) * δ₀ ^ 2 / (1 - 4 * δ₀ ^ 2)
  have hC1_pos : 0 < C1 := by dsimp only [C1]; positivity
  let K1 : ℝ := 3 / δ₀ ^ 2 + (4 * (t : ℝ) / (1 - 4 * δ₀ ^ 2)) * (108 + 2 * C1)
  have hK1_pos : 0 < K1 := by dsimp only [K1]; positivity
  obtain ⟨M, hM_gt⟩ := exists_nat_gt (max (max (3 : ℝ) (2 * C1)) ((18 * A + 19 * K1) / eps))
  have hM_ge3_real : (3 : ℝ) < (M : ℝ) :=
    lt_of_le_of_lt (le_trans (le_max_left _ _) (le_max_left _ _)) hM_gt
  have hM_ge3 : 3 ≤ M := by
    have : (3 : ℕ) < M := by exact_mod_cast hM_ge3_real
    omega
  have hM2 : 2 ≤ M := by omega
  have hM1 : 1 ≤ M := by omega
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM1
  have hM_gt_2C1 : 2 * C1 < (M : ℝ) :=
    lt_of_le_of_lt (le_trans (le_max_right _ _) (le_max_left _ _)) hM_gt
  have hM_gt_eps : (18 * A + 19 * K1) / eps < (M : ℝ) :=
    lt_of_le_of_lt (le_max_right _ _) hM_gt
  let h := δ₀ / (M : ℝ)
  let α := 4 * h ^ 2 / (1 - 4 * δ₀ ^ 2)
  have htα_eq : (t : ℝ) * α = C1 / (M : ℝ) ^ 2 := by
    dsimp only [α, h, C1]; field_simp [hM_pos.ne', h1m4.ne']
  have hM_le_M2 : (M : ℝ) ≤ (M : ℝ) ^ 2 := by
    calc (M : ℝ) = (M : ℝ) * 1 := (mul_one _).symm
      _ ≤ (M : ℝ) * (M : ℝ) := mul_le_mul_of_nonneg_left (by linarith) hM_pos.le
      _ = (M : ℝ) ^ 2 := (sq _).symm
  have htα_le_half : (t : ℝ) * α ≤ 1 / 2 := by
    rw [htα_eq, div_le_iff₀ (sq_pos_of_pos hM_pos)]
    linarith
  have htα_lt1 : (t : ℝ) * α < 1 := by linarith
  have hlb := minimaxRate_ge_van_trees_M (μ := μ) (L := L) (D := D) (σ := σ)
    hd ht hM2 hL hμL hσ hδ0 hδ1 hδD htα_lt1
  have hZ_ge : (M : ℝ) ^ 3 / 3 ≤ vtZ M := vtZ_ge hM1
  have hpi1_pos : 0 < vtPi M 1 := div_pos (vtWeight_pos le_rfl (by omega)) (vtZ_pos hM1)
  have hpi1_le : vtPi M 1 ≤ 3 / (M : ℝ) ^ 3 := by
    have hw1 : vtWeight M 1 = 1 := by simp [vtWeight, hM1]
    dsimp only [vtPi]; rw [hw1]
    calc
      1 / vtZ M ≤ 1 / ((M : ℝ) ^ 3 / 3) :=
        div_le_div_of_nonneg_left zero_le_one (by positivity) hZ_ge
      _ = 3 / (M : ℝ) ^ 3 := by field_simp [hM_pos.ne']
  have h3M3_le : 3 / (M : ℝ) ^ 3 ≤ 1 / 9 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    have hM3 : (27 : ℝ) ≤ (M : ℝ) ^ 3 := by
      calc (27 : ℝ) = (3 : ℝ) ^ 3 := by norm_num
        _ ≤ (M : ℝ) ^ 3 := pow_le_pow_left₀ (by norm_num) hM_ge3_real.le 3
    linarith
  -- Bound `(1 + π(1)) / (1 - π(1))² ≤ 1 + 18 / M`
  have hpref : (1 + vtPi M 1) / (1 - vtPi M 1) ^ 2 ≤ 1 + 18 / (M : ℝ) := by
    have h1mpi_ge : 8 / 9 ≤ 1 - vtPi M 1 := by linarith
    have hsq_ge : 1 / 2 ≤ (1 - vtPi M 1) ^ 2 := by
      calc (1 / 2 : ℝ) ≤ (8 / 9 : ℝ) ^ 2 := by norm_num
        _ ≤ (1 - vtPi M 1) ^ 2 := pow_le_pow_left₀ (by norm_num) h1mpi_ge 2
    have hsq_pos : 0 < (1 - vtPi M 1) ^ 2 := by linarith
    have hdiff_le : (1 + vtPi M 1) / (1 - vtPi M 1) ^ 2 - 1 ≤ 6 * vtPi M 1 := by
      have hid : (1 + vtPi M 1) / (1 - vtPi M 1) ^ 2 - 1 =
          (3 * vtPi M 1 - (vtPi M 1) ^ 2) / (1 - vtPi M 1) ^ 2 := by
        field_simp [hsq_pos.ne']; ring
      rw [hid, div_le_iff₀ hsq_pos]
      calc
        3 * vtPi M 1 - (vtPi M 1) ^ 2 ≤ 3 * vtPi M 1 := by linarith [sq_nonneg (vtPi M 1)]
        _ = 6 * vtPi M 1 * (1 / 2) := by ring
        _ ≤ 6 * vtPi M 1 * (1 - vtPi M 1) ^ 2 := mul_le_mul_of_nonneg_left hsq_ge (by linarith)
    have h6pi : 6 * vtPi M 1 ≤ 18 / (M : ℝ) := by
      have h1 : 6 * vtPi M 1 ≤ 18 / (M : ℝ) ^ 3 := by
        calc 6 * vtPi M 1 ≤ 6 * (3 / (M : ℝ) ^ 3) := mul_le_mul_of_nonneg_left hpi1_le (by norm_num)
          _ = 18 / (M : ℝ) ^ 3 := by ring
      have hM_le_M3 : (M : ℝ) ≤ (M : ℝ) ^ 3 := by
        calc (M : ℝ) = (M : ℝ) * 1 := (mul_one _).symm
          _ ≤ (M : ℝ) * (M : ℝ) ^ 2 := mul_le_mul_of_nonneg_left (by linarith) hM_pos.le
          _ = (M : ℝ) ^ 3 := by ring
      have h2 : 18 / (M : ℝ) ^ 3 ≤ 18 / (M : ℝ) :=
        div_le_div_of_nonneg_left (by norm_num) hM_pos hM_le_M3
      linarith
    linarith
  -- Bound `Jbar ≤ A + K1 / M`
  let Jbar : ℝ := vtPi M 1 / h ^ 2 + 54 / δ₀ ^ 2 +
    (1 + 54 / (M : ℝ) ^ 2) * (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α)))
  have hJbar_pos : 0 < Jbar := by
    dsimp only [Jbar]
    have h1 : 0 < 54 / δ₀ ^ 2 := by positivity
    have h2 : 0 ≤ vtPi M 1 / h ^ 2 := by positivity
    have h3 : 0 ≤ (1 + 54 / (M : ℝ) ^ 2) *
        (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α))) := by
      have : 0 < 1 - (t : ℝ) * α := by linarith
      positivity
    linarith
  have hJbar_le : Jbar ≤ A + K1 / (M : ℝ) := by
    have hterm1 : vtPi M 1 / h ^ 2 ≤ 3 / (δ₀ ^ 2 * (M : ℝ)) := by
      calc
        vtPi M 1 / h ^ 2 ≤ (3 / (M : ℝ) ^ 3) / (δ₀ / (M : ℝ)) ^ 2 :=
          div_le_div_of_nonneg_right hpi1_le (by positivity)
        _ = 3 / (δ₀ ^ 2 * (M : ℝ)) := by field_simp [hM_pos.ne', hδ0.ne']
    have hinv_le : 1 / (1 - (t : ℝ) * α) ≤ 1 + 2 * C1 / (M : ℝ) ^ 2 := by
      have h1m_pos : 0 < 1 - (t : ℝ) * α := by linarith
      rw [div_le_iff₀ h1m_pos, htα_eq]
      have hC1M2 : 0 ≤ C1 / (M : ℝ) ^ 2 := by positivity
      have hC1M2_le : C1 / (M : ℝ) ^ 2 ≤ 1 / 2 := by linarith [htα_eq]
      have hprod_nn : 0 ≤ (C1 / (M : ℝ) ^ 2) * (1 - 2 * (C1 / (M : ℝ) ^ 2)) :=
        mul_nonneg hC1M2 (by linarith)
      have hid : (1 + 2 * C1 / (M : ℝ) ^ 2) * (1 - C1 / (M : ℝ) ^ 2) =
          1 + (C1 / (M : ℝ) ^ 2) * (1 - 2 * (C1 / (M : ℝ) ^ 2)) := by ring
      linarith
    have hprod_le : (1 + 54 / (M : ℝ) ^ 2) * (1 / (1 - (t : ℝ) * α)) ≤
        1 + (108 + 2 * C1) / (M : ℝ) := by
      have h1 : (1 + 54 / (M : ℝ) ^ 2) * (1 / (1 - (t : ℝ) * α)) ≤
          (1 + 54 / (M : ℝ) ^ 2) * (1 + 2 * C1 / (M : ℝ) ^ 2) :=
        mul_le_mul_of_nonneg_left hinv_le (by positivity)
      have h2C1_le1 : 2 * C1 / (M : ℝ) ^ 2 ≤ 1 := by
        rw [div_le_one (sq_pos_of_pos hM_pos)]; linarith
      have hcross : (54 / (M : ℝ) ^ 2) * (2 * C1 / (M : ℝ) ^ 2) ≤ 54 / (M : ℝ) ^ 2 := by
        calc (54 / (M : ℝ) ^ 2) * (2 * C1 / (M : ℝ) ^ 2)
          ≤ (54 / (M : ℝ) ^ 2) * 1 := mul_le_mul_of_nonneg_left h2C1_le1 (by positivity)
          _ = 54 / (M : ℝ) ^ 2 := mul_one _
      have hM2 : (108 + 2 * C1) / (M : ℝ) ^ 2 ≤ (108 + 2 * C1) / (M : ℝ) :=
        div_le_div_of_nonneg_left (by positivity) hM_pos hM_le_M2
      have hexp1 : (1 + 54 / (M : ℝ) ^ 2) * (1 + 2 * C1 / (M : ℝ) ^ 2) =
          1 + 54 / (M : ℝ) ^ 2 + 2 * C1 / (M : ℝ) ^ 2 +
            (54 / (M : ℝ) ^ 2) * (2 * C1 / (M : ℝ) ^ 2) := by ring
      have hexp2 : 1 + (108 + 2 * C1) / (M : ℝ) ^ 2 =
          1 + 54 / (M : ℝ) ^ 2 + 2 * C1 / (M : ℝ) ^ 2 + 54 / (M : ℝ) ^ 2 := by ring
      linarith
    have hterm3 : (1 + 54 / (M : ℝ) ^ 2) *
        (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α))) ≤
        4 * (t : ℝ) / (1 - 4 * δ₀ ^ 2) * (1 + (108 + 2 * C1) / (M : ℝ)) := by
      have h1mtα_ne : 1 - (t : ℝ) * α ≠ 0 := by linarith only [htα_lt1]
      have hrw : (1 + 54 / (M : ℝ) ^ 2) *
          (4 * (t : ℝ) / ((1 - 4 * δ₀ ^ 2) * (1 - (t : ℝ) * α))) =
          (4 * (t : ℝ) / (1 - 4 * δ₀ ^ 2)) *
            ((1 + 54 / (M : ℝ) ^ 2) * (1 / (1 - (t : ℝ) * α))) := by
        field_simp [h1m4.ne', h1mtα_ne]
      rw [hrw]
      exact mul_le_mul_of_nonneg_left hprod_le (by positivity)
    have hrw_AK : A + K1 / (M : ℝ) =
        3 / (δ₀ ^ 2 * (M : ℝ)) + 54 / δ₀ ^ 2 +
          4 * (t : ℝ) / (1 - 4 * δ₀ ^ 2) * (1 + (108 + 2 * C1) / (M : ℝ)) := by
      dsimp only [A, K1]; field_simp [hM_pos.ne', hδ0.ne', h1m4.ne']; ring
    dsimp only [Jbar]
    linarith only [hterm1, hterm3, hrw_AK]
  -- Multiply `(1 + π(1))/(1 - π(1))² * Jbar < 2 σ² d / R`
  have hprod_lt : ((1 + vtPi M 1) / (1 - vtPi M 1) ^ 2) * Jbar < 2 * σ ^ 2 * (d : ℝ) / R := by
    have h1 : ((1 + vtPi M 1) / (1 - vtPi M 1) ^ 2) * Jbar ≤
        (1 + 18 / (M : ℝ)) * (A + K1 / (M : ℝ)) :=
      mul_le_mul hpref hJbar_le hJbar_pos.le (by positivity)
    have h2 : (1 + 18 / (M : ℝ)) * (A + K1 / (M : ℝ)) ≤
        A + (18 * A + 19 * K1) / (M : ℝ) := by
      have hcross : (18 / (M : ℝ)) * (K1 / (M : ℝ)) ≤ 18 * K1 / (M : ℝ) := by
        have hrw : (18 / (M : ℝ)) * (K1 / (M : ℝ)) = 18 * K1 / (M : ℝ) ^ 2 := by ring
        rw [hrw]
        exact div_le_div_of_nonneg_left (by positivity) hM_pos hM_le_M2
      have hexp : (1 + 18 / (M : ℝ)) * (A + K1 / (M : ℝ)) =
          A + 18 * A / (M : ℝ) + K1 / (M : ℝ) + (18 / (M : ℝ)) * (K1 / (M : ℝ)) := by ring
      have hrw2 : A + (18 * A + 19 * K1) / (M : ℝ) =
          A + 18 * A / (M : ℝ) + K1 / (M : ℝ) + 18 * K1 / (M : ℝ) := by ring
      linarith only [hcross, hexp, hrw2]
    have h3 : (18 * A + 19 * K1) / (M : ℝ) < eps := by
      rw [div_lt_iff₀ hM_pos]
      have htmp := (div_lt_iff₀ heps_pos).mp hM_gt_eps
      linarith only [htmp]
    dsimp only [eps] at h3
    linarith only [h1, h2, h3]
  -- Deduce `R < 2 σ² d * c`, contradicting `hlb`
  let c : ℝ := (1 - vtPi M 1) ^ 2 / ((1 + vtPi M 1) * Jbar)
  have h1mpi : 0 < 1 - vtPi M 1 := by linarith only [hpi1_le, h3M3_le]
  have h1ppi : 0 < 1 + vtPi M 1 := by linarith only [hpi1_pos]
  have hc_pos : 0 < c := div_pos (sq_pos_of_pos h1mpi) (mul_pos h1ppi hJbar_pos)
  have hR_lt_c : R < 2 * σ ^ 2 * (d : ℝ) * c := by
    have hinv_eq : c = 1 / (((1 + vtPi M 1) / (1 - vtPi M 1) ^ 2) * Jbar) := by
      dsimp only [c]
      rw [div_mul_eq_mul_div, one_div_div]
    have hden_pos : 0 < ((1 + vtPi M 1) / (1 - vtPi M 1) ^ 2) * Jbar :=
      mul_pos (div_pos h1ppi (sq_pos_of_pos h1mpi)) hJbar_pos
    rw [hinv_eq, mul_one_div, lt_div_iff₀ hden_pos]
    have htmp := (lt_div_iff₀ hR_pos).mp hprod_lt
    rw [mul_comm] at htmp
    exact htmp
  have hle_real : 2 * σ ^ 2 * (d : ℝ) * c ≤ R := by
    have h1 := ENNReal.toReal_mono hR_ne_top hlb
    have h2 : 0 ≤ 2 * σ ^ 2 * (d : ℝ) * c := mul_nonneg (by positivity) hc_pos.le
    change (ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) * c)).toReal ≤ R at h1
    rwa [ENNReal.toReal_ofReal h2] at h1
  linarith only [hR_lt_c, hle_real]

/-- **Exact Asymptotic Optimality of `sgdHarmonic d L` at `κ = 1` (`μ = L`):**
`limsup_{t → ∞} (E_{t+1}(sgdHarmonic d L, L) / R_{t+1}*(L)) = 1`,
proving that strict `> 1` asymptotic separation (Claim (II)) does not extend to `κ = 1`. -/
theorem kappa_eq_one_limsup_eq_one {d : ℕ} {L D σ : ℝ}
    (hd : 0 < d) (hL : 0 < L) (hD : 0 < D) (hσ : 0 < σ) :
    Filter.limsup (fun t : ℕ =>
      supNonAdaptiveRisk (sgdHarmonic d L) (InLSClass d L L D σ) (t + 1) /
        minimaxRate d (InLSClass d L L D σ) (t + 1)) Filter.atTop = 1 := by
  let f : ℕ → ENNReal := fun t =>
    supNonAdaptiveRisk (sgdHarmonic d L) (InLSClass d L L D σ) (t + 1) /
      minimaxRate d (InLSClass d L L D σ) (t + 1)
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  refine le_antisymm ?_ ?_
  · -- Upper bound: `Filter.limsup f atTop ≤ 1`
    by_contra hgt
    push_neg at hgt
    -- Pick `r > 1` with `ENNReal.ofReal r < Filter.limsup f atTop`
    have hex_r : ∃ r : ℝ, 1 < r ∧ ENNReal.ofReal r < Filter.limsup f Filter.atTop := by
      by_cases htop : Filter.limsup f Filter.atTop = ⊤
      · exact ⟨2, by norm_num, htop ▸ ENNReal.ofReal_lt_top⟩
      · have h1_lt : 1 < (Filter.limsup f Filter.atTop).toReal := by
          have := ENNReal.toReal_strict_mono htop hgt
          simpa using this
        refine ⟨(1 + (Filter.limsup f Filter.atTop).toReal) / 2, by linarith, ?_⟩
        conv_rhs => rw [← ENNReal.ofReal_toReal htop]
        exact (ENNReal.ofReal_lt_ofReal_iff (by linarith)).mpr (by linarith)
    obtain ⟨r, hr1, hr_lt⟩ := hex_r
    let ε : ℝ := r - 1
    have hε_pos : 0 < ε := by dsimp only [ε]; linarith
    -- Choose `δ₀ > 0` small enough that `1 / (1 - 4 δ₀²) ≤ 1 + ε/2`, `δ₀ < 1/2`, and `(4σ²d/L)δ₀² ≤ D²`
    let δ₀ : ℝ := min (min (1 / 4) (Real.sqrt L * D / (2 * σ * Real.sqrt (d : ℝ))))
      (Real.sqrt (ε / (4 * (2 + ε))))
    have hδ0_pos : 0 < δ₀ := by
      dsimp only [δ₀]; positivity
    have hδ0_le_q : δ₀ ≤ 1 / 4 := le_trans (min_le_left _ _) (min_le_left _ _)
    have hδ0_lt_half : δ₀ < 1 / 2 := by linarith
    have hδ0_le_D : δ₀ ≤ Real.sqrt L * D / (2 * σ * Real.sqrt (d : ℝ)) :=
      le_trans (min_le_left _ _) (min_le_right _ _)
    have hδ0_le_eps : δ₀ ≤ Real.sqrt (ε / (4 * (2 + ε))) := min_le_right _ _
    have hδD : 4 * σ ^ 2 * (d : ℝ) / L * δ₀ ^ 2 ≤ D ^ 2 := by
      have hsq := pow_le_pow_left₀ hδ0_pos.le hδ0_le_D 2
      have hsqL : Real.sqrt L ^ 2 = L := Real.sq_sqrt hL.le
      have hsqd : Real.sqrt (d : ℝ) ^ 2 = (d : ℝ) := Real.sq_sqrt hd_pos.le
      have hrw : (Real.sqrt L * D / (2 * σ * Real.sqrt (d : ℝ))) ^ 2 =
          L * D ^ 2 / (4 * σ ^ 2 * (d : ℝ)) := by
        rw [div_pow, mul_pow, mul_pow, mul_pow, hsqL, hsqd]; ring
      rw [hrw] at hsq
      calc
        4 * σ ^ 2 * (d : ℝ) / L * δ₀ ^ 2
          ≤ 4 * σ ^ 2 * (d : ℝ) / L * (L * D ^ 2 / (4 * σ ^ 2 * (d : ℝ))) :=
            mul_le_mul_of_nonneg_left hsq (by positivity)
        _ = D ^ 2 := by field_simp [hL.ne', hσ.ne', hd_pos.ne']
    have h1m4_pos : 0 < 1 - 4 * δ₀ ^ 2 := by nlinarith
    have h4δ2_le : 4 * δ₀ ^ 2 ≤ ε / (2 + ε) := by
      have hsq := pow_le_pow_left₀ hδ0_pos.le hδ0_le_eps 2
      rw [Real.sq_sqrt (by positivity)] at hsq
      have hrw : 4 * (ε / (4 * (2 + ε))) = ε / (2 + ε) := by field_simp
      linarith
    have hinv_le : 1 / (1 - 4 * δ₀ ^ 2) ≤ 1 + ε / 2 := by
      rw [div_le_iff₀ h1m4_pos]
      have h1 : 2 / (2 + ε) ≤ 1 - 4 * δ₀ ^ 2 := by
        have hrw : 1 - ε / (2 + ε) = 2 / (2 + ε) := by
          field_simp [(by linarith : 2 + ε ≠ 0)]; ring
        linarith
      have h2 : (1 + ε / 2) * (2 / (2 + ε)) = 1 := by
        field_simp [(by linarith : 2 + ε ≠ 0)]
      calc (1 : ℝ) = (1 + ε / 2) * (2 / (2 + ε)) := h2.symm
        _ ≤ (1 + ε / 2) * (1 - 4 * δ₀ ^ 2) := mul_le_mul_of_nonneg_left h1 (by positivity)
    -- Pick `T₀ ≥ 1` so that for all `t ≥ T₀`, the finite-`t` ratio is `≤ r`
    let K : ℝ := 1 / (1 - 4 * δ₀ ^ 2) + 27 / (2 * δ₀ ^ 2)
    have hK_pos : 0 < K := by dsimp only [K]; positivity
    obtain ⟨T₁, hT₁⟩ := exists_nat_gt (2 * K / ε)
    let T₀ : ℕ := max 1 T₁
    have hev : ∀ᶠ t : ℕ in Filter.atTop, f t ≤ ENNReal.ofReal r := by
      rw [Filter.eventually_atTop]
      refine ⟨T₀, fun t ht => ?_⟩
      have ht1 : 1 ≤ t := le_trans (le_max_left _ _) ht
      have ht_T1 : T₁ ≤ t := le_trans (le_max_right _ _) ht
      have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht1
      have hnum := kappa_eq_one_sharpness (d := d) (L := L) (D := D) (σ := σ) hL t ht1
      have hden := minimaxRate_ge_van_trees (d := d) (t := t + 1) (μ := L) (L := L)
        (D := D) (σ := σ) (δ₀ := δ₀) hd (Nat.succ_pos t) hL le_rfl hD hσ hδ0_pos hδ0_lt_half hδD
      have hden_pos_r : 0 < 2 * σ ^ 2 * (d : ℝ) /
          (4 * ((t + 1 : ℕ) : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2) := by positivity
      have hden_pos : (0 : ENNReal) < ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) /
          (4 * ((t + 1 : ℕ) : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2)) :=
        ENNReal.ofReal_pos.mpr hden_pos_r
      have hR_pos := minimaxRate_pos (d := d) (t := t + 1) (μ := L) (L := L) (D := D) (σ := σ)
        hd (Nat.succ_pos t) hL le_rfl hD hσ
      have hR_top := minimaxRate_ne_top_stronglyConvex (d := d) (t := t + 1) (μ := L) (L := L)
        (D := D) (σ := σ) (Nat.succ_pos t) hL hL
      have hdiv_le : f t ≤ ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * (t : ℝ))) /
          ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) /
            (4 * ((t + 1 : ℕ) : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2)) := by
        dsimp only [f]
        exact ENNReal.div_le_div hnum hden
      have hreal_div : (σ ^ 2 * (d : ℝ) / (2 * (t : ℝ))) /
          (2 * σ ^ 2 * (d : ℝ) / (4 * ((t + 1 : ℕ) : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2)) =
          1 / (1 - 4 * δ₀ ^ 2) + K / (t : ℝ) := by
        dsimp only [K]; push_cast
        have hsd : σ ^ 2 * (d : ℝ) ≠ 0 := by positivity
        field_simp [hsd, ht_pos.ne', h1m4_pos.ne', hδ0_pos.ne']; ring
      have hKt_le : K / (t : ℝ) ≤ ε / 2 := by
        rw [div_le_iff₀ ht_pos]
        have h1 : 2 * K / ε < (t : ℝ) := lt_of_lt_of_le hT₁ (Nat.cast_le.mpr ht_T1)
        have h2 := (div_lt_iff₀ hε_pos).mp h1
        linarith
      have hval_le : 1 / (1 - 4 * δ₀ ^ 2) + K / (t : ℝ) ≤ r := by
        dsimp only [ε] at hinv_le hKt_le; linarith
      calc
        f t ≤ ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * (t : ℝ))) /
              ENNReal.ofReal (2 * σ ^ 2 * (d : ℝ) /
                (4 * ((t + 1 : ℕ) : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2)) := hdiv_le
        _ = ENNReal.ofReal ((σ ^ 2 * (d : ℝ) / (2 * (t : ℝ))) /
              (2 * σ ^ 2 * (d : ℝ) /
                (4 * ((t + 1 : ℕ) : ℝ) / (1 - 4 * δ₀ ^ 2) + 54 / δ₀ ^ 2))) :=
            (ENNReal.ofReal_div_of_pos hden_pos_r).symm
        _ = ENNReal.ofReal (1 / (1 - 4 * δ₀ ^ 2) + K / (t : ℝ)) := by rw [hreal_div]
        _ ≤ ENNReal.ofReal r := ENNReal.ofReal_le_ofReal hval_le
    have hlim_le : Filter.limsup f Filter.atTop ≤ ENNReal.ofReal r :=
      Filter.limsup_le_of_le (by isBoundedDefault) hev
    exact not_le_of_gt hr_lt hlim_le
  · -- Lower bound: `1 ≤ Filter.limsup f atTop`
    by_contra hlt
    push_neg at hlt
    have htop : Filter.limsup f Filter.atTop ≠ ⊤ := ne_top_of_lt hlt
    have hlt1 : (Filter.limsup f Filter.atTop).toReal < 1 := by
      have := ENNReal.toReal_strict_mono ENNReal.one_ne_top hlt
      simpa using this
    let r : ℝ := ((Filter.limsup f Filter.atTop).toReal + 1) / 2
    have hr_pos : 0 < r := by
      have : 0 ≤ (Filter.limsup f Filter.atTop).toReal := ENNReal.toReal_nonneg
      dsimp only [r]; linarith
    have hr_lt1 : r < 1 := by dsimp only [r]; linarith
    have hlim_lt : Filter.limsup f Filter.atTop < ENNReal.ofReal r := by
      rw [← ENNReal.ofReal_toReal htop]
      exact (ENNReal.ofReal_lt_ofReal_iff hr_pos).mpr (by dsimp only [r]; linarith)
    have hev_lt : ∀ᶠ t : ℕ in Filter.atTop, f t < ENNReal.ofReal r :=
      Filter.eventually_lt_of_limsup_lt hlim_lt
    rw [Filter.eventually_atTop] at hev_lt
    obtain ⟨T₁, hT₁⟩ := hev_lt
    obtain ⟨T₂, hT₂⟩ := exists_nat_gt (r * (L * D ^ 2) / ((1 - r) * (σ ^ 2 * (d : ℝ))))
    let t : ℕ := max 1 (max T₁ T₂)
    have ht1 : 1 ≤ t := le_max_left _ _
    have ht_T1 : T₁ ≤ t := le_trans (le_max_left _ _) (le_max_right _ _)
    have ht_T2 : T₂ ≤ t := le_trans (le_max_right _ _) (le_max_right _ _)
    have ht_pos : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht1
    have ht1_pos : (0 : ℝ) < (t : ℝ) + 1 := by linarith
    have hft_lt : f t < ENNReal.ofReal r := hT₁ t ht_T1
    have hnum_eq := kappa_eq_one_risk_eq (d := d) (L := L) (D := D) (σ := σ) hL t ht1
    have hden_le := minimaxRate_le_stronglyConvex (d := d) (t := t + 1) (μ := L) (L := L)
      (D := D) (σ := σ) (Nat.succ_pos t) hL hL
    have hden_pos_r : 0 < σ ^ 2 * (d : ℝ) / (2 * ((t + 1 : ℕ) : ℝ)) +
        L ^ 2 * D ^ 2 / (2 * L * ((t + 1 : ℕ) : ℝ) ^ 2) := by positivity
    have hft_ge : ENNReal.ofReal ((σ ^ 2 * (d : ℝ) / (2 * (t : ℝ))) /
        (σ ^ 2 * (d : ℝ) / (2 * ((t + 1 : ℕ) : ℝ)) +
          L ^ 2 * D ^ 2 / (2 * L * ((t + 1 : ℕ) : ℝ) ^ 2))) ≤ f t := by
      dsimp only [f]
      rw [hnum_eq, ENNReal.ofReal_div_of_pos hden_pos_r]
      exact ENNReal.div_le_div_left hden_le _
    have hratio_ge : r ≤ (σ ^ 2 * (d : ℝ) / (2 * (t : ℝ))) /
        (σ ^ 2 * (d : ℝ) / (2 * ((t + 1 : ℕ) : ℝ)) +
          L ^ 2 * D ^ 2 / (2 * L * ((t + 1 : ℕ) : ℝ) ^ 2)) := by
      rw [le_div_iff₀ hden_pos_r]
      have hgt : r * (L * D ^ 2) / ((1 - r) * (σ ^ 2 * (d : ℝ))) < (t : ℝ) + 1 := by
        have : (T₂ : ℝ) ≤ (t : ℝ) := Nat.cast_le.mpr ht_T2
        linarith
      have hden_pos' : 0 < (1 - r) * (σ ^ 2 * (d : ℝ)) :=
        mul_pos (sub_pos.mpr hr_lt1) (by positivity)
      have h1 : r * (L * D ^ 2) ≤ ((t : ℝ) + 1) * ((1 - r) * (σ ^ 2 * (d : ℝ))) :=
        ((div_lt_iff₀ hden_pos').mp hgt).le
      push_cast
      have hdiff : σ ^ 2 * (d : ℝ) / (2 * (t : ℝ)) -
          r * (σ ^ 2 * (d : ℝ) / (2 * ((t : ℝ) + 1)) +
            L ^ 2 * D ^ 2 / (2 * L * ((t : ℝ) + 1) ^ 2)) =
          (σ ^ 2 * (d : ℝ) * ((t : ℝ) + 1) +
            (t : ℝ) * (((t : ℝ) + 1) * ((1 - r) * (σ ^ 2 * (d : ℝ))) - r * (L * D ^ 2))) /
            (2 * (t : ℝ) * ((t : ℝ) + 1) ^ 2) := by
        field_simp [hL.ne', ht_pos.ne', ht1_pos.ne']; ring
      have hnn : 0 ≤ (σ ^ 2 * (d : ℝ) * ((t : ℝ) + 1) +
          (t : ℝ) * (((t : ℝ) + 1) * ((1 - r) * (σ ^ 2 * (d : ℝ))) - r * (L * D ^ 2))) /
          (2 * (t : ℝ) * ((t : ℝ) + 1) ^ 2) := by
        refine div_nonneg ?_ (by positivity)
        have ha : 0 ≤ σ ^ 2 * (d : ℝ) * ((t : ℝ) + 1) := by positivity
        have hb : 0 ≤ (t : ℝ) * (((t : ℝ) + 1) * ((1 - r) * (σ ^ 2 * (d : ℝ))) - r * (L * D ^ 2)) :=
          mul_nonneg ht_pos.le (by linarith)
        linarith
      linarith
    have hcontra : ENNReal.ofReal r ≤ f t :=
      le_trans (ENNReal.ofReal_le_ofReal hratio_ge) hft_ge
    exact not_le_of_gt hft_lt hcontra

end SolveAll.NonAdaptiveAlgorithmsQueryBadPoints

/-! ## Top-Level Authoritative Target Theorem -/

section
open SolveAll.NonAdaptiveAlgorithmsQueryBadPoints

/-- **Positive Resolution of COLT 2019 Open Problem ("Do Good Algorithms Necessarily Query Bad Points?"):**
On the canonical stochastic least-squares class `InLSClass d μ L D σ` (unconstrained `W = ℝ^d`,
arbitrary orthogonally diagonalizable symmetric positive-definite Hessians `μ I ≼ H ≼ L I`, `H ≻ 0`,
`‖w*‖₂ ≤ D`, unbiased additive noise satisfying Ge et al.'s Assumption (3)
`𝔼[⟨g(w*), v⟩²] ≤ σ² ⟨v, H v⟩`), for every `d ≥ 1`, `L > 0`, `D > 0`, `σ > 0`:
1. The minimax rate `R_t*` (over all randomized adaptive `t`-query algorithms) satisfies
   `0 < R_t* < ∞` for all `t ≥ 1`.
2. **Claim (I) (Unbounded blow-up for smooth least squares `μ = 0`):** for every non-adaptive
   algorithm `alg`, every `C ∈ ℝ`, and every `T₀ : ℕ`, there exists `t ≥ max T₀ 1` with
   `sup_{P ∈ P_LS(0, L, D, σ)} 𝔼[F(w_t) - F(w*)] > C * R_t*`.
3. **Claim (II) (Infinite asymptotic ratio for `μ = 0`):** for every non-adaptive algorithm `alg`,
   `limsup_{t → ∞} (sup_{P ∈ P_LS(0, L, D, σ)} 𝔼[F(w_t) - F(w*)] / R_t*) = ⊤` (hence `> 1`).
4. **Strongly convex least squares (`0 < μ < L`, `κ = L / μ > 1`):** `0 < R_t* < ∞` for all `t ≥ 1`,
   every non-adaptive algorithm satisfies BOTH the explicit dimension-independent lower bound
   `limsup_{t → ∞} (sup_P 𝔼[F(w_t) - F(w*)] / R_t*) ≥ 1 + (1 - μ / L)² / 36 > 1` (Tier 1) AND
   the Hadamard three-lines `κ`-growth obstruction `limsup < V → L / μ ≤ 2 (2 V d)^(4 V d - 1)`
   for every `V ≥ 1` (Tier 2).
5. **Exact asymptotic optimality at `κ = 1` (`μ = L`):** `0 < R_t*(L) < ∞` for all `t ≥ 1`, and
   the explicit non-adaptive harmonic-stepsize algorithm achieves exact worst-case expected excess
   risk `σ² d / (2 k)` (zero bias) at every query `k + 1` (`k ≥ 1`) and exact asymptotic ratio
   `limsup_{t → ∞} (E_{t+1}(alg, L) / R_{t+1}*(L)) = 1`, proving that strict `> 1` separation
   (Claim (II)) fails at `κ = 1`. -/
theorem SolveAll.NonAdaptiveAlgorithmsQueryBadPoints
    {d : ℕ} {L D σ : ℝ} (hd : 0 < d) (hL : 0 < L) (hD : 0 < D) (hσ : 0 < σ) :
    (∀ t : ℕ, 1 ≤ t →
      0 < minimaxRate d (InLSClass d 0 L D σ) t ∧
      minimaxRate d (InLSClass d 0 L D σ) t < ⊤) ∧
    (∀ (alg : NonAdaptiveAlgorithm d) (C : ℝ) (T₀ : ℕ),
      ∃ t : ℕ, T₀ ≤ t ∧ 1 ≤ t ∧
        ENNReal.ofReal C * minimaxRate d (InLSClass d 0 L D σ) t <
          supNonAdaptiveRisk alg (InLSClass d 0 L D σ) t) ∧
    (∀ alg : NonAdaptiveAlgorithm d,
      Filter.limsup (fun t : ℕ =>
        supNonAdaptiveRisk alg (InLSClass d 0 L D σ) (t + 1) /
          minimaxRate d (InLSClass d 0 L D σ) (t + 1)) Filter.atTop = ⊤) ∧
    (∀ μ : ℝ, 0 < μ → μ < L →
      (∀ t : ℕ, 1 ≤ t →
        0 < minimaxRate d (InLSClass d μ L D σ) t ∧
        minimaxRate d (InLSClass d μ L D σ) t < ⊤) ∧
      (∀ alg : NonAdaptiveAlgorithm d,
        ENNReal.ofReal (1 + (1 - μ / L) ^ 2 / 36) ≤
          Filter.limsup (fun t : ℕ =>
            supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
              minimaxRate d (InLSClass d μ L D σ) (t + 1)) Filter.atTop ∧
        (∀ V : ℝ, 1 ≤ V →
          Filter.limsup (fun t : ℕ =>
            supNonAdaptiveRisk alg (InLSClass d μ L D σ) (t + 1) /
              minimaxRate d (InLSClass d μ L D σ) (t + 1)) Filter.atTop < ENNReal.ofReal V →
          L / μ ≤ 2 * rpowa (2 * V * (d : ℝ)) (4 * V * (d : ℝ) - 1)))) ∧
    ((∀ t : ℕ, 1 ≤ t →
      0 < minimaxRate d (InLSClass d L L D σ) t ∧
      minimaxRate d (InLSClass d L L D σ) t < ⊤) ∧
     (∃ alg : NonAdaptiveAlgorithm d,
      (∀ k : ℕ, 1 ≤ k →
        supNonAdaptiveRisk alg (InLSClass d L L D σ) (k + 1) =
          ENNReal.ofReal (σ ^ 2 * (d : ℝ) / (2 * (k : ℝ)))) ∧
      Filter.limsup (fun t : ℕ =>
        supNonAdaptiveRisk alg (InLSClass d L L D σ) (t + 1) /
          minimaxRate d (InLSClass d L L D σ) (t + 1)) Filter.atTop = 1)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro t ht
    exact ⟨minimaxRate_pos hd ht hL hL.le hD hσ,
      lt_of_le_of_lt (minimaxRate_le_smooth ht hL) ENNReal.ofReal_lt_top⟩
  · intro alg C T₀
    exact smooth_unbounded_gap alg hd hL hD hσ C T₀
  · intro alg
    exact smooth_limsup_eq_top alg hd hL hD hσ
  · intro μ hμ hμL
    refine ⟨?_, ?_⟩
    · intro t ht
      exact ⟨minimaxRate_pos hd ht hL hμL.le hD hσ,
        lt_of_le_of_lt (minimaxRate_le_stronglyConvex ht hμ hL) ENNReal.ofReal_lt_top⟩
    · intro alg
      refine ⟨stronglyConvex_limsup_ge_trace_bound alg hd hμ hμL hD hσ, ?_⟩
      intro V hV hlim
      exact stronglyConvex_hadamard_kappa_bound alg hd hμ hμL hD hσ hV hlim
  · refine ⟨?_, ?_⟩
    · intro t ht
      exact ⟨minimaxRate_pos hd ht hL le_rfl hD hσ,
        lt_of_le_of_lt (minimaxRate_le_stronglyConvex ht hL hL) ENNReal.ofReal_lt_top⟩
    · exact ⟨sgdHarmonic d L, kappa_eq_one_risk_eq hL,
        kappa_eq_one_limsup_eq_one hd hL hD hσ⟩

end
