# Lean 4 formalization and scripts for anytime query sub-optimality of non-adaptive algorithms in stochastic least squares

[Hexagon 2612.01041v1](https://hexagonmath.org/2612.01041v1) · [Single-column PDF](reading-edition/main.pdf) · [LaTeX source](reading-edition/main.tex)

Companion repository for the preprint *Anytime Query Sub-Optimality of Non-Adaptive First-Order
Algorithms in Stochastic Least Squares* (Samuil Petkov).

<!-- mathematical-illustration -->
## Can the next guess be as good as the final answer?

A noisy gradient tells an optimizer which way to step. The point where it asks for that gradient is a *query*. The optimizer can return an average of many queries, even if the queries themselves keep jumping around. Ge and coauthors asked at COLT 2019 whether an algorithm can keep its queries competitive whenever we stop it.

Petkov gives a partial answer for least squares with additive noise of finite support and queries formed from past gradients using fixed matrices and offsets. Compare a query’s worst-case expected excess loss with the best worst-case risk achievable using the same query budget. Without a positive lower bound on curvature, **the ratio is unbounded** for every such algorithm, even arbitrarily late. With positive but unequal curvature bounds the paper proves a strict asymptotic gap. When the bounds coincide, steps proportional to $1/t$ attain the optimal asymptotic ratio. The streaming model with multiplicative noise remains open here.

![On the same noisy quadratic, fixed steps keep the next query at plus or minus one, while harmonic steps follow a running mean and reduce the expected loss.](docs/intuition/motion.gif)

This example shows the equal-curvature exception on $F(w)=w^2/2$ with independent equiprobable gradient errors of $\pm1$, pairing one simulated trajectory with exact expected losses.

[Reproduce the animation](docs/intuition/make_motion.py)
<!-- /mathematical-illustration -->

## Contents

| File | What it is |
|---|---|
| `Proof.lean` | Single-file Lean 4 formalization (8,335 lines). SHA-256 `5ae5f94c772505062e8795be6cb8d4f881318970d44fc4b02f153f1fbd5aa9d4`, as cited in the paper. |
| `CheckAxioms.lean` | Prints the axioms used by the main theorem. |
| `scripts/scout.py`, `scripts/explore_verify_final.py` | Python scripts for the numerical companions described in Section 7 of the paper (not formally verified). |
| `lakefile.toml`, `lake-manifest.json`, `lean-toolchain` | Lean 4.27.0 with Mathlib `v4.27.0` (commit `a3a10db0e9d66acbebf76c5e6a135066525ac900`). |

## Main theorem

`SolveAll.NonAdaptiveAlgorithmsQueryBadPoints` states Theorem 1.2 of the paper. For `d ≥ 1` and
`L, D, σ > 0`, on the additive-noise stochastic least-squares classes `InLSClass d μ L D σ`
(finite-support noise laws satisfying Ge et al.'s Assumption (3)) and for every non-adaptive
affine-matrix algorithm `w_k = b_k + Σ_{j<k} A_{k,j} g_j`:

1. `0 < R_t*(0) < ∞` for every `t ≥ 1`;
2. at `μ = 0`, the worst-case risk of the queries exceeds `C · R_t*(0)` at arbitrarily large `t`, for every `C`;
3. at `μ = 0`, `limsup_t E_{t+1}(alg, 0) / R_{t+1}*(0) = ∞`;
4. for `0 < μ < L`: `0 < R_t*(μ) < ∞`, `limsup ≥ 1 + (1 - μ/L)^2 / 36`, and `limsup < V` with `V ≥ 1`
   implies `L/μ ≤ 2 (2Vd)^(4Vd-1)`;
5. at `μ = L`: `0 < R_t*(L) < ∞`, and there exists a non-adaptive algorithm (in the proof, harmonic-stepsize
   SGD `sgdHarmonic`) with worst-case risk exactly `σ² d / (2k)` at query `k + 1` and `limsup = 1`.

So, in this additive-noise model, the COLT 2019 question is answered affirmatively at `μ = 0`, only in the
weaker `limsup > 1` sense for `0 < μ < L`, and negatively at `μ = L`. The streaming (multiplicative-noise)
least-squares oracle, the constrained case, the non-smooth and gradient-norm cases, and the
condition-number gap are not addressed by the Lean file.

The file imports Mathlib for real analysis, `ENNReal`, matrices and Fréchet derivatives, and builds its own
lightweight complex numbers, exponential, logarithm and a discrete Hadamard three-lines theorem instead of
using Mathlib's complex-analysis library. Section 1.1, Remark 1.3 of the paper (including the extension
from finite-support noise laws to general laws and the `Ω(log κ / (d log log κ))` inversion) and the
Python scripts are not formalized.

## Checking

```
lake exe cache get
lake build
lake env lean CheckAxioms.lean
```

Expected axiom output: `[propext, Classical.choice, Quot.sound]`. The file contains no `sorry`,
`admit`, `axiom`, `native_decide`, `implemented_by` or `extern`.

## AI use

The formalization, scripts and paper drafts were produced by Google Gemini 4 Neon (via Google Antigravity
agents) under the author's direction; Anthropic Claude was used for read-only audits and for applying the
resulting corrections. See the AI-use statement in the paper.
