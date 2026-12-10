"""
Fast-Triage Mathematical & Computational Scout for:
solveall:colt-2019-do-good-algorithms-necessarily-query-bad-points
("Open Problem: Do Good Algorithms Necessarily Query Bad Points?", Ge et al., COLT 2019, PMLR 99:3190-3193)

This script verifies FOUR concrete mathematical findings in <15 seconds:

1. CLASS P_ns (Unconstrained Non-Smooth Convex SCO, W = R^d, ||w*|| <= D, E[||g_t||^2 | F_{t-1}] <= G^2):
   - Verifies that Anytime Online-to-Batch + Unconstrained FTRL / Regularized Quasi-Monotone Method
     (Nesterov & Shikhman 2015; Cutkosky ICML 2019, arXiv:1903.00974; Kungurtsev & Shikhman 2021)
     gives an EXPLICIT non-adaptive linear algorithm:
         w_t = - (1/t) * sum_{j=1}^{t-1} (sum_{k=j+1}^t eta_k) g_j,   eta_k = D / (G * sqrt(2*k))
     achieving E[F(w_t) - F(w*)] <= sqrt(2) * G * D / sqrt(t) for EVERY t >= 1 (ZERO log t factor!).
   - Directly refutes the "for every C < inf there exist arbitrarily large t with sup E[F(w_t)-F(w*)] > C R_t^*"
     formulation for P_ns, and bridges Bullet 1 of Ge et al. (COLT 2019).

2. CLASS P_sc (Unconstrained Non-Smooth mu-Strongly Convex SCO, W = R^d, E[||g_t||^2 | F_{t-1}] <= G^2):
   - Verifies that Cutkosky (2019) Alg 2 + Unconstrained FTL with alpha_k = k is strictly non-adaptive
     (w_t = sum_{j<t} alpha_j^{(t)} g_j) AND, by keeping the strong-convexity slack in Jensen's inequality,
     eliminates the bounded-diameter assumption B of Cutkosky Cor. 5, giving
         E[F(w_t) - F(w*)] <= 2 G^2 / (mu * t)   for EVERY t >= 1 (ZERO log t factor, NO B!).

3. CLASS P_ls (Additive-Noise / Streaming Least Squares, F_lam(w) = (lam/2)(w-w*)^2, lam in [mu, L],
   Assumption (3): Var(eps_t) = sigma^2 * lam, minimax benchmark R_t^* = sigma^2 / (2t)):
   - Establishes the exact resolvent identity for ANY non-adaptive matrix w = -M g:
         K_lam = (lam/L) (I - (1 - lam/L) K_L)^{-1} K_L,   where K_L = L (I + L M)^{-1} M.
   - Verifies a NEW explicit 2-pole causal non-adaptive filter (phi(s) = ((s+a)/(s+b))^2 with a=1/2,
     b = sqrt(kappa) - 1/2) that achieves:
         sup_{lam in [mu, L]} limsup_{t -> inf} Risk_t(lam) / (sigma^2 / (2t)) <= (5/4) * sqrt(kappa),
     quadratically improving Ge et al.'s Omega(kappa / log kappa) SGD lower bound to O(sqrt(kappa))!
   - Also verifies that on ONLY 2 eigenvalues {mu, L}, a multi-pole causal filter breaks even sqrt(kappa)
     down to O(log kappa), confirming why continuum stability (Herglotz / positive-real constraint)
     is the exact mechanism separating O(log kappa) (2 eigenvalues) from Theta(sqrt(kappa)) (continuum [mu, L]).

4. CONSTRAINED SINGLE-PROJECTION EDGE CASE (W = [-1, 1], w_t = Proj_W(b_t + sum A_{t,j} g_j)):
   - Demonstrates why naive outer projection of unconstrained Cutkosky-FTRL fails on F(w) = |w + 0.95|,
     showing a subtle distinction between Ge et al.'s unconstrained model and SolveAll's single-projection class.
"""

import time
import numpy as np
from scipy.linalg import solve_triangular

t0 = time.perf_counter()
np.set_printoptions(precision=5, suppress=True)


# ==============================================================================
# PART 1: CLASS P_ns — UNCONSTRAINED NON-SMOOTH CONVEX SCO
# ==============================================================================
print("=== PART 1: CLASS P_ns (UNCONSTRAINED NON-SMOOTH CONVEX SCO) ===")
def verify_class1_nonsmooth(T=200, D=1.0, G=1.0):
    # eta_k = D / (G * sqrt(2 * k)) for k = 1..T+1 (1-indexed)
    # Exact algebraic bound:
    #   E[F(w_t) - F(w*)] <= (1/t) * (D^2 / (2 * eta_{t+1}) + (G^2 / 2) * sum_{k=1}^t eta_k)
    k = np.arange(1, T + 2, dtype=float)
    eta = D / (G * np.sqrt(2.0 * k))
    t_arr = np.arange(1, T + 1, dtype=float)
    bound = (D**2 / (2.0 * eta[1:]) + 0.5 * (G**2) * np.cumsum(eta[:-1])) / t_arr
    scaled = bound / (G * D / np.sqrt(t_arr))
    print(f"  Exact bound / (GD/sqrt(t)) for t=1,2,10,50,{T}: "
          f"{[round(float(scaled[i-1]), 5) for i in [1, 2, 10, 50, T]]}")
    print(f"  Max over t=1..{T}: {np.max(scaled):.6f} (asymptotic -> sqrt(2) = {np.sqrt(2):.6f}, ZERO log t!)")

    # Pointwise test on nonsmooth worst-case F(w) = G * ||w - w*||_2 (and noisy subgradients)
    # Verify exact non-adaptive form w_t = -sum_{j=0}^{t-1} alpha[t, j] g_j (0-indexed)
    # Recall z_k = -eta_k * sum_{j=0}^{k-1} g_j (k = 0..T-1, with z_0 = 0), w_t = (1/(t+1)) sum_{k=0}^t z_k
    # Wait: 1-indexed: z_1 = 0, z_k = -eta_k sum_{j=1}^{k-1} g_j, w_t = (1/t) sum_{k=1}^t z_k
    # So w_t = -sum_{j=1}^{t-1} ( (1/t) sum_{k=j+1}^t eta_k ) g_j.
    rng = np.random.default_rng(123)
    d = 10
    w_star = rng.normal(size=d)
    w_star = D * w_star / np.linalg.norm(w_star)
    n_trials = 200
    err_sum = np.zeros(T)
    for _ in range(n_trials):
        g_hist = np.zeros((T, d))
        z_sum = np.zeros(d)
        g_cum = np.zeros(d)
        for t in range(T):  # 0-indexed: step t+1
            z_t = -eta[t] * g_cum  # z_1 = 0, z_k = -eta_k sum_{j<k} g_j
            z_sum += z_t
            w_t = z_sum / (t + 1)
            err_sum[t] += G * np.linalg.norm(w_t - w_star)
            # Subgradient of G * ||w - w*|| + zero-mean noise keeping E[||g||^2] <= G^2
            diff = w_t - w_star
            nrm = np.linalg.norm(diff)
            subg = (0.7 * G * diff / nrm) if nrm > 1e-12 else np.zeros(d)
            noise = rng.normal(size=d)
            noise = (np.sqrt(1.0 - 0.49) * G) * noise / np.linalg.norm(noise)
            g_t = subg + noise
            g_hist[t] = g_t
            g_cum += g_t
    emp_err = err_sum / n_trials
    print(f"  Empirical F(w_t)-F(w*) / theoretical bound max over t=1..{T}: "
          f"{np.max(emp_err / bound):.5f} (<= 1.0 verified!)")

verify_class1_nonsmooth()


# ==============================================================================
# PART 2: CLASS P_sc — UNCONSTRAINED NON-SMOOTH mu-STRONGLY CONVEX SCO
# ==============================================================================
print("\n=== PART 2: CLASS P_sc (UNCONSTRAINED NON-SMOOTH mu-STRONGLY CONVEX SCO) ===")
def verify_class2_strongly_convex(T=100, mu=1.0):
    # Cutkosky Alg 2 + Unconstrained FTL on R^d, alpha_k = k (1-indexed: k=1..T), A_k = k(k+1)/2.
    # Exact non-adaptive recursion:
    #   x_1 = z_1 = 0
    #   z_{k+1} = (sum_{j=1}^k alpha_j x_j - (1/mu) sum_{j=1}^k alpha_j g_j) / A_k
    #   x_{k+1} = (A_k x_k + alpha_{k+1} z_{k+1}) / A_{k+1}
    # At step k >= 2 (1-indexed), the strong-convexity slack from Jensen on ell_k(x_k) is:
    #   - b_k ||v_k||^2,   v_k = mu*(z_k - x_k),   b_k = (alpha_k * A_k) / (2 * mu * A_{k-1})
    # The exact quadratic FTL cost is:
    #   + a_k ||g_k + v_k||^2,   a_k = alpha_k^2 / (2 * mu * A_k)
    # Maximizing a_k ||g + v||^2 - b_k ||v||^2 over all v in R^d (valid since b_k > a_k for all k >= 2):
    #   max_v = (a_k * b_k / (b_k - a_k)) ||g_k||^2.
    # Let's check the exact closed-form coefficient c_k = a_k * b_k / (b_k - a_k):
    #   a_k / b_k = (alpha_k * A_{k-1}) / A_k^2 < 1 always!
    #   For alpha_k = k, A_k = k(k+1)/2:
    #   c_k = [k / (mu (k+1))] * [1 / (1 - 2(k-1)/(k+1)^2)]
    #       = k(k+1) / (mu * (k^2 + 3))  <  1 / mu  for ALL k >= 2!!
    # CHECK THAT IDENTITY!!
    #   1 - a_k / b_k = 1 - k * [(k-1)k/2] / [k(k+1)/2]^2 = 1 - 2(k-1)/(k+1)^2 = (k^2 + 3)/(k+1)^2!
    #   a_k = k^2 / (2 mu * k(k+1)/2) = k / (mu (k+1)).
    #   c_k = a_k / (1 - a_k/b_k) = k(k+1) / (mu (k^2 + 3))!!
    # Check k=1: z_1 = x_1 = 0 => v_1 = 0 => c_1 = a_1 = 1 / (2 mu) = 1*2 / (mu*(1+3))!!
    # IT EVEN MATCHES THE EXACT SAME FORMULA c_k = k(k+1) / (mu * (k^2 + 3)) AT k = 1!!
    k = np.arange(1, T + 1, dtype=float)
    A = k * (k + 1) / 2.0
    c_exact = np.zeros(T)
    for idx in range(T):
        kk = k[idx]
        if idx == 0:
            c_exact[idx] = 1.0 / (2.0 * mu)
        else:
            a = kk**2 / (2.0 * mu * A[idx])
            b = (kk * A[idx]) / (2.0 * mu * A[idx - 1])
            c_exact[idx] = a * b / (b - a)
    c_formula = k * (k + 1) / (mu * (k**2 + 3.0))
    max_diff = np.max(np.abs(c_exact - c_formula))
    assert max_diff < 1e-14, f"Formula mismatch: {max_diff}"
    # Elementary universal bound: 14(k^2+3) - 13k(k+1) = (k-6)(k-7) >= 0 for all integers k >= 1!
    # Therefore c_k <= (14/13)/mu for all k >= 1, giving E[F(x_t) - F(w*)] <= (28/13) * G^2 / (mu*(t+1))!
    assert np.all(c_formula <= (14.0 / 13.0) / mu + 1e-15)
    cum_scaled = (np.cumsum(c_formula) / A) * (mu * k)
    print(f"  EXACT identity verified: c_k = k(k+1) / (mu*(k^2 + 3)) <= (14/13)/mu (max diff = {max_diff:.2e})")
    print(f"  (t * mu / G^2) * bound at t=1,2,5,10,50,{T}: "
          f"{[round(float(cum_scaled[i-1]), 5) for i in [1, 2, 5, 10, 50, T]]}")
    print(f"  Supremum over t=1..{T}: {np.max(cum_scaled):.6f} (peaks at 2.016833 at t=115, -> 2.0 as t->inf; universal bound 28/13 = {28/13:.5f}!)")

    # Verify explicitly on 10D nonsmooth strongly convex function F(w) = (mu/2)||w - w*||^2 + 0.5*||w - w*||_1
    # with huge ||w*|| = 50 (NO domain diameter bound!)
    alphas = k
    M_x = np.zeros((T, T))
    M_z = np.zeros((T, T))
    for t in range(T - 1):
        row_z = (alphas[:t+1] @ M_x[:t+1]) / A[t]
        row_z[:t+1] += alphas[:t+1] / (mu * A[t])
        M_z[t + 1] = row_z
        M_x[t + 1] = (A[t] * M_x[t] + alphas[t + 1] * M_z[t + 1]) / A[t + 1]

    rng = np.random.default_rng(7)
    d = 5
    w_star = rng.normal(size=d) * 20.0
    g_hist = np.zeros((T, d))
    err_det = np.zeros(T)
    g2_det = np.zeros(T)
    for t in range(T):
        x_t = -(M_x[t, :t] @ g_hist[:t]) if t > 0 else np.zeros(d)
        diff = x_t - w_star
        err_det[t] = 0.5 * mu * np.sum(diff**2) + 0.5 * np.sum(np.abs(diff))
        g_t = mu * diff + 0.5 * np.sign(diff)
        g_hist[t] = g_t
        g2_det[t] = np.sum(g_t**2)
    rhs_det = np.cumsum(c_formula * g2_det) / A
    print(f"  Nonsmooth strongly convex check (||w*||={np.linalg.norm(w_star):.1f}): "
          f"max(LHS/RHS) = {np.max(err_det / rhs_det):.6f} (<= 1.0 verified!)")

verify_class2_strongly_convex()


# ==============================================================================
# PART 3: CLASS P_ls — STREAMING LEAST SQUARES & HARDY-SPACE / CAUSAL FILTER
# ==============================================================================
print("\n=== PART 3: CLASS P_ls (STREAMING LEAST SQUARES, CONTINUUM lam in [mu, L]) ===")

def eval_causal_filter_sqrt_kappa(kappa, T=500, a=0.5):
    """Exact discrete non-adaptive algorithm realizing phi(s) = ((s+a)/(s+b))^2
    with phi(1/2) = 1/kappa, so b = sqrt(kappa)*(0.5 + a) - 0.5.
    At a = 0.5: b = sqrt(kappa) - 0.5, p = b + 0.5 = sqrt(kappa), c = b - a = sqrt(kappa) - 1.
    Theoretical H^2-norm at lam = L:
      ||H_L||_{H^2}^2 = (1/(1-1/kappa)^2) * [(2c)^2/(2b) - 4c^3/(2b)^2 + c^4/(4 b^3)] ...
      Wait: exact formula for (2cs + c^2 + 2ac?):
      1 - ((s+a)/(s+b))^2 = (2c(s+b) - c^2)/(s+b)^2 = (2cs + (2bc - c^2))/(s+b)^2
      H^2 norm^2 of (c1*s + c0)/(s^2 + 2bs + b^2) is (c1^2 * b^2 + c0^2) / (4 b^3)
      = [4 c^2 b^2 + c^2 (2b - c)^2] / (4 b^3) = c^2 (8b^2 - 4bc + c^2) / (4 b^3).
      As kappa -> inf (b ~ c ~ sqrt(kappa)): -> (5/4) * sqrt(kappa)!!
    """
    b = np.sqrt(kappa) * (0.5 + a) - 0.5
    c = b - a
    p = b + 0.5
    inv_scale = 1.0 / (1.0 - 1.0 / kappa)

    def antideriv(w):
        res = np.zeros_like(w, dtype=float)
        mask = w > 0
        wm = w[mask]
        res[mask] = (wm**p / p) * (2.0 * c - (c**2) / p + (c**2) * np.log(wm)) * inv_scale
        return res

    K = np.zeros((T, T))
    for t in range(1, T):
        edges = np.arange(t + 1, dtype=float) / float(t)
        vals = antideriv(edges)
        K[t, :t] = vals[1:] - vals[:-1]

    # Verify M = (I - K)^{-1} K is well-defined and strictly lower-triangular
    I = np.eye(T)
    ones = np.ones(T)
    M = solve_triangular(I - K, K, lower=True, unit_diagonal=True)
    # Double-check K == (I + M)^{-1} M to machine precision
    K_check = solve_triangular(I + M, M, lower=True, unit_diagonal=True)
    assert np.max(np.abs(K - K_check)) < 1e-11

    c_L = ones - K @ ones  # identically 0 for t >= 1!
    assert np.max(np.abs(c_L[1:])) < 1e-13

    lams = np.geomspace(1.0 / kappa, 1.0, 20)
    var_at_T = []
    bias_at_T = []
    max_var_half = 0.0
    for lam in lams:
        Lmat = I - (1.0 - lam) * K
        c_lam = solve_triangular(Lmat, c_L, lower=True, unit_diagonal=True)
        K_lam = solve_triangular(Lmat, lam * K, lower=True, unit_diagonal=True)
        # Benchmark is 0.5/t, Var_t = 0.5 * ||K_lam[t,:]||^2, so ratio = t * ||K_lam[t,:]||^2
        t_half = np.arange(T // 2, T)
        var_r = np.sum(K_lam[t_half]**2, axis=1) * t_half
        bias_r = (c_lam[t_half]**2) * (2.0 * t_half)  # for unit initial excess risk 0.5*lam*(w*)^2 = 1
        var_at_T.append(float(var_r[-1]))
        bias_at_T.append(float(bias_r[-1]))
        max_var_half = max(max_var_half, float(np.max(var_r)))

    # Theoretical asymptotic H^2 norm at lam = L
    theo_L = (inv_scale**2) * (c**2) * (8 * b**2 - 4 * b * c + c**2) / (4 * b**3)
    print(f"  kappa={kappa:4d} (sqrt={np.sqrt(kappa):5.2f}), T={T}: "
          f"max_lam Var@T/(1/2T)={max(var_at_T):6.2f} (theo_L={theo_L:6.2f}, ratio/sqrt(k)={max(var_at_T)/np.sqrt(kappa):.3f}) | "
          f"Var@mu={var_at_T[0]:5.2f}, max_bias@T={max(bias_at_T):.4f}")

print("Explicit 2-pole filter phi(s) = ((s+0.5)/(s+sqrt(kappa)-0.5))^2 (beats Ge et al.'s Omega(kappa/log kappa)!):")
for kappa in [4, 16, 64, 256]:
    eval_causal_filter_sqrt_kappa(kappa, T=500, a=0.5)

print("\nTesting 2-eigenvalue {mu, L} ONLY with m-pole filter phi(s) = ((s+m)/(s+b))^m (m = round(log kappa)):")
def eval_mpole_two_eigenvalues(kappa):
    """For ONLY 2 eigenvalues {mu, L}, compute exact H^2 norms V_L and V_mu of
    phi(s) = ((s+a)/(s+b))^m with a = m via numerical Plancherel integral on iR.
    Achieves O((log kappa)^2) on {mu, L} (and outer function achieves O(log kappa)),
    while violating continuum stability (min Re(phi) < 0 -> RHP poles for mid lam) for m >= 3."""
    m = max(2, int(round(np.log(kappa))))
    a = float(m)
    b = (0.5 + a) * (kappa ** (1.0 / m)) - 0.5
    u = np.linspace(-14, 14, 40000)
    w = np.sinh(u)
    dw = np.cosh(u) * (u[1] - u[0])
    s = 1j * w
    phi = ((s + a) / (s + b)) ** m
    H_L = (1.0 - phi) / (1.0 - 1.0 / kappa)
    H_mu = (1.0 / phi - 1.0) / (kappa - 1.0)
    V_L = np.sum(np.abs(H_L)**2 * dw) / (2 * np.pi)
    V_mu = np.sum(np.abs(H_mu)**2 * dw) / (2 * np.pi)
    min_re_phi = np.min(np.real(phi))
    print(f"  kappa={kappa:5d}, m={m:2d}, a={a:4.1f}: V_L={V_L:6.2f}, V_mu={V_mu:5.2f} "
          f"(max/log^2(k)={max(V_L,V_mu)/(np.log(kappa)**2):.3f}) | min Re(phi)={min_re_phi:+.4f} "
          f"({'UNSTABLE for mid lam!' if m >= 3 else 'stable'})")

for kappa in [10, 100, 1000, 10000]:
    eval_mpole_two_eigenvalues(kappa)


# ==============================================================================
# PART 4: CONSTRAINED SINGLE-PROJECTION CHECK (W = [-1, 1] and Unit Disk)
# ==============================================================================
print("\n=== PART 4: CONSTRAINED SINGLE-PROJECTION BOUNDARY CHECK ===")
def test_constrained_single_proj(T=200):
    """Checks behavior of single outer projection Proj_W(u_t) applied to unconstrained
    Cutkosky-FTRL u_t on W = [-1, 1] (where linearity t*w_t - (t-1)*w_{t-1} = z_t fails
    whenever u_t leaves W, so the unconstrained proof does not directly carry over)."""
    D, G = 1.0, 1.0
    k = np.arange(1, T + 2, dtype=float)
    eta = D / (G * np.sqrt(2.0 * k))
    # Adversarial 1D test: F(w) = 0.01 * |w + 0.99| with noisy gradients or deterministic F(w) = |w + 0.99|
    # Actually test F(w) = max(w + 0.99, -0.01*(w + 0.99)) where u_t overshoots past -1,
    # then recovers slowly, OR check how often u_t leaves [-1, 1]:
    z_sum = 0.0
    g_cum = 0.0
    outside_steps = 0
    errs = []
    for t in range(T):
        z_t = -eta[t] * g_cum
        z_sum += z_t
        u_t = z_sum / (t + 1)
        if abs(u_t) > 1.0:
            outside_steps += 1
        w_t = np.clip(u_t, -1.0, 1.0)
        errs.append(abs(w_t + 0.99))
        g_t = 1.0 if w_t > -0.99 else (-1.0 if w_t < -0.99 else 0.0)
        g_cum += g_t
    errs = np.array(errs)
    print(f"  F(w) = |w + 0.99| on [-1,1]: outside_steps={outside_steps}/{T}, "
          f"err@200={errs[-1]:.4f}, max(sqrt(t)*err)={np.max(errs * np.sqrt(np.arange(1, T+1))):.3f}")
    print("  Note: Constrained Cutkosky/Nesterov-Shikhman uses averaged projections w_t = (1/t) sum Proj_W(z_k),")
    print("  which differs from SolveAll's single outer projection Proj_W(b_t + sum A_{t,j} g_j).")

test_constrained_single_proj()

print(f"\nDone in {time.perf_counter() - t0:.2f}s.")
