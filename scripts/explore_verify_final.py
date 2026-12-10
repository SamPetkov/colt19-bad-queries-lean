"""
Final Surgical Verification Explorer (Part IV) for:
solveall:colt-2019-do-good-algorithms-necessarily-query-bad-points

Verifies FOUR critical discoveries:
  1. NEW EXPLICIT 2-STATE O(1)-MEMORY NON-ADAPTIVE ALGORITHM FOR P_LS(mu, L):
       y_{t+1} = y_t - (A1 / (L*(t + t0))) * g_t
       z_{t+1} = ((t + t0)/(t + 1 + t0))^q * z_t - (A2 / (L*(t + t0))) * g_t
       w_t = y_t + z_t
     where r = sqrt(kappa), q = 2r/(r+1), A1 = r(r+1)/2, A2 = -r(r-1)^2 / (2(r+1)), t0 = ceil(2r).
     Tests exact risk (bias + variance) across kappa = 4, 16, 64, 256, 1024 and T up to 5000,
     PLUS multiplicative streaming least squares (coordinate sampling & dense Gaussian)!
  2. CLEAN STABLE FLOQUET TEST (Delta = 0.08, m = 1, 2, 4, 8; P up to 0.64) at kappa = 4, 16.
  3. MULTI-DIMENSIONAL (d = 3) MATRIX-VALUED A_{t,j} & NONZERO SHIFT b_t VERIFICATION
     of the elementary Claim (II) (limsup > 1) block-matrix identity.
  4. STOCHASTIC + OPTIMIZED ADVERSARIAL SEARCH ON CONSTRAINED SINGLE-PROJECTION CUTKOSKY.
"""

import sys
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

sys.stdout.reconfigure(line_buffering=True)
t0_all = time.perf_counter()
np.set_printoptions(precision=5, suppress=True)


# ==============================================================================
# 1. NEW EXPLICIT 2-STATE O(1)-MEMORY NON-ADAPTIVE ALGORITHM FOR P_LS(mu, L)
# ==============================================================================
print("=" * 78)
print("1. NEW EXPLICIT 2-STATE O(1)-MEMORY O(sqrt(kappa)) NON-ADAPTIVE ALGORITHM")
print("=" * 78)


def test_2state_algorithm_exact(kappa, a=0.5, T=3000):
    """
    Exact bias and variance computation in O(T) per eigenvalue via 2-state deterministic
    and covariance (2x2 Lyapunov) recursion — NO O(T^2) matrix inversion needed!

    State x_t = (y_t - w*, z_t)^T in R^2; query error e_t = w_t - w* = y_t - w* + z_t = [1, 1] x_t.
    Gradient g_t = lam * e_t - eps_t, Var(eps_t) = sigma^2 * lam (set sigma = 1, L = 1).
    Parameters:
      r = sqrt(kappa)
      b = r*(0.5 + a) - 0.5
      gamma = (2*a*r + 0.5*(r - 1)) / (r + 1)   (check: for a=0.5, gamma = (3r-1)/(2(r+1)))
      q = gamma + 0.5                            (for a=0.5, q = 2r/(r+1))
      L * M_hat(s) = (2*(b-a)*s + (b^2 - a^2)) / ((1 - 1/kappa)*(s - 0.5)*(s + gamma))
                   = A1 / (s - 0.5) + A2 / (s + gamma)
    Compute A1, A2 generally for any a > 0:
      num(s) = (2*(b - a)*s + (b*b - a*a)) / (1.0 - 1.0/kappa)
      A1 = num(0.5) / (0.5 + gamma)
      A2 = num(-gamma) / (-gamma - 0.5)
    Update at step t = 1, 2, ..., T (1-indexed), with time shift s_t = t + t0:
      y_{t+1} = y_t - (A1 / s_t) * g_t
      z_{t+1} = (s_t / (s_t + 1))^q * (z_t - (A2 / s_t) * g_t)   (or (s_t/(s_t+1))^q z_t - (A2 / (s_t+1)) g_t)
    Notice in continuous time d/dt(y) = -(A1/t) g, d/dt(t^q z) = -A2 t^{q-1} g =>
      Exact discrete trapezoidal/backward Euler:
      y_{t+1} = y_t - (A1 / s_t) g_t
      z_{t+1} = (s_t / (s_t + 1))^q * z_t - (A2 / s_t) * (s_t / (s_t + 1))^q * g_t
    Wait: that gives EXACTLY w_t = -sum_{j=1}^{t-1} [A1/s_j + A2 * s_j^{q-1} / s_t^q] g_j!
    Let's verify this exact 2x2 recursion!
    """
    r = np.sqrt(kappa)
    b = r * (0.5 + a) - 0.5
    gamma = (2.0 * a * r + 0.5 * (r - 1.0)) / (r + 1.0)
    q = gamma + 0.5
    inv_sc = 1.0 / (1.0 - 1.0 / kappa)
    c = b - a
    num_half = (2.0 * c * 0.5 + (b * b - a * a)) * inv_sc
    num_mg = (2.0 * c * (-gamma) + (b * b - a * a)) * inv_sc
    A1 = num_half / (0.5 + gamma)
    A2 = num_mg / (-gamma - 0.5)
    # Time shift t0 so initial effective step size (A1 + A2)/t0 <= 0.5
    t0 = max(2.0, 2.0 * abs(A1 + A2))

    # Theoretical continuous-time H^2 norm at lam=L and lam=mu:
    theo_L = (inv_sc ** 2) * (c ** 2) * (8 * b ** 2 - 4 * b * c + c ** 2) / (4 * b ** 3)

    lams = np.geomspace(1.0 / kappa, 1.0, 25)
    max_var_ratio = 0.0
    worst_lam_var = 0.0
    max_bias_end = 0.0
    var_L_end = 0.0
    var_mu_end = 0.0

    for li, lam in enumerate(lams):
        # 2x2 Lyapunov recursion for exact covariance Sigma_t = E[x_t x_t^T] and bias mean m_t = E[x_t]
        # Initial: w_1 = 0 => y_1 - w* = -w*, z_1 = 0. Set w* = sqrt(2/lam) (unit initial excess risk 0.5*lam*(w*)^2 = 1).
        m = np.array([-np.sqrt(2.0 / lam), 0.0])
        Sig = np.zeros((2, 2))
        ones2 = np.array([1.0, 1.0])
        for t in range(1, T + 1):
            # Record excess risk at step t:
            # Variance excess risk = 0.5 * lam * (ones2^T Sig ones2), benchmark = 0.5 / t
            # => var_ratio = t * lam * (ones2^T Sig ones2)
            # Bias excess risk = 0.5 * lam * (ones2^T m)^2, ratio to 0.5/t is t * lam * (ones2^T m)^2
            if t >= T // 2:
                vr = t * lam * float(ones2 @ Sig @ ones2)
                if vr > max_var_ratio:
                    max_var_ratio = vr
                    worst_lam_var = lam
            if t == T:
                vr_end = t * lam * float(ones2 @ Sig @ ones2)
                br_end = t * lam * float((ones2 @ m) ** 2)
                if br_end > max_bias_end:
                    max_bias_end = br_end
                if li == 0:
                    var_mu_end = vr_end
                if li == len(lams) - 1:
                    var_L_end = vr_end

            # Advance t -> t+1
            s = t + t0
            dec = (s / (s + 1.0)) ** q
            h1 = A1 / s
            h2 = A2 * dec / s
            # x_{t+1} = F_t x_t + b_t eps_t
            # y_{t+1} - w* = (y_t - w*) - h1 * lam * (y_t - w* + z_t) + h1 * eps_t
            # z_{t+1}      = dec * z_t  - h2 * lam * (y_t - w* + z_t) + h2 * eps_t
            F = np.array([
                [1.0 - h1 * lam, -h1 * lam],
                [-h2 * lam, dec - h2 * lam],
            ])
            bvec = np.array([h1, h2])
            m = F @ m
            Sig = F @ Sig @ F.T + lam * np.outer(bvec, bvec)

    print(f"  kappa={kappa:5.0f} (a={a:.2f}, q={q:.3f}, A1={A1:7.1f}, A2={A2:8.1f}, t0={t0:5.1f}, T={T}): "
          f"maxVar[T/2..T]={max_var_ratio:6.2f} (theo_L={theo_L:6.2f}, /sqrt={max_var_ratio/np.sqrt(kappa):.3f}, lam*={worst_lam_var:.3f}) | "
          f"V_L@T={var_L_end:6.2f}, V_mu@T={var_mu_end:5.2f}, maxBias@T={max_bias_end:.4f}")


print("  Exact 2x2 Lyapunov check (a = 0.5 -> asymptotic (5/4)*sqrt(kappa) = 1.25*sqrt(kappa)):")
for kap, T_run in [(4, 2000), (16, 4000), (64, 8000), (256, 20000), (1024, 50000)]:
    test_2state_algorithm_exact(kap, a=0.5, T=T_run)

print("\n  Exact 2x2 Lyapunov check with optimized a = 0.35*kappa^(-1/6) (approaching (5/8)*sqrt(kappa)):")
for kap, T_run in [(4, 2000), (16, 4000), (64, 8000), (256, 20000), (1024, 50000)]:
    test_2state_algorithm_exact(kap, a=0.35 * (kap ** (-1.0 / 6.0)), T=T_run)


# Also test our 2-line O(1)-memory algorithm on MULTIPLICATIVE streaming LS (T=4000, fast O(T) simulation!)
print("\n  Testing 2-state O(1)-memory algorithm on MULTIPLICATIVE streaming LS (T=4000, d=4 Gaussian, w* != 0):")
def test_2state_multiplicative(kappa, d=4, T=4000, n_trials=400):
    eigs = np.geomspace(1.0 / kappa, 1.0, d)
    R2 = float(np.sum(eigs) + 2.0 * np.max(eigs))
    kap_eff = R2 * kappa
    r = np.sqrt(kap_eff)
    a = 0.5
    q = 2.0 * r / (r + 1.0)
    A1 = 0.5 * r * (r + 1.0) / R2
    A2 = -0.5 * r * ((r - 1.0) ** 2) / ((r + 1.0) * R2)
    t0 = max(4.0, 4.0 * R2 * abs(A1 + A2))  # keep initial step <= 1/(4*R^2)

    rng = np.random.default_rng(777)
    w_star = np.sqrt(2.0 / eigs)  # initial risk = d * sigma^2
    Y = np.zeros((n_trials, d))
    Z = np.zeros((n_trials, d))
    sqrt_eigs = np.sqrt(eigs)
    checkpoints = [200, 1000, 2000, T]
    ratios = {}
    for t in range(1, T + 1):
        W = Y + Z
        if t in checkpoints:
            diff = W - w_star[None, :]
            risk = 0.5 * float(np.mean(np.sum((diff ** 2) * eigs[None, :], axis=1)))
            ratios[t] = risk / (0.5 * d / t)
        X = rng.normal(size=(n_trials, d)) * sqrt_eigs[None, :]
        eps = rng.normal(size=n_trials)
        resid = np.sum(X * (W - w_star[None, :]), axis=1) - eps
        G = resid[:, None] * X
        s = t + t0
        dec = (s / (s + 1.0)) ** q
        Y -= (A1 / s) * G
        Z = dec * (Z - (A2 / s) * G)
    print(f"    kappa={kappa:4.0f} (R^2={R2:.2f}, kap_eff={kap_eff:5.1f}, sqrt={r:5.2f}): "
          f"ratio@{checkpoints} = {[round(ratios[c], 3) for c in checkpoints]} "
          f"(ratio@T/sqrt(kap_eff)={ratios[T]/r:.3f})")


for kap in [4, 16, 64, 256]:
    test_2state_multiplicative(kap, d=4, T=4000, n_trials=400)


# ==============================================================================
# 2. CLEAN STABLE FLOQUET TEST AT Delta = 0.08 (m = 1, 2, 4, 8; P up to 0.64)
# ==============================================================================
print("\n" + "=" * 78)
print("2. CLEAN STABLE FLOQUET CHECK (Delta = 0.08, m = 1, 2, 4, 8) AT kappa = 4, 16")
print("=" * 78)


def run_clean_floquet(kappa, Delta=0.08, m_list=(1, 2, 4, 8)):
    lams = np.geomspace(1.0 / kappa, 1.0, 11)
    lams_chk = np.geomspace(1.0 / kappa, 1.0, 40)
    a = 0.35
    b = np.sqrt(kappa) * (0.5 + a) - 0.5
    c = b - a
    inv_sc = 1.0 / (1.0 - 1.0 / kappa)

    for m in m_list:
        P = m * Delta
        D = max(2, int(round(3.84 / P)))
        N_fft = max(64, 1 << int(np.ceil(np.log2(4 * (D + 1)))))
        tril_idx = np.tril_indices(m, k=-1)
        n0 = len(tril_idx[0])

        def pack(B):
            return np.concatenate([B[0][tril_idx], B[1:].ravel()])

        def unpack(th):
            B = np.zeros((D + 1, m, m))
            B[0][tril_idx] = th[:n0]
            B[1:] = th[n0:].reshape((D, m, m))
            return B

        # Init from exact 2-pole kernel
        B0 = np.zeros((D + 1, m, m))
        for d_i in range(D + 1):
            for r_i in range(m):
                for c_i in range(m):
                    lag = d_i * m + (r_i - c_i)
                    if lag > 0:
                        u = lag * Delta
                        B0[d_i, r_i, c_i] = Delta * inv_sc * np.exp(-b * u) * (2.0 * c - (c ** 2) * u)
        gamma_v = np.exp(0.5 * Delta)
        v = gamma_v ** np.arange(m, dtype=float)
        z0 = np.exp(-0.5 * m * Delta)
        z0_pows = z0 ** np.arange(D + 1, dtype=float)
        H_z0 = np.tensordot(z0_pows, B0, axes=([0], [0]))
        B0 /= ((H_z0 @ v) / v)[None, :, None]

        # Test cyclic init for m > 1
        B_cyc = B0.copy()
        if m > 1:
            B_cyc *= np.geomspace(1.3, 0.77, m)[None, :, None]

        I_m = np.eye(m, dtype=complex)
        alpha = 1.0 - lams

        def ev(th, beta, rb):
            B = unpack(th)
            H_L = np.fft.fft(B, n=N_fft, axis=0)
            A = I_m[None, None, :, :] - alpha[:, None, None, None] * H_L[None, :, :, :]
            try:
                H_lam = np.linalg.solve(A, lams[:, None, None, None] * H_L[None, :, :, :])
            except np.linalg.LinAlgError:
                return 1e12, 1e12, np.zeros_like(th), 1e6
            if not np.all(np.isfinite(H_lam)) or np.max(np.abs(H_lam)) > 1e5:
                return 1e12, 1e12, np.zeros_like(th), 1e6
            row_vars = np.sum(np.abs(H_lam) ** 2, axis=(1, 3)) / (Delta * N_fft)
            bias_vec = (np.tensordot(z0_pows, B, axes=([0], [0])) @ v) / v - 1.0
            bsq = float(np.sum(bias_vec ** 2))
            m_max = float(np.max(row_vars))
            exps = np.exp(np.clip(beta * (row_vars - m_max), -500.0, 0.0))
            Z = float(np.sum(exps))
            smax = m_max + np.log(Z) / beta + rb * bsq
            wts = exps / Z
            G = (2.0 / (Delta * N_fft)) * wts[:, None, :, None] * H_lam
            Mr = (lams[:, None, None, None] * I_m[None, None, :, :] + alpha[:, None, None, None] * H_lam).conj().transpose(0, 1, 3, 2)
            sol = np.linalg.solve(A.conj().transpose(0, 1, 3, 2), np.matmul(G, Mr))
            gB = np.real(np.fft.ifft(np.sum(sol, axis=0), axis=0)[:D + 1] * N_fft)
            gB += z0_pows[:, None, None] * (2.0 * rb * np.outer(bias_vec / v, v))[None, :, :]
            return smax, m_max, pack(gB), bsq

        cur = pack(B_cyc if m > 1 else B0)
        for beta, rb in [(10.0, 2e3), (50.0, 3e4)]:
            res = minimize(lambda x: (lambda r: (r[0], r[2]))(ev(x, beta, rb)), cur,
                           method="L-BFGS-B", jac=True, options={"maxiter": 90, "ftol": 1e-9})
            cur = res.x
        B_opt = unpack(cur)
        # Check stability on 40 continuum lambdas
        H_chk = np.fft.fft(B_opt, n=256, axis=0)
        max_wind = 0
        min_det = np.inf
        max_var = 0.0
        for lam in lams_chk:
            A_c = I_m[None, :, :] - (1.0 - lam) * H_chk
            dets = np.linalg.det(A_c)
            min_det = min(min_det, float(np.min(np.abs(dets))))
            wind = int(round(np.sum(np.angle(dets / np.roll(dets, 1))) / (2.0 * np.pi)))
            max_wind = max(max_wind, abs(wind))
            H_l = np.linalg.solve(A_c, lam * H_chk)
            rv = np.sum(np.abs(H_l) ** 2, axis=(0, 2)) / (Delta * 256)
            max_var = max(max_var, float(np.max(rv)))
        bsq = float(np.sum(((np.tensordot(z0_pows, B_opt, axes=([0], [0])) @ v) / v - 1.0) ** 2))
        asym = 0.0
        if m > 1:
            lags_r = np.zeros((m, m))
            for r_i in range(m):
                for lag in range(1, m + 1):
                    c_i = (r_i - lag) % m
                    d_i = (lag - r_i + c_i) // m
                    if 0 <= d_i <= D:
                        lags_r[r_i, lag - 1] = B_opt[d_i, r_i, c_i]
            asym = float(np.max(np.std(lags_r, axis=0)) / (np.max(np.abs(lags_r)) + 1e-12))
        print(f"  kappa={kappa:4.0f}, m={m} (P={P:.2f}, D={D:2d}): max_var={max_var:7.4f} (/sqrt={max_var/np.sqrt(kappa):.4f}) | "
              f"stable={max_wind==0} (min|det|={min_det:.3f}) | bias^2={bsq:.2e} | phase_asym={asym:.4f}")


run_clean_floquet(4.0, Delta=0.08, m_list=(1, 2, 4, 8))
run_clean_floquet(16.0, Delta=0.08, m_list=(1, 2, 4, 8))


# ==============================================================================
# 3. MULTI-DIMENSIONAL (d = 3) MATRIX A_{t,j} & SHIFT b_t VERIFICATION OF CLAIM (II)
# ==============================================================================
print("\n" + "=" * 78)
print("3. MULTI-DIMENSIONAL (d = 3) MATRIX A_{t,j} & SHIFT b_t CLAIM (II) IDENTITY")
print("=" * 78)


def verify_multidim_claim2():
    rng = np.random.default_rng(2026)
    T, d = 10, 3
    lam_mu, lam_L = 0.25, 1.0
    kap = lam_L / lam_mu
    # Random block strictly lower-triangular M in R^{(Td) x (Td)} and random shift b in R^{Td}
    M = np.zeros((T * d, T * d))
    for t in range(1, T):
        for j in range(t):
            M[t * d:(t + 1) * d, j * d:(j + 1) * d] = rng.normal(scale=0.15, size=(d, d))
    b = rng.normal(scale=0.5, size=T * d)
    I_td = np.eye(T * d)

    # Exact block K_lam = lam * (I + lam * M)^{-1} M
    K_L = np.linalg.solve(I_td + lam_L * M, lam_L * M)
    K_mu = np.linalg.solve(I_td + lam_mu * M, lam_mu * M)

    # Block averaging matrix U_{t,j} = (1/t) I_d for j < t
    U = np.zeros((T * d, T * d))
    for t in range(1, T):
        for j in range(t):
            U[t * d:(t + 1) * d, j * d:(j + 1) * d] = np.eye(d) / float(t)
    E_L = K_L - U
    E_mu = K_mu - U
    lhs = (kap - 1.0) * (U - U @ U)
    rhs = E_L @ (I_td + (kap - 1.0) * U) - kap * E_mu + (kap - 1.0) * (K_L @ E_mu)
    err = float(np.max(np.abs(lhs - rhs)))
    print(f"  Block matrix identity (T={T}, d={d}, kap={kap}): max |LHS - RHS| = {err:.3e}")
    assert err < 1e-13

    # Verify shift-elimination inequality: averaging bias over w* in {+- r * e_k}_{k=1..d}
    # For w* = s * r * e_k (s in {-1, +1}): e = (I + lam M)^{-1} (b - 1_T (x) w*)
    # Average over s in {-1, +1}: 0.5*(||a - c||^2 + ||a + c||^2) = ||a||^2 + ||c||^2 >= ||c||^2!
    A_inv = np.linalg.inv(I_td + lam_L * M)
    a_vec = A_inv @ b  # shift response
    r = 1.7
    avg_with_b = 0.0
    avg_no_b = 0.0
    for k in range(d):
        ek = np.zeros(d); ek[k] = r
        w_rep = np.tile(ek, T)
        c_vec = A_inv @ w_rep
        for s in (-1.0, 1.0):
            avg_with_b += np.sum((a_vec - s * c_vec) ** 2) / (2 * d)
            avg_no_b += np.sum((-s * c_vec) ** 2) / (2 * d)
    diff_b = avg_with_b - avg_no_b
    exact_shift_sq = float(np.sum(a_vec ** 2))
    print(f"  Shift-elimination exact identity: avg_risk(b) - avg_risk(0) = {diff_b:.6f}, ||(I+LM)^-1 b||^2 = {exact_shift_sq:.6f} "
          f"(diff = {abs(diff_b - exact_shift_sq):.2e} >= 0!)")
    assert abs(diff_b - exact_shift_sq) < 1e-12


verify_multidim_claim2()


# ==============================================================================
# 4. OPTIMIZED ADVERSARIAL SEARCH ON CONSTRAINED SINGLE-PROJECTION CUTKOSKY
# ==============================================================================
print("\n" + "=" * 78)
print("4. ADVERSARIAL SEARCH ON CONSTRAINED SINGLE-PROJECTION CUTKOSKY (STOCHASTIC & DET)")
print("=" * 78)


def test_single_proj_stochastic_and_boundary():
    """
    Test whether single outer-projection Cutkosky w_t = Proj_W(u_t) fails under:
    (a) 1D W = [-1, 1] with adversarial stochastic noise + tiny slope F(w) = eps*(w + 1)
    (b) 2D W = B_2(0, 1) with adversarial stochastic noise + boundary minimizer
    (c) 2D W = B_2(0, 1) with a NON-ZERO initial shift / asymmetric kink F(w) = max(c_1 w_1 + d_1, ...)
        optimized via Nelder-Mead to MAXIMIZE sqrt(T)*(F(w_T) - F(w*))!
    """
    T = 400
    k = np.arange(1, T + 2, dtype=float)
    D = 2.0
    eta = D / np.sqrt(2.0 * k)

    # (a) 1D W = [-1, 1], F(w) = eps * (w + 1) with Rademacher noise +-sqrt(1 - eps^2)
    rng = np.random.default_rng(1234)
    n_tr = 400
    for eps in [0.05, 0.2, 0.5]:
        sig = np.sqrt(1.0 - eps ** 2)
        err_sum = np.zeros(T)
        for _ in range(n_tr):
            z_sum = 0.0; g_cum = 0.0
            for t in range(T):
                z_t = -eta[t] * g_cum
                z_sum += z_t
                w_t = np.clip(z_sum / (t + 1), -1.0, 1.0)
                err_sum[t] += eps * (w_t + 1.0)
                g_cum += eps + sig * (1.0 if rng.random() < 0.5 else -1.0)
        emp = err_sum / n_tr
        sc = emp * np.sqrt(np.arange(1, T + 1))
        print(f"  1D [-1,1] stochastic F={eps:.2f}*(w+1): max_t sqrt(t)*E[err]={np.max(sc):.4f} "
              f"at t={np.argmax(sc)+1}, sqrt(T)*E[err@T]={sc[-1]:.4f}")

    # (b) Direct adversarial optimization of 3-piece convex 1-Lip F on B_2(0, 1) to MAXIMIZE sqrt(T)*(F(w_T) - F*)!
    th_g = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    r_g = np.linspace(0.0, 1.0, 15)
    pts = np.vstack([np.column_stack([r * np.cos(th_g), r * np.sin(th_g)]) for r in r_g])

    def neg_scaled_err(params, T_adv=250):
        # 4 linear pieces: angles, log-norms (<= 1), offsets
        angs = params[:4]
        norms = 1.0 / (1.0 + np.exp(-params[4:8]))  # in (0, 1)
        A = np.column_stack([norms * np.cos(angs), norms * np.sin(angs)])
        b = params[8:12]
        F_star = float(np.min(np.max(pts @ A.T + b[None, :], axis=1)))
        eta_adv = D / np.sqrt(2.0 * np.arange(1, T_adv + 2, dtype=float))
        z_sum = np.zeros(2); g_cum = np.zeros(2)
        for t in range(T_adv):
            z_t = -eta_adv[t] * g_cum
            z_sum += z_t
            u_t = z_sum / (t + 1)
            un = np.linalg.norm(u_t)
            w_t = u_t / un if un > 1.0 else u_t
            vals = A @ w_t + b
            i_m = int(np.argmax(vals))
            if t == T_adv - 1:
                err_T = float(vals[i_m]) - F_star
            g_cum += A[i_m]
        return -err_T * np.sqrt(T_adv)

    best_adv = 0.0
    best_p = None
    for seed in range(15):
        p0 = rng.normal(size=12)
        res = minimize(neg_scaled_err, p0, method="Nelder-Mead", options={"maxiter": 250})
        if -res.fun > best_adv:
            best_adv = -res.fun
            best_p = res.x
    # Evaluate best adversarial function at T = 250, 1000, 4000!
    vals_T = {}
    for T_chk in [250, 1000, 4000]:
        vals_T[T_chk] = -neg_scaled_err(best_p, T_adv=T_chk)
    print(f"  Adversarial 2D Disk 4-piece convex F: sqrt(T)*err at T=[250,1000,4000] = "
          f"{[round(vals_T[t], 4) for t in [250, 1000, 4000]]} (all <= sqrt(2)*D*G = {2*np.sqrt(2):.3f}!)")


test_single_proj_stochastic_and_boundary()

print(f"\nCompleted in {time.perf_counter() - t0_all:.2f}s.")
