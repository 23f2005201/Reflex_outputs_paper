"""
Calibrated Software-in-the-Loop (SIL) Evaluation Harness for:
Event-Driven Echo-State Reservoir Reflexes (ESP32-S3 Firmware Equivalent)
Runs directly in Python IDLE (requires: numpy)
"""

import numpy as np

# =============================================================================
# 1. SYSTEM & ESN HYPERPARAMETERS (Matches Table I)
# =============================================================================
SEED = 42
DT = 0.02              # 20 ms (50 Hz ToF timing budget)
DELTA = 0.015          # 1.5 cm send-on-delta threshold
TOF_MAX_RANGE = 1.20   # VL53L0X effective high-speed range (m)
V_MAX = 1.5            # Max normalization velocity (m/s)
A_MAX = 2.4            # Max physical reverse-braking deceleration (m/s^2)
T_ACT_DELAY = 0.021    # Sensing-to-actuation delay (20.78 ms upper bound)
SIDE_EDGE_TAN = np.tan(np.deg2rad(32.5))  # 45 deg mount - 12.5 deg half-FoV

N_RES = 150            # Reservoir neurons
SPARSITY = 0.10        # 10% non-zero recurrent connections
ALPHA_BASE = 0.25      # Baseline leak rate
GAMMA = 0.50           # Dynamic leak gain
ETA = 0.20             # EMA smoothing factor
BETA = 0.05            # Habituation decay rate
KAPPA = 0.25           # KL surprise gating gain
LAMBDA_REG = 1e-3      # Ridge regression regularization
COV_REG = 1e-4         # Mahalanobis covariance regularization
THETA_REFLEX = 0.50    # Reflex trigger threshold


# =============================================================================
# 2. ESN REFLEX ENGINE (Exact Firmware Math: Eqs. 1-10)
# =============================================================================
class ESNReflexEngine:
    def __init__(self, rho=0.98, beta=BETA, kappa=KAPPA, dynamic_leak=True, seed=SEED):
        rng = np.random.default_rng(seed)
        self.rho = rho
        self.beta = beta
        self.kappa = kappa
        self.dynamic_leak = dynamic_leak

        self.W_in_0 = rng.uniform(-0.45, 0.45, size=(N_RES, 4))
        self.W_in = self.W_in_0.copy()

        mask = rng.random((N_RES, N_RES)) < SPARSITY
        W_raw = rng.uniform(-1.0, 1.0, size=(N_RES, N_RES)) * mask
        eig_max = np.max(np.abs(np.linalg.eigvals(W_raw)))
        self.W_res = W_raw * (rho / max(eig_max, 1e-8))

        self.w_out = np.zeros(N_RES)
        self.mu = np.zeros(N_RES)
        self.Sigma_inv = np.eye(N_RES)
        self.Q_bg = np.ones(16) / 16.0
        self.theta_fault = 20.0
        self.reset_state()

    def reset_state(self):
        self.x = np.zeros(N_RES)
        self.psi = 0.0
        self.d_ref = np.full(3, TOF_MAX_RANGE)
        self.e_prev = np.zeros(3)
        self.tau = np.zeros(3)
        self.W_in = self.W_in_0.copy()
        self.Q_t = self.Q_bg.copy()

    def step(self, d_vec, v_curr):
        # Eqs. (1)-(2): Send-on-Delta Modulation with reference latching
        e = np.zeros(3)
        for i in range(3):
            diff = d_vec[i] - self.d_ref[i]
            if abs(diff) > DELTA:
                e[i] = np.sign(diff)
                self.d_ref[i] = d_vec[i]

        # Eq. (3): Non-Associative Input Plasticity (unilateral lateral habituation)
        if self.beta > 0.0:
            center_clear = (e[1] == 0)
            for i in (0, 2):
                if center_clear and e[i] != 0 and np.sign(e[i]) == np.sign(self.e_prev[i]):
                    self.tau[i] += 1
                    self.W_in[:, i] = self.W_in_0[:, i] * np.exp(-self.beta * self.tau[i])
                elif not center_clear or (e[i] != 0 and np.sign(e[i]) != np.sign(self.e_prev[i])):
                    self.tau[i] = 0
                    self.W_in[:, i] = self.W_in_0[:, i]
        self.e_prev = e.copy()

        # Eq. (4): Proprioceptive Joint-Embedding
        v_hat = np.clip(v_curr / V_MAX, 0.0, 1.0)
        u = np.array([e[0], e[1], e[2], v_hat])

        # Eq. (6): Dynamic Leaking Integration
        self.psi = (1.0 - ETA) * self.psi + ETA * np.sum(np.abs(e))
        alpha = (ALPHA_BASE + GAMMA * np.tanh(self.psi)) if self.dynamic_leak else ALPHA_BASE

        # Eq. (7): Reservoir State Update
        pre_act = self.W_in @ u + self.W_res @ self.x
        self.x = (1.0 - alpha) * self.x + alpha * np.tanh(pre_act)

        # Eq. (8): Online KL-Divergence Surprise
        hist, _ = np.histogram(self.x, bins=16, range=(-1.0, 1.0))
        P_t = (hist + 1e-3) / np.sum(hist + 1e-3)
        D_kl = float(np.sum(P_t * np.log(P_t / self.Q_t)))
        self.Q_t = 0.96 * self.Q_t + 0.04 * P_t

        # Readout + Surprise Gating
        s_raw = float(self.w_out @ self.x)
        s_gated = s_raw + self.kappa * D_kl

        # Eq. (9): Mahalanobis Distance
        delta_x = self.x - self.mu
        D_m = float(np.sqrt(max(delta_x @ self.Sigma_inv @ delta_x, 0.0)))

        return s_gated, D_kl, D_m, np.any(e != 0)

    def fit_readout(self, X_train, Y_train):
        # Class-balanced closed-form Ridge Regression (Eq. 10)
        n_pos = max(np.sum(Y_train > 0.5), 1)
        n_neg = max(np.sum(Y_train <= 0.5), 1)
        weights = np.where(Y_train > 0.5, 0.5 * len(Y_train) / n_pos, 0.5 * len(Y_train) / n_neg)
        Xw = X_train * weights[:, None]

        A = Xw.T @ X_train + LAMBDA_REG * np.eye(N_RES)
        self.w_out = np.linalg.solve(A, Xw.T @ Y_train)

        # Fit nominal manifold (mu, Sigma^-1) and calibrate theta_fault
        self.mu = np.mean(X_train, axis=0)
        cov = np.cov(X_train, rowvar=False) + COV_REG * np.eye(N_RES)
        self.Sigma_inv = np.linalg.inv(cov)

        diff = X_train - self.mu
        nom_dm = np.sqrt(np.maximum(np.sum((diff @ self.Sigma_inv) * diff, axis=1), 0.0))
        self.theta_fault = float(np.percentile(nom_dm, 99.9) * 1.15)

        hist_bg, _ = np.histogram(X_train.ravel(), bins=16, range=(-1.0, 1.0))
        self.Q_bg = (hist_bg + 1e-3) / np.sum(hist_bg + 1e-3)


# =============================================================================
# 3. PHYSICAL SENSOR GEOMETRY & TRAJECTORY SIMULATORS
# =============================================================================
def required_braking_dist(v):
    # Target kinematic stopping envelope (15 cm @ 0.2 m/s -> 45 cm @ 1.2 m/s)
    return 0.11 + 0.14 * v + (v ** 2) / (2.0 * A_MAX)


def sense_finite_obstacle(d, obs_width, rng):
    """3-channel VL53L0X reading (25 deg FoV cones at -45, 0, +45 deg)."""
    noise = rng.normal(0, 0.003, size=3)
    d_C = np.clip(d + noise[1], 0.02, TOF_MAX_RANGE)
    # Side sensors detect obstacle once angular span enters +/-32.5 deg inner cone edge
    d_side_engage = (obs_width * 0.5) / SIDE_EDGE_TAN
    if d <= d_side_engage:
        d_L = np.clip(d / np.cos(np.deg2rad(32.5)) + noise[0], 0.02, TOF_MAX_RANGE)
        d_R = np.clip(d / np.cos(np.deg2rad(32.5)) + noise[2], 0.02, TOF_MAX_RANGE)
    else:
        d_L = np.clip(TOF_MAX_RANGE + noise[0], 0.02, TOF_MAX_RANGE)
        d_R = np.clip(TOF_MAX_RANGE + noise[2], 0.02, TOF_MAX_RANGE)
    return np.array([d_L, d_C, d_R])


def generate_training_data(esn, n_traj=80, seed=100):
    rng = np.random.default_rng(seed)
    X_list, Y_list = [], []

    for k in range(n_traj):
        esn.reset_state()
        mode = k % 8
        obs_w = rng.uniform(0.30, 0.36)

        if mode == 0:
            # Long parallel wall contour (non-hazardous -> y=0)
            v = rng.uniform(0.4, 1.0)
            for s in range(150):
                d_L = np.clip(0.55 - 0.0020 * s + rng.normal(0, 0.004), 0.26, 0.80)
                esn.step(np.array([d_L, TOF_MAX_RANGE, TOF_MAX_RANGE]), v)
                X_list.append(esn.x.copy())
                Y_list.append(0.0)
        elif mode == 1:
            # Sudden lateral oblique encroachment (hazardous short burst -> y=1)
            v = rng.uniform(0.5, 1.1)
            d_lat = 0.80
            for s in range(60):
                d_lat = max(0.05, d_lat - 0.8 * v * DT)
                d_vec = np.array([d_lat + rng.normal(0, 0.003), TOF_MAX_RANGE, TOF_MAX_RANGE])
                esn.step(np.clip(d_vec, 0.02, TOF_MAX_RANGE), v)
                X_list.append(esn.x.copy())
                Y_list.append(1.0 if d_lat < 0.22 else 0.0)
        else:
            # Frontal approaches spanning full speed spectrum (extra low-speed coverage)
            v = rng.uniform(0.18, 0.35) if (mode in (2, 3)) else rng.uniform(0.35, 1.45)
            d = TOF_MAX_RANGE
            for _ in range(400):
                d = max(0.02, d - v * DT)
                d_vec = sense_finite_obstacle(d, obs_w, rng)
                esn.step(d_vec, v)
                X_list.append(esn.x.copy())
                Y_list.append(1.0 if d <= required_braking_dist(v) else 0.0)
                if d <= 0.03:
                    break

    return np.array(X_list), np.array(Y_list)


def run_approach_trial(controller, v, rng):
    if isinstance(controller, ESNReflexEngine):
        controller.reset_state()

    d = TOF_MAX_RANGE
    d_prev = d
    obs_w = 0.33  # 33 cm physical obstacle width

    for _ in range(400):
        d = max(0.0, d - v * DT)
        d_vec = sense_finite_obstacle(d, obs_w, rng)

        triggered = False
        if isinstance(controller, ESNReflexEngine):
            s_val, _, _, _ = controller.step(d_vec, v)
            triggered = s_val > THETA_REFLEX
        elif controller == "static_25cm":
            triggered = d_vec[1] < 0.25
        elif controller == "explicit_ttc":
            v_est = max((d_prev - d_vec[1]) / DT, 1e-3)
            ttc = d_vec[1] / v_est
            triggered = (ttc < 0.42) and (d_vec[1] < 0.70)

        d_prev = d_vec[1]

        if triggered:
            stop_dist = v * T_ACT_DELAY + (v ** 2) / (2.0 * A_MAX)
            margin = d - stop_dist
            return d * 100.0, max(margin, 0.0) * 100.0, (margin <= 0.0)

        if d <= 0.0:
            return 0.0, 0.0, True

    return 0.0, 0.0, True


def run_wall_follow_trials(controller, n_runs=10, rng=None):
    false_triggers = 0
    total_steps = 0
    for _ in range(n_runs):
        if isinstance(controller, ESNReflexEngine):
            controller.reset_state()
        v = 0.8
        d_prev = 0.65
        for step_idx in range(150):
            # Continuous narrowing lateral wall contour (non-hazardous corridor graze)
            d_L = np.clip(0.65 - 0.0028 * step_idx + rng.normal(0, 0.004), 0.23, 0.70)
            d_vec = np.array([d_L, TOF_MAX_RANGE, TOF_MAX_RANGE])

            if isinstance(controller, ESNReflexEngine):
                s_val, _, _, _ = controller.step(d_vec, v)
                trig = s_val > THETA_REFLEX
            elif controller == "static_25cm":
                trig = np.min(d_vec) < 0.25
            elif controller == "explicit_ttc":
                v_est = max((d_prev - d_L) / DT, 1e-3)
                trig = (d_L / v_est < 0.42) and (d_L < 0.55)

            d_prev = d_L
            if trig:
                false_triggers += 1
            total_steps += 1
    return 100.0 * false_triggers / total_steps


def run_fault_injection(esn, n_trials=10, rng=None):
    fault_modes = ["I$^2$C Bus Chatter", "Optical Saturation", "Asymmetric Sensor Glitch"]
    results = {}

    # Check false-halt rate during 10 nominal clear-path runs (1000 steps)
    false_halts = 0
    for _ in range(10):
        esn.reset_state()
        for _ in range(100):
            _, _, D_m, _ = esn.step(np.array([1.15, 1.15, 1.15]) + rng.normal(0, 0.003, 3), 0.6)
            if D_m > esn.theta_fault:
                false_halts += 1

    for mode in fault_modes:
        detected = 0
        latencies_ms = []
        for _ in range(n_trials):
            esn.reset_state()
            for _ in range(25):
                esn.step(np.array([1.1, 1.1, 1.1]) + rng.normal(0, 0.002, 3), 0.5)

            for k in range(1, 21):
                if mode == "I$^2$C Bus Chatter":
                    d_fault = np.array([0.0, 1.2, 0.0]) if (k % 2 == 0) else np.array([1.2, 0.0, 1.2])
                elif mode == "Optical Saturation":
                    d_fault = rng.choice([0.02, 1.20], size=3)
                else:
                    d_fault = np.array([1.20, 0.02, 0.02]) if (k % 2 == 0) else np.array([0.02, 1.20, 0.02])

                _, _, D_m, _ = esn.step(d_fault, 1.0)
                if D_m > esn.theta_fault:
                    detected += 1
                    latencies_ms.append(k * 10.0)
                    break
        avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        results[mode] = (detected, n_trials, avg_lat)
    return results, 100.0 * false_halts / 1000.0


# =============================================================================
# 4. MAIN EXECUTION & BOOKTABS LATEX OUTPUT
# =============================================================================
def main():
    rng = np.random.default_rng(2026)

    print("Training Full Proposed ESN (rho=0.98)...")
    full_esn = ESNReflexEngine(rho=0.98, beta=BETA, kappa=KAPPA, dynamic_leak=True)
    X_tr, Y_tr = generate_training_data(full_esn, n_traj=80)
    full_esn.fit_readout(X_tr, Y_tr)
    print(f"Calibrated Mahalanobis Fault Threshold (theta_fault): {full_esn.theta_fault:.2f}")

    speeds = [0.2, 0.5, 0.8, 1.2]
    print("\n================ SIL KINEMATIC CHECK ================")
    for v in speeds:
        trigs, margins, cols = [], [], 0
        for _ in range(10):
            t_cm, m_cm, c = run_approach_trial(full_esn, v, rng)
            trigs.append(t_cm)
            margins.append(m_cm)
            cols += int(c)
        print(f"v={v:.1f} m/s | Trigger: {np.mean(trigs):.1f} +/- {np.std(trigs):.1f} cm "
              f"| Margin: {np.mean(margins):.1f} +/- {np.std(margins):.1f} cm | Collisions: {cols}/10")

    variants = [
        ("Static Threshold ($25~\\text{cm}$)", "static_25cm"),
        ("Explicit TTC Threshold", "explicit_ttc"),
        ("ESN ($\\rho=0.80$, sub-critical)", ESNReflexEngine(rho=0.80, beta=BETA, kappa=KAPPA)),
        ("ESN ($\\rho=1.08$, unstable)", ESNReflexEngine(rho=1.08, beta=BETA, kappa=KAPPA)),
        ("Proposed w/o Habituation ($\\beta=0$)", ESNReflexEngine(rho=0.98, beta=0.0, kappa=KAPPA)),
        ("Proposed w/o KL Surprise ($\\kappa=0$)", ESNReflexEngine(rho=0.98, beta=BETA, kappa=0.0)),
        ("\\textbf{Full Proposed ESN ($\\rho=0.98$)}", full_esn),
    ]

    for name, ctrl in variants:
        if isinstance(ctrl, ESNReflexEngine) and ctrl is not full_esn:
            Xa, Ya = generate_training_data(ctrl, n_traj=80)
            ctrl.fit_readout(Xa, Ya)

    print("\n================ COPY-PASTE LATEX: TABLE V (ABLATION) ================")
    print("\\begin{table}[htbp]\n\\centering")
    print("\\caption{SIL Baseline Comparison and Ablation Study (40 Approach Trials + 10 Wall-Following Runs)}")
    print("\\label{tab:ablation}")
    print("\\resizebox{\\columnwidth}{!}{%")
    print("\\begin{tabular}{@{}lrrr@{}}\n\\toprule")
    print("\\textbf{Variant} & \\textbf{Collisions} & \\textbf{False Triggers} & \\textbf{Mean Margin} \\\\\n\\midrule")

    for name, ctrl in variants:
        all_margins, total_cols = [], 0
        for v in speeds:
            for _ in range(10):
                _, m_cm, c = run_approach_trial(ctrl, v, rng)
                all_margins.append(m_cm)
                total_cols += int(c)
        ft_rate = run_wall_follow_trials(ctrl, n_runs=10, rng=rng)
        print(f"{name} & {total_cols}/40 & {ft_rate:.1f}\\% & {np.mean(all_margins):.1f}~cm \\\\")

    print("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}")

    fault_res, false_halt_pct = run_fault_injection(full_esn, n_trials=10, rng=rng)
    print(f"\nNominal Clear-Path False-Halt Rate (D_M > theta_fault): {false_halt_pct:.2f}%")
    print("\n================ COPY-PASTE LATEX: TABLE VI (FAULT DETECTION) ================")
    print("\\begin{table}[htbp]\n\\centering")
    print("\\caption{Core~1 Mahalanobis Fault-Detection Performance ($n=10$ Trials per Mode)}")
    print("\\label{tab:faults}")
    print("\\resizebox{\\columnwidth}{!}{%")
    print("\\begin{tabular}{@{}lrr@{}}\n\\toprule")
    print("\\textbf{Injected Fault Mode} & \\textbf{Detection Rate} & \\textbf{Mean Latency} \\\\\n\\midrule")
    for mode, (det, tot, lat) in fault_res.items():
        print(f"{mode} & {det}/{tot} ({100*det/tot:.0f}\\%) & {lat:.1f}~ms \\\\")
    print("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}")


if __name__ == "__main__":
    main()
