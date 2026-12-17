"""
=============================================================================
HIERARCHICAL MILP UPPER LAYER — MULTI-MICROGRID RESYNCHRONIZATION
=============================================================================
Paper reference : Park & Ko (2025), Applied Energy 399:126491
Framework       : Hierarchical MILP-Meta-RL (MAML-SAC)
Author          : Okeke Uzondu Henry  |  UESTC
Supervisor      : Professor Li Jiang

  [1] FLOW_RECOVERY_STEPS is reverted to 4 (matches MG spacing of 4 h,
          so windows never overlap for K0 ∈ {4,8,12}).
          The smoother 6-step ramp profile is kept in FLOW_POLICY but only
          the first 4 steps are used, preserving the gradual reconnection
          intent without creating overlaps.

  [2] PCC ramp limit is OVERLAP-AWARE:
          Rather than a single binary,
          the limit scales with how many MGs are simultaneously in their
          resync window at each hour:
            0 MGs in resync → DELTA_P_MAX_NORMAL  (15 MW/h)
            1 MG  in resync → DELTA_P_MAX_RESYNC  (5 MW/h)   ← tightest
            2 MGs in resync → DELTA_P_MAX_2MG     (8 MW/h)   ← relaxed
            3 MGs in resync → DELTA_P_MAX_3MG     (12 MW/h)  ← most relaxed
          This is physically correct: if MGs are staggered correctly,
          simultaneous overlap is rare and brief, and the grid can absorb
          a slightly larger combined ramp at those moments.
=============================================================================
"""

import pulp as pl
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive: figures are saved as PNG, plt.show() never blocks
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import time
from datetime import datetime

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  SYSTEM CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 80)
print("  MULTI-MG RESYNCHRONIZATION — (overlap-aware ramp limit)")
print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)

T        = 24
TIME     = list(range(T))
NUM_MG   = 3
MG_SET   = list(range(NUM_MG))
ISLAND_START = 8   # disturbance at 08:00

# ── Cost parameters (Paper Eq. 17) ───────────────────────────────────────────
C_GEN      = 50.0    # $/MWh  — local DG fuel cost
C_SHED     = 1000.0  # $/MWh  — value of lost load
C_STARTUP  = 200.0   # $      — DG startup cost
C_EV_DEG   = 15.0    # $/MWh  — EV degradation per discharge MWh

C_IMPORT = np.array([
    30, 30, 30, 30, 30, 30,
    50, 50, 50, 50, 50, 50, 50, 50,
    80, 80, 80, 80,
    50, 50, 30, 30, 30, 30,
])
C_EXPORT = C_IMPORT * 0.7

# ── Ramp-rate limits at PCC — OVERLAP-AWARE [FIX-2] ─────────────────────────
# Rescaled to the IEEE 33-bus distribution feeder (3.7 MW peak per MG).
DELTA_P_MAX_NORMAL = 3.0    # MW/h — no MG in resync
DELTA_P_MAX_RESYNC = 1.0    # MW/h — exactly 1 MG reconnecting (tightest)
DELTA_P_MAX_2MG    = 1.6    # MW/h — 2 MGs reconnecting simultaneously
DELTA_P_MAX_3MG    = 2.5    # MW/h — all 3 MGs reconnecting simultaneously

# Lookup: number of MGs in resync → ramp limit
RAMP_LIMIT_BY_COUNT = {
    0: DELTA_P_MAX_NORMAL,
    1: DELTA_P_MAX_RESYNC,
    2: DELTA_P_MAX_2MG,
    3: DELTA_P_MAX_3MG,
}

# ── Power exchange limit per MG ──────────────────────────────────────────────
PM_MAX = 4.0   # MW  (feeder-scale: just above 3.7 MW peak load)

# ── Gradual flow-limit policy (Paper Sec 3.3) ────────────────────────────────
# [FIX-1] FLOW_RECOVERY_STEPS = 4 to avoid overlap with 4-h MG spacing.
# The smoother profile is preserved — only steps 0-3 are used.
FLOW_POLICY = {
    0: 0.00,   # step 0: still blocked (breaker just closed)
    1: 0.25,   # step 1: 25 % of PM_MAX
    2: 0.55,   # step 2: 55 % of PM_MAX
    3: 0.80,   # step 3: 80 % of PM_MAX
    # step 4+: fully recovered (only PM_MAX on variable applies)
}
FLOW_RECOVERY_STEPS = 4   # [FIX-1] matches MG stagger spacing

# ── DG parameters ────────────────────────────────────────────────────────────
P_DG_MIN = 0.5    # MW
P_DG_MAX = 4.0    # MW  (aggregate local DG; covers islanded peak load)
RU_DG    = 1.5    # MW/h ramp-up
RD_DG    = 1.5    # MW/h ramp-down

# ── BESS parameters (Paper Eq. 26-35) ────────────────────────────────────────
BESS_C_RATE_HOURS  = 4.0   # power = cap / C_RATE  [IMPORTANT-3]
BESS_EFF           = 0.95
BESS_SOC_MIN       = 0.20
BESS_SOC_MAX       = 0.90
BESS_SOC_INIT      = 0.50
BESS_SOC_FINAL_MIN = 0.40
BESS_SOC_FINAL_MAX = 0.60

# ── EV fleet parameters ───────────────────────────────────────────────────────
EV_CAP        = 6.0
EV_EFF        = 0.90
EV_SOC_MIN    = 0.20
EV_SOC_MAX    = 1.00
EV_SOC_INIT   = 0.40
EV_SOC_TARGET = 0.80   # must reach by t=7
EV_P_MAX      = 1.5    # MW
EV_AVAILABLE  = set(list(range(0, 8)) + list(range(16, 24)))

# ── Load & PV profiles ────────────────────────────────────────────────────────
# Rescaled to the IEEE 33-bus feeder: peak load ~3.7 MW, PV peak ~2 MW
# (≈54% renewable penetration, within the proposal's 20-60% range).
def make_load(seed_offset):
    np.random.seed(42 + seed_offset)
    base = 2.5 + 1.2 * np.sin(np.linspace(0, 2 * np.pi, T))
    return np.maximum(base + np.random.normal(0, 0.16, T), 0.6)

def make_pv(seed_offset):
    np.random.seed(100 + seed_offset)
    return 2.0 * np.maximum(0, np.sin(np.linspace(0, np.pi, T)))

LOAD = {m: make_load(m) for m in MG_SET}
PV   = {m: make_pv(m)   for m in MG_SET}

# ── Sweep settings ────────────────────────────────────────────────────────────
K_SWEEP        = [4, 8, 12]
BESS_CAP_SWEEP = [2, 4, 5]
SOLVER_TIMEOUT = 90      # hard bound (s) — caps the worst-case solve, e.g. long-island K=12
OPT_GAP        = 0.05    # 5% gap: easy instances still hit true optimum; hard ones stop fast


# ─────────────────────────────────────────────────────────────────────────────
# 2.  HELPER — compute per-hour ramp limit (overlap-aware) [FIX-2]
# ─────────────────────────────────────────────────────────────────────────────

def compute_ramp_limits(island_end):
    """
    For each hour t, count how many MGs are in their resync window and
    return the appropriate PCC ramp limit.

    A MG is in its resync window at hour t when:
        0 <= t - island_end[m] < FLOW_RECOVERY_STEPS

    This means:
      - t == island_end[m]            : first post-island hour (step 0, limit 0%)
      - t == island_end[m] + 3        : last resync hour (step 3, limit 80%)
      - t >= island_end[m] + 4        : fully recovered

    Returns a list of length T with the ramp limit (MW/h) for each hour.
    """
    limits = []
    for t in range(T):
        n = sum(
            1 for m in MG_SET
            if 0 <= (t - island_end[m]) < FLOW_RECOVERY_STEPS
        )
        limits.append(RAMP_LIMIT_BY_COUNT[n])
    return limits


def print_window_schedule(k_mg0, island_end):
    """Print resync window schedule for diagnostic purposes."""
    print(f"\n  Window schedule (K0={k_mg0}h):")
    print(f"  {'Hour':>4}  {'MG0':>6}  {'MG1':>6}  {'MG2':>6}  {'#Resync':>8}  {'Ramp limit':>12}")
    ramp_limits = compute_ramp_limits(island_end)
    for t in TIME:
        states = []
        for m in MG_SET:
            step = t - island_end[m]
            if t < ISLAND_START:
                states.append("grid")
            elif ISLAND_START <= t < island_end[m]:
                states.append("island")
            elif 0 <= step < FLOW_RECOVERY_STEPS:
                states.append(f"sync{step}")
            else:
                states.append("recov")
        n = sum(1 for m in MG_SET if 0 <= (t - island_end[m]) < FLOW_RECOVERY_STEPS)
        marker = " ←overlap" if n > 1 else ""
        print(f"  t={t:2d}   {states[0]:>6}  {states[1]:>6}  {states[2]:>6}  "
              f"{n:>8}  {ramp_limits[t]:>10.1f}{marker}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  CORE MILP SOLVER
# ─────────────────────────────────────────────────────────────────────────────

def solve_multi_mg(k_mg0, bess_cap_mwh, attempt=1, verbose_windows=False):
    """
    Solve multi-MG MILP with overlap-aware PCC ramp limits.

    Parameters
    ----------
    k_mg0            : islanding duration for lead MG-0 (hours).
                       MG-1 = k_mg0 + 4, MG-2 = k_mg0 + 8 (staggered).
    bess_cap_mwh     : BESS capacity for all MGs (MWh).
    attempt          : retry counter — relaxes end-SoC on retry.
    verbose_windows  : if True, print per-hour window schedule.
    """

    # Staggered K-values — 4 h spacing ensures no overlap with 4-step window
    k          = {0: k_mg0, 1: k_mg0 + 4, 2: k_mg0 + 8}
    island_end = {m: min(ISLAND_START + k[m], T - 1) for m in MG_SET}

    # Per-hour ramp limits — overlap-aware [FIX-2]
    ramp_limits = compute_ramp_limits(island_end)

    if verbose_windows:
        print_window_schedule(k_mg0, island_end)

    bess_p_max = bess_cap_mwh / BESS_C_RATE_HOURS  # [IMPORTANT-3]

    prob = pl.LpProblem(f"MultiMG_v3_K{k_mg0}_BESS{bess_cap_mwh}", pl.LpMinimize)

    # ── Decision variables ────────────────────────────────────────────────────
    P_dg     = {(m,t): pl.LpVariable(f"Pdg_{m}_{t}",   0, P_DG_MAX)        for m in MG_SET for t in TIME}
    P_import = {(m,t): pl.LpVariable(f"Pimp_{m}_{t}",  0, PM_MAX)          for m in MG_SET for t in TIME}
    P_export = {(m,t): pl.LpVariable(f"Pexp_{m}_{t}",  0, PM_MAX)          for m in MG_SET for t in TIME}
    P_shed   = {(m,t): pl.LpVariable(f"Pshed_{m}_{t}", 0, LOAD[m].max())   for m in MG_SET for t in TIME}
    P_net    = {(m,t): pl.LpVariable(f"Pnet_{m}_{t}",  -PM_MAX, PM_MAX)    for m in MG_SET for t in TIME}

    U_dg     = {(m,t): pl.LpVariable(f"Udg_{m}_{t}",   cat="Binary") for m in MG_SET for t in TIME}
    W_dg_on  = {(m,t): pl.LpVariable(f"Wdgon_{m}_{t}", cat="Binary") for m in MG_SET for t in TIME}
    U_import = {(m,t): pl.LpVariable(f"Uimp_{m}_{t}",  cat="Binary") for m in MG_SET for t in TIME}
    U_export = {(m,t): pl.LpVariable(f"Uexp_{m}_{t}",  cat="Binary") for m in MG_SET for t in TIME}

    P_bess_ch  = {(m,t): pl.LpVariable(f"Pbch_{m}_{t}",  0, bess_p_max)   for m in MG_SET for t in TIME}
    P_bess_dis = {(m,t): pl.LpVariable(f"Pbdis_{m}_{t}", 0, bess_p_max)   for m in MG_SET for t in TIME}
    SOC_bess   = {(m,t): pl.LpVariable(f"SoCb_{m}_{t}",  0, bess_cap_mwh) for m in MG_SET for t in TIME}
    U_bess_ch  = {(m,t): pl.LpVariable(f"Ubch_{m}_{t}",  cat="Binary")    for m in MG_SET for t in TIME}
    U_bess_dis = {(m,t): pl.LpVariable(f"Ubdis_{m}_{t}", cat="Binary")    for m in MG_SET for t in TIME}

    P_ev_ch  = {(m,t): pl.LpVariable(f"Pech_{m}_{t}",  0, EV_P_MAX) for m in MG_SET for t in TIME}
    P_ev_dis = {(m,t): pl.LpVariable(f"Pedis_{m}_{t}", 0, EV_P_MAX) for m in MG_SET for t in TIME}
    SOC_ev   = {(m,t): pl.LpVariable(f"SoCe_{m}_{t}",  0, EV_CAP)   for m in MG_SET for t in TIME}
    U_ev_ch  = {(m,t): pl.LpVariable(f"Uech_{m}_{t}",  cat="Binary") for m in MG_SET for t in TIME}
    U_ev_dis = {(m,t): pl.LpVariable(f"Uedis_{m}_{t}", cat="Binary") for m in MG_SET for t in TIME}

    # Stage cost per MG per hour (for cost-to-go export)
    stage_cost = {(m,t): pl.LpVariable(f"Cost_{m}_{t}", 0) for m in MG_SET for t in TIME}

    # ── Objective (Paper Eq. 17 extended) ────────────────────────────────────
    prob += pl.lpSum([
        C_GEN         * P_dg[(m,t)]
        + C_IMPORT[t] * P_import[(m,t)]
        - C_EXPORT[t] * P_export[(m,t)]
        + C_SHED       * P_shed[(m,t)]
        + C_STARTUP    * W_dg_on[(m,t)]
        + C_EV_DEG     * P_ev_dis[(m,t)]
        for m in MG_SET for t in TIME
    ])

    # Stage cost linking (for cost-to-go)
    for m in MG_SET:
        for t in TIME:
            prob += stage_cost[(m,t)] == (
                C_GEN * P_dg[(m,t)]
                + C_IMPORT[t] * P_import[(m,t)]
                - C_EXPORT[t] * P_export[(m,t)]
                + C_SHED       * P_shed[(m,t)]
                + C_STARTUP    * W_dg_on[(m,t)]
                + C_EV_DEG     * P_ev_dis[(m,t)]
            ), f"StageCost_{m}_{t}"

    # ── Per-MG constraints ────────────────────────────────────────────────────
    for m in MG_SET:
        ie = island_end[m]

        for t in TIME:

            # Power balance
            prob += (
                P_dg[(m,t)]
                + P_bess_dis[(m,t)] - P_bess_ch[(m,t)]
                + P_ev_dis[(m,t)]   - P_ev_ch[(m,t)]
                + PV[m][t]
                + P_import[(m,t)]   - P_export[(m,t)]
                + P_shed[(m,t)]
                == LOAD[m][t]
            ), f"PwrBal_{m}_{t}"

            # Net exchange link [CRITICAL-3]
            prob += P_net[(m,t)] == P_import[(m,t)] - P_export[(m,t)], f"NetLink_{m}_{t}"

            # Import/export mutual exclusion [CRITICAL-3]
            prob += U_import[(m,t)] + U_export[(m,t)] <= 1,            f"ImpExpME_{m}_{t}"
            prob += P_import[(m,t)] <= PM_MAX * U_import[(m,t)],       f"ImpUB_{m}_{t}"
            prob += P_export[(m,t)] <= PM_MAX * U_export[(m,t)],       f"ExpUB_{m}_{t}"

            # DG commitment [ENHANCE-1]
            prob += P_dg[(m,t)] >= P_DG_MIN * U_dg[(m,t)],            f"DGmin_{m}_{t}"
            prob += P_dg[(m,t)] <= P_DG_MAX * U_dg[(m,t)],            f"DGmax_{m}_{t}"
            if t > 0:
                prob += P_dg[(m,t)] - P_dg[(m,t-1)] <= RU_DG,         f"DGru_{m}_{t}"
                prob += P_dg[(m,t-1)] - P_dg[(m,t)] <= RD_DG,         f"DGrd_{m}_{t}"
                prob += W_dg_on[(m,t)] >= U_dg[(m,t)] - U_dg[(m,t-1)],f"DGstup_{m}_{t}"
                prob += W_dg_on[(m,t)] <= U_dg[(m,t)],                 f"DGstup2_{m}_{t}"

            # BESS constraints (Paper Eq. 26-35)
            prob += U_bess_ch[(m,t)] + U_bess_dis[(m,t)] <= 1,         f"BESSME_{m}_{t}"
            prob += P_bess_ch[(m,t)]  <= bess_p_max * U_bess_ch[(m,t)],f"BESSchUB_{m}_{t}"
            prob += P_bess_dis[(m,t)] <= bess_p_max * U_bess_dis[(m,t)],f"BESSdisUB_{m}_{t}"
            prob += SOC_bess[(m,t)] >= BESS_SOC_MIN * bess_cap_mwh,    f"BSOCmin_{m}_{t}"
            prob += SOC_bess[(m,t)] <= BESS_SOC_MAX * bess_cap_mwh,    f"BSOCmax_{m}_{t}"
            if t == 0:
                prob += SOC_bess[(m,t)] == BESS_SOC_INIT * bess_cap_mwh,f"BSOCinit_{m}"
            else:
                prob += (
                    SOC_bess[(m,t)] ==
                    SOC_bess[(m,t-1)]
                    + BESS_EFF * P_bess_ch[(m,t)]
                    - P_bess_dis[(m,t)] / BESS_EFF
                ), f"BSOCdyn_{m}_{t}"

            # EV constraints [IMPORTANT-1]
            if t not in EV_AVAILABLE:
                prob += P_ev_ch[(m,t)]  == 0,                           f"EVchZ_{m}_{t}"
                prob += P_ev_dis[(m,t)] == 0,                           f"EVdisZ_{m}_{t}"
                if t == 0:
                    prob += SOC_ev[(m,t)] == EV_SOC_INIT * EV_CAP,     f"EVinit_{m}"
                else:
                    prob += SOC_ev[(m,t)] == SOC_ev[(m,t-1)],          f"EVfrz_{m}_{t}"
            else:
                prob += U_ev_ch[(m,t)] + U_ev_dis[(m,t)] <= 1,         f"EVME_{m}_{t}"
                prob += P_ev_ch[(m,t)]  <= EV_P_MAX * U_ev_ch[(m,t)],  f"EVchUB_{m}_{t}"
                prob += P_ev_dis[(m,t)] <= EV_P_MAX * U_ev_dis[(m,t)], f"EVdisUB_{m}_{t}"
                prob += SOC_ev[(m,t)] >= EV_SOC_MIN * EV_CAP,          f"ESOCmin_{m}_{t}"
                prob += SOC_ev[(m,t)] <= EV_SOC_MAX * EV_CAP,          f"ESOCmax_{m}_{t}"
                if t == 0:
                    prob += SOC_ev[(m,t)] == EV_SOC_INIT * EV_CAP,     f"EVinit_{m}"
                else:
                    prev = t - 1
                    if prev not in EV_AVAILABLE:
                        prev = max((s for s in EV_AVAILABLE if s < t), default=0)
                    prob += (
                        SOC_ev[(m,t)] ==
                        SOC_ev[(m,prev)]
                        + EV_EFF * P_ev_ch[(m,t)]
                        - P_ev_dis[(m,t)] / EV_EFF
                    ), f"ESOCdyn_{m}_{t}"

            if t == 7:
                prob += SOC_ev[(m,t)] >= EV_SOC_TARGET * EV_CAP,       f"EVtgt_{m}"

        # BESS end-of-day neutrality (Paper Eq. 35)
        if attempt == 1:
            prob += SOC_bess[(m,T-1)] >= BESS_SOC_FINAL_MIN * bess_cap_mwh, f"BfMin_{m}"
            prob += SOC_bess[(m,T-1)] <= BESS_SOC_FINAL_MAX * bess_cap_mwh, f"BfMax_{m}"
        else:
            prob += SOC_bess[(m,T-1)] >= BESS_SOC_MIN * bess_cap_mwh,       f"BfRelax_{m}"

        # Islanding + resync window [IMPORTANT-2]
        for t in TIME:
            if ISLAND_START <= t < ie:
                # During islanding: zero exchange
                prob += P_import[(m,t)] == 0, f"IsldImp_{m}_{t}"
                prob += P_export[(m,t)] == 0, f"IsldExp_{m}_{t}"
            elif t >= ie:
                steps = t - ie
                if steps in FLOW_POLICY:
                    # [FIX-1] Only steps 0-3 used — no 6-step window
                    lim = PM_MAX * FLOW_POLICY[steps]
                    prob += P_import[(m,t)] <= lim, f"FlwImp_{m}_{t}"
                    prob += P_export[(m,t)] <= lim, f"FlwExp_{m}_{t}"
                # steps >= 4: fully recovered, only variable bound PM_MAX applies

    # ── PCC ramp-rate constraint — overlap-aware [CRITICAL-1] + [FIX-2] ──────
    # ramp_limits[t] already accounts for simultaneous reconnections
    for t in range(1, T):
        total_t   = pl.lpSum(P_net[(m,t)]   for m in MG_SET)
        total_tm1 = pl.lpSum(P_net[(m,t-1)] for m in MG_SET)
        rlim = ramp_limits[t]
        prob += total_t - total_tm1 <=  rlim, f"RampUp_{t}"
        prob += total_tm1 - total_t <=  rlim, f"RampDn_{t}"

    # ── Solve ─────────────────────────────────────────────────────────────────
    # threads=1: CBC's parallel mode can deadlock on Windows for harder instances.
    # msg=1: show CBC progress so a slow solve is not mistaken for a freeze.
    solver = pl.PULP_CBC_CMD(
        msg=1,
        timeLimit=SOLVER_TIMEOUT,
        gapRel=OPT_GAP,
        threads=1,
    )
    t0 = time.time()
    prob.solve(solver)
    solve_time = time.time() - t0

    status  = pl.LpStatus[prob.status]
    obj_val = pl.value(prob.objective)

    if status not in ("Optimal", "Not Solved") or obj_val is None or obj_val > 1e9:
        if attempt < 3:
            print(f"   [retry {attempt}] {status} — relaxing end-SoC...")
            return solve_multi_mg(k_mg0, bess_cap_mwh, attempt + 1)
        return {"status": status, "cost": None, "solve_time": solve_time,
                "k_values": k, "bess_cap": bess_cap_mwh, "schedules": {}}

    # ── Extract schedules ─────────────────────────────────────────────────────
    def v(var): return pl.value(var) or 0.0

    schedules = {
        m: {
            "P_dg":       [v(P_dg[(m,t)])       for t in TIME],
            "P_import":   [v(P_import[(m,t)])    for t in TIME],
            "P_export":   [v(P_export[(m,t)])    for t in TIME],
            "P_net":      [v(P_net[(m,t)])       for t in TIME],
            "SOC_bess":   [v(SOC_bess[(m,t)])    for t in TIME],
            "SOC_ev":     [v(SOC_ev[(m,t)])      for t in TIME],
            "P_bess_ch":  [v(P_bess_ch[(m,t)])   for t in TIME],
            "P_bess_dis": [v(P_bess_dis[(m,t)])  for t in TIME],
            "P_ev_ch":    [v(P_ev_ch[(m,t)])     for t in TIME],
            "P_ev_dis":   [v(P_ev_dis[(m,t)])    for t in TIME],
            "P_shed":     [v(P_shed[(m,t)])      for t in TIME],
            "stage_cost": [v(stage_cost[(m,t)])  for t in TIME],
        }
        for m in MG_SET
    }

    # System-level aggregates
    total_net  = [sum(schedules[m]["P_net"][t]  for m in MG_SET) for t in TIME]
    ramp_used  = [0.0] + [abs(total_net[t] - total_net[t-1]) for t in range(1, T)]

    # [CRITIC-1] Remaining ramp capacity — use TIGHTEST applicable limit per hour
    ramp_remaining = [
        max(0.0, ramp_limits[t] - ramp_used[t]) for t in TIME
    ]

    # Cost-to-go per hour
    all_stage  = [sum(schedules[m]["stage_cost"][t] for m in MG_SET) for t in TIME]
    cost_to_go = [sum(all_stage[t:]) for t in TIME]

    # [STATE-1] t_remaining per MG
    t_remaining      = {m: [max(0, island_end[m] - t) for t in TIME] for m in MG_SET}
    t_remaining_norm = {m: [t_remaining[m][t] / k[m]  for t in TIME] for m in MG_SET}

    return {
        "status":           status,
        "cost":             obj_val,
        "solve_time":       solve_time,
        "k_values":         k,
        "island_end":       island_end,
        "bess_cap":         bess_cap_mwh,
        "schedules":        schedules,
        "total_net":        total_net,
        "ramp_used":        ramp_used,
        "ramp_remaining":   ramp_remaining,
        "ramp_limits":      ramp_limits,    # per-hour limit actually applied
        "cost_to_go":       cost_to_go,
        "t_remaining":      t_remaining,
        "t_remaining_norm": t_remaining_norm,

        # Meta-RL reference package
        "actor_state_ref": {
            m: {
                "P_load":           LOAD[m].tolist(),
                "P_ren":            PV[m].tolist(),
                "SOC_bess_norm":    [schedules[m]["SOC_bess"][t] / bess_cap_mwh for t in TIME],
                "SOC_ev_norm":      [schedules[m]["SOC_ev"][t]   / EV_CAP       for t in TIME],
                "t_remaining_norm": t_remaining_norm[m],
                "P_base_dg":        schedules[m]["P_dg"],
                "P_base_net":       schedules[m]["P_net"],
                "K_value":          k[m],
                "island_end":       island_end[m],
                "in_island":        [1 if ISLAND_START <= t < island_end[m] else 0 for t in TIME],
                "in_resync":        [1 if 0 <= t - island_end[m] < FLOW_RECOVERY_STEPS else 0 for t in TIME],
            }
            for m in MG_SET
        },
        "critic_ref": {
            "milp_cost_to_go":  cost_to_go,
            "ramp_remaining":   ramp_remaining,
            "ramp_used":        ramp_used,
            "ramp_limits":      ramp_limits,
            "total_net":        total_net,
            "c_import":         C_IMPORT.tolist(),
            "c_export":         C_EXPORT.tolist(),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4.  SENSITIVITY SWEEP
# ─────────────────────────────────────────────────────────────────────────────

def run_sweep():
    records = []
    total   = len(K_SWEEP) * len(BESS_CAP_SWEEP)
    run     = 0
    print(f"\n{'─'*70}")
    print(f"  Sweep: {len(K_SWEEP)} K-values × {len(BESS_CAP_SWEEP)} BESS sizes = {total} solves")
    print(f"{'─'*70}")

    for bess_cap in BESS_CAP_SWEEP:
        for k_mg0 in K_SWEEP:
            run += 1
            print(f"  [{run:2d}/{total}] K₀={k_mg0}h, BESS={bess_cap}MWh ...", end=" ", flush=True)
            res  = solve_multi_mg(k_mg0, bess_cap)
            cost = res.get("cost")
            ramp_viol = (
                sum(1 for r in res.get("ramp_used", [])
                    if r > res.get("ramp_limits", [DELTA_P_MAX_RESYNC]*T)[TIME.index(TIME[res["ramp_used"].index(r) if res.get("ramp_used") else 0])] + 0.01)
                if cost and res.get("ramp_used") else None
            )
            # Simpler violation count: compare to tightest resync limit
            if cost and res.get("ramp_used"):
                ramp_viol = sum(
                    1 for t in TIME
                    if res["ramp_used"][t] > res["ramp_limits"][t] + 0.01
                )
            else:
                ramp_viol = None

            print(f"{res['status']}  cost=${cost:,.0f}" if cost else res["status"])
            records.append({
                "K_mg0": k_mg0, "K_mg1": k_mg0+4, "K_mg2": k_mg0+8,
                "BESS_cap": bess_cap, "status": res["status"],
                "cost": cost, "solve_time": res.get("solve_time"),
                "ramp_viol": ramp_viol,
                "_result": res,
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  EXPORT META-RL REFERENCE CSVs
# ─────────────────────────────────────────────────────────────────────────────

def export_metarl_reference(result, tag="baseline"):
    if not result.get("schedules"):
        return

    # Actor CSV
    actor_rows = []
    for m in MG_SET:
        ref = result["actor_state_ref"][m]
        sched = result["schedules"][m]
        for t in TIME:
            actor_rows.append({
                "MG": m, "t": t,
                "K_value":          ref["K_value"],
                "island_end":       ref["island_end"],
                "BESS_cap":         result["bess_cap"],
                "P_load":           round(ref["P_load"][t], 4),
                "P_ren":            round(ref["P_ren"][t], 4),
                "SOC_bess_norm":    round(ref["SOC_bess_norm"][t], 4),
                "SOC_ev_norm":      round(ref["SOC_ev_norm"][t], 4),
                "t_remaining_norm": round(ref["t_remaining_norm"][t], 4),
                "P_base_dg":        round(ref["P_base_dg"][t], 4),
                "P_base_net":       round(ref["P_base_net"][t], 4),
                # MILP planned storage dispatch (+ = discharge), the agent's plan reference
                "P_base_bess":      round(sched["P_bess_dis"][t] - sched["P_bess_ch"][t], 4),
                "P_base_ev":        round(sched["P_ev_dis"][t]   - sched["P_ev_ch"][t],   4),
                "in_island":        ref["in_island"][t],
                "in_resync":        ref["in_resync"][t],
            })
    pd.DataFrame(actor_rows).to_csv(f"milp_actor_ref_{tag}.csv", index=False)

    # Critic CSV
    cref = result["critic_ref"]
    critic_rows = []
    for t in TIME:
        critic_rows.append({
            "t": t, "BESS_cap": result["bess_cap"],
            "K_mg0":            result["k_values"][0],
            "milp_cost_to_go":  round(cref["milp_cost_to_go"][t], 2),
            "ramp_remaining":   round(cref["ramp_remaining"][t], 4),
            "ramp_used":        round(cref["ramp_used"][t], 4),
            "ramp_limit":       cref["ramp_limits"][t],          # overlap-aware limit
            "total_net":        round(cref["total_net"][t], 4),
            "c_import":         cref["c_import"][t],
            "c_export":         round(cref["c_export"][t], 2),
        })
    pd.DataFrame(critic_rows).to_csv(f"milp_critic_ref_{tag}.csv", index=False)
    print(f"  [export] milp_actor_ref_{tag}.csv  +  milp_critic_ref_{tag}.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_single_result(result, title_suffix=""):
    if not result.get("schedules"):
        return

    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.40)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[1, 2])
    ax5 = fig.add_subplot(gs[2, 0])
    ax6 = fig.add_subplot(gs[2, 1])
    ax7 = fig.add_subplot(gs[2, 2])

    colors = ["#185FA5", "#0F6E56", "#993C1D"]
    hrs    = list(range(T))

    # Panel 1: PCC net power + ramp used + ramp limit (per-hour, overlap-aware)
    ax1.bar(hrs, result["total_net"], color="#B5D4F4", label="Total net (MW)", zorder=2)
    ax1r = ax1.twinx()
    ax1r.step(hrs, result["ramp_used"],    color="#E24B4A", lw=1.8, where="mid",
              label="Ramp used (MW/h)")
    ax1r.step(hrs, result["ramp_limits"],  color="#BA7517", lw=1.5, where="mid",
              linestyle="--", label="Ramp limit — overlap-aware (MW/h)")
    ax1r.step(hrs, result["ramp_remaining"], color="#639922", lw=1.2, where="mid",
              linestyle=":", label="Ramp remaining (MW/h)")
    for m in MG_SET:
        ie = result["island_end"][m]
        ax1.axvspan(ISLAND_START, ie, alpha=0.08, color=colors[m],
                    label=f"MG{m} island K={result['k_values'][m]}h")
    ax1.set_xlabel("Hour"); ax1.set_ylabel("Net power (MW)")
    ax1r.set_ylabel("Ramp (MW/h)")
    ax1.set_title(f"PCC aggregate: net power & overlap-aware ramp limit  {title_suffix}")
    l1, b1 = ax1.get_legend_handles_labels()
    l2, b2 = ax1r.get_legend_handles_labels()
    ax1.legend(l1+l2, b1+b2, fontsize=7, ncol=4, loc="upper left")

    # Panel 2: Per-MG net exchange
    for m in MG_SET:
        ax2.plot(hrs, result["schedules"][m]["P_net"], color=colors[m], lw=1.8, label=f"MG{m}")
        ax2.axvspan(ISLAND_START, result["island_end"][m], alpha=0.07, color=colors[m])
    ax2.axhline(0, color="k", lw=0.5, ls="--")
    ax2.set_title("Net exchange per MG (MW)"); ax2.set_xlabel("Hour"); ax2.legend(fontsize=8)

    # Panel 3: t_remaining_norm [STATE-1]
    for m in MG_SET:
        ax3.plot(hrs, result["t_remaining_norm"][m], color=colors[m], lw=1.8, label=f"MG{m}")
    ax3.set_ylim(-0.05, 1.05)
    ax3.axhline(0, color="k", lw=0.5, ls="--")
    ax3.set_title("t_remaining_norm (actor state)"); ax3.set_xlabel("Hour")
    ax3.set_ylabel("[0,1]"); ax3.legend(fontsize=8)

    # Panel 4: Cost-to-go
    ax4.plot(hrs, [c/1000 for c in result["cost_to_go"]], color="#534AB7", lw=2)
    ax4.set_title("MILP cost-to-go (critic input)")
    ax4.set_xlabel("Hour"); ax4.set_ylabel("Remaining cost ($k)")

    # Panel 5: BESS SoC
    for m in MG_SET:
        pct = [s / result["bess_cap"] * 100 for s in result["schedules"][m]["SOC_bess"]]
        ax5.plot(hrs, pct, color=colors[m], lw=1.8, label=f"MG{m}")
    ax5.axhline(BESS_SOC_MIN*100, color="gray", ls="--", lw=0.8)
    ax5.axhline(BESS_SOC_MAX*100, color="gray", ls="--", lw=0.8)
    ax5.set_ylim(0, 105); ax5.set_title("BESS SoC (%)"); ax5.set_xlabel("Hour")
    ax5.legend(fontsize=8)

    # Panel 6: EV SoC
    for m in MG_SET:
        pct = [s / EV_CAP * 100 for s in result["schedules"][m]["SOC_ev"]]
        ax6.plot(hrs, pct, color=colors[m], lw=1.8, label=f"MG{m}")
    ax6.axhline(EV_SOC_TARGET*100, color="#BA7517", ls="--", lw=1)
    ax6.set_ylim(0, 105); ax6.set_title("EV SoC (%)"); ax6.set_xlabel("Hour")
    ax6.legend(fontsize=8)

    # Panel 7: DG output
    for m in MG_SET:
        ax7.plot(hrs, result["schedules"][m]["P_dg"], color=colors[m], lw=1.8, label=f"MG{m} DG")
    ax7.set_title("DG output (MW)"); ax7.set_xlabel("Hour"); ax7.legend(fontsize=8)

    plt.suptitle(
        f"Multi-MG MILP v3 (overlap-aware ramp)  |  "
        f"K=[{result['k_values'][0]},{result['k_values'][1]},{result['k_values'][2]}]h  |  "
        f"BESS={result['bess_cap']}MWh  |  Cost=${result['cost']:,.0f}",
        fontsize=11, fontweight="bold"
    )
    fname = f"milp_v3_K{result['k_values'][0]}_BESS{int(result['bess_cap'])}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"  [plot] Saved → {fname}")
    plt.show()


def plot_sensitivity(df_results):
    df_ok = df_results[df_results["cost"].notna()].copy()
    if df_ok.empty:
        return

    colors_b = {2: "#D55E00", 4: "#0072B2", 5: "#009E73"}
    markers  = {2: "o", 4: "s", 5: "^"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for cap in BESS_CAP_SWEEP:
        sub = df_ok[df_ok["BESS_cap"] == cap].sort_values("K_mg0")
        if sub.empty: continue
        ax.plot(sub["K_mg0"], sub["cost"]/1000,
                color=colors_b[cap], marker=markers[cap], lw=2, ms=8, label=f"BESS={cap}MWh")
        for _, row in sub.iterrows():
            ax.annotate(f"${row['cost']/1000:.1f}k", xy=(row["K_mg0"], row["cost"]/1000),
                        xytext=(0,9), textcoords="offset points", fontsize=8,
                        ha="center", color=colors_b[cap])
    ax.set_xlabel("Lead MG K₀ (hours)"); ax.set_ylabel("Total cost ($k)")
    ax.set_title("Cost vs K-value\n(multi-MG, staggered, overlap-aware ramp)")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_xticks(K_SWEEP)

    ax2 = axes[1]
    for cap in BESS_CAP_SWEEP:
        sub = df_ok[df_ok["BESS_cap"] == cap].sort_values("K_mg0")
        if sub.empty: continue
        offset = (BESS_CAP_SWEEP.index(cap) - 1) * 0.3
        ax2.bar([k + offset for k in sub["K_mg0"]], sub["ramp_viol"].fillna(0),
                width=0.28, color=colors_b[cap], label=f"BESS={cap}MWh", alpha=0.85)
    ax2.set_xlabel("Lead MG K₀ (hours)"); ax2.set_ylabel("Ramp violations (h)")
    ax2.set_title(f"Ramp violations (overlap-aware limit)\n"
                  f"1-MG={DELTA_P_MAX_RESYNC}, 2-MG={DELTA_P_MAX_2MG}, "
                  f"3-MG={DELTA_P_MAX_3MG} MW/h")
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3, axis="y"); ax2.set_xticks(K_SWEEP)

    plt.suptitle("Multi-MG MILP v3 Sensitivity  |  Overlap-aware ramp limit",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("milp_v3_sensitivity.png", dpi=150, bbox_inches="tight")
    print("  [plot] Saved → milp_v3_sensitivity.png")
    plt.show()


def print_summary(df):
    df_ok = df[df["cost"].notna()].copy()
    df_ok["cost_k$"] = (df_ok["cost"]/1000).round(2)
    print("\n" + "="*80)
    print("  RESULTS SUMMARY — MILP v3")
    print("="*80)
    print(df_ok[["K_mg0","K_mg1","K_mg2","BESS_cap","status",
                 "cost_k$","ramp_viol","solve_time"]].to_string(index=False))
    print("\n  FIX VERIFICATION:")
    zero_viol = df_ok[df_ok["ramp_viol"] == 0]
    print(f"  Scenarios with zero ramp violations: {len(zero_viol)}/{len(df_ok)}")
    print("="*80)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Verify fix: print window schedules for each K
    print("\n[Fix verification] Checking resync window overlaps...")
    for k_mg0 in K_SWEEP:
        k          = {0: k_mg0, 1: k_mg0+4, 2: k_mg0+8}
        island_end = {m: min(ISLAND_START + k[m], T-1) for m in MG_SET}
        ramp_lims  = compute_ramp_limits(island_end)
        overlaps   = [t for t in TIME
                      if sum(1 for m in MG_SET if 0 <= t - island_end[m] < FLOW_RECOVERY_STEPS) > 1]
        print(f"  K₀={k_mg0}h: island_end={[island_end[m] for m in MG_SET]}  "
              f"overlap hours={overlaps if overlaps else 'none'}  "
              f"max_ramp_limit={max(ramp_lims):.1f}  min_resync_limit={DELTA_P_MAX_RESYNC}")

    print("\n[Step 1] Baseline solve  K₀=4h, BESS=4MWh ...")
    base = solve_multi_mg(k_mg0=4, bess_cap_mwh=4.0, verbose_windows=True)
    if base["cost"]:
        print(f"  Status        : {base['status']}")
        print(f"  Total cost    : ${base['cost']:,.2f}")
        ramp_viols = sum(1 for t in TIME if base["ramp_used"][t] > base["ramp_limits"][t] + 0.01)
        print(f"  Ramp viol.    : {ramp_viols}")
        print(f"  Solve time    : {base['solve_time']:.1f}s")
        print(f"\n  t_remaining_norm sample (MG-0, t=8-13):")
        print("  ", [round(base['t_remaining_norm'][0][t], 3) for t in range(8, 14)])
        print(f"\n  ramp_remaining sample (t=8-14):")
        print("  ", [round(base['ramp_remaining'][t], 3) for t in range(8, 15)])
        plot_single_result(base, "(K₀=4h, BESS=4MWh)")
        export_metarl_reference(base, tag="K4_BESS4")

    print("\n[Step 2] Full sensitivity sweep ...")
    df = run_sweep()
    print_summary(df)
    plot_sensitivity(df)

    print("\n[Step 3] Exporting all Meta-RL references ...")
    for _, row in df[df["cost"].notna()].iterrows():
        r   = row["_result"]
        tag = f"K{int(row['K_mg0'])}_BESS{int(row['BESS_cap'])}"
        if r.get("schedules"):
            export_metarl_reference(r, tag=tag)

    df.drop(columns=["_result"]).to_csv("milp_v3_results.csv", index=False)
    print(f"\n  [done] milp_v3_results.csv saved.")
    print(f"  Total solver time: {df['solve_time'].sum():.1f}s")
    print("=" * 80)
