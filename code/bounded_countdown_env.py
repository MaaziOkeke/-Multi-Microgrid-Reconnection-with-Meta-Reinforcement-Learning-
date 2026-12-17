"""
mg_resync_env_pandapower.py
============================
Static AC power-flow Meta-RL environment for adaptive multi-microgrid
resynchronization with aggregated EV fleets.

Implements the MDP defined in MDP_Specification.md:
  - per-microgrid agent on an IEEE 33-bus feeder (pandapower AC power flow)
  - action  = [P_BESS, Q_BESS, P_EV, Q_EV]   (active + reactive, normalized [-1,1])
  - obs (13)= [V_pcc, V_min, P_pcc, Q_pcc, df, tau, SoC_B, SoC_E,
               eta_EV, P_base, Q_base, P_net, P_ren]
  - reward  = -(w_c C + w_r ramp + w_v volt + w_f freq + w_p plan + w_d deg) + w_b bonus
  - transition: SoC update -> AC power flow (pandapower) -> exogenous/clock update
  - privileged z = [ramp_remaining, cost_to_go, dP_milp]  (info dict; critic-only)

Author: Okeke Uzondu Henry (UESTC).  Supervisor: Prof. Jian Li.

Notes
-----
* Episode = islanding window (K hours) followed by a grid-connected settle window,
  so SoC discharges during the island and recharges after reconnection.
* The MILP baseline here is a lightweight stub (balanced-dispatch reference) with a
  clean interface; replace `_load_milp_reference` with the milp_*_ref CSVs when the
  upper layer is integrated.
"""

import numpy as np
import pandapower as pp
import pandapower.networks as nw
import warnings
import pandas as pd

# pandapower 3.4.0 writes power-flow results back with in-place ndarray assignment
# (e.g. net[res]["p_mw"].values[:] = ...), which raises "assignment destination is
# read-only" under pandas copy-on-write (the default from pandas 3.0). Disabling CoW
# keeps those result arrays writeable. This is a no-op when CoW is already off and
# only restores the historical copy semantics this code was validated under.
try:
    pd.set_option("mode.copy_on_write", False)
except Exception:
    pass
warnings.filterwarnings("ignore")  # suppress pandapower convergence chatter; we handle it


# --------------------------------------------------------------------------- #
#  Task definition (Meta-RL: distribution p(T))                               #
# --------------------------------------------------------------------------- #
class Task:
    """One resynchronization scenario sampled from p(T)."""
    def __init__(self, K, load_scale, grid_strength, soc_b0, soc_e0,
                 renewable, ev_windows):
        self.K = K                      # islanding duration (hours)
        self.load_scale = load_scale    # multiplies base feeder load
        self.grid_strength = grid_strength
        self.soc_b0 = soc_b0
        self.soc_e0 = soc_e0
        self.renewable = renewable      # peak renewable (MW)
        self.ev_windows = ev_windows    # list of (start_h, end_h) availability windows

    def __repr__(self):
        return (f"Task(K={self.K}h, load={self.load_scale:.2f}, "
                f"soc_b0={self.soc_b0}, soc_e0={self.soc_e0}, ren={self.renewable:.2f})")


# --------------------------------------------------------------------------- #
#  Environment                                                                #
# --------------------------------------------------------------------------- #
class MicrogridResyncEnv:
    OBS_DIM = 13
    ACT_DIM = 4
    PRIV_DIM = 3

    def __init__(self, dt_minutes=15, settle_hours=2.0, seed=None,
                 bess_bus=17, ev_bus=24, dg_bus=6, milp_ref_dir="./milp_refs/",
                 energy_margin_obs=False, topology="case33bw", load_target_mw=None,
                 feasibility_gate=False):
        self.dt_h = dt_minutes / 60.0          # control interval (hours)
        self.settle_h = settle_hours
        self.milp_ref_dir = milp_ref_dir       # folder with milp_*_ref_K*_BESS*.csv
        self.island_start_hour = 8             # MILP ISLAND_START — episode aligns here
        self.rng = np.random.default_rng(seed)
        # opt-in extra observation feature (K-invariant energy margin); default OFF so
        # 13-dim checkpoints and existing experiments are unaffected. ON -> 14-dim obs.
        self.energy_margin_obs = bool(energy_margin_obs)
        self.island_offset_steps = 0           # grid-connected pre-island delay (multi-MG timing)
        self.reconnect_step = 0

        # --- device ratings (MVA / MWh), sized for the 3.7 MW IEEE 33-bus feeder
        #     and aligned with the proposal (BESS 1-5 MWh, 500-2000 EVs @ 60 kWh).
        self.S_B = 1.0                          # BESS converter rating (MVA)
        self.E_B = 4.0                          # BESS energy capacity (MWh, 4-hour)
        self.eff_b = 0.95                       # BESS round-trip efficiency
        self.soc_b_min, self.soc_b_max = 0.20, 0.90

        self.S_E = 1.5                          # EV-fleet converter rating (MVA)
        self.E_E_full = 6.0                     # EV dispatchable energy at full availability (MWh)
        self.eff_e = 0.90                       # EV round-trip efficiency
        self.soc_e_min, self.soc_e_max = 0.20, 1.00

        # --- network bus assignments ----------------------------------------
        self.pcc_bus = 0                        # PCC / main-grid coupling bus (slack when connected)
        self.bess_bus = bess_bus
        self.ev_bus = ev_bus
        self.dg_bus = dg_bus                    # local grid-forming DG (island slack)

        # --- reward weights --------------------------------------------------
        self.w = dict(cost=1.0, ramp=5.0, volt=4.0, freq=1.0,
                      plan=0.5, deg=0.2, bonus=2.0)
        self.eps_v = 0.05                       # voltage deadband (pu)
        self.dP_ramp = 0.30                     # per-MG PCC ramp budget (MW per step)

        self.gamma = 0.99
        self.topology = topology
        self.load_target_mw = load_target_mw
        self.feasibility_gate = bool(feasibility_gate)   # bounded-DG + UFLS during islanding
        self._build_base_network()

    # ------------------------------------------------------------------ #
    #  Network construction                                              #
    # ------------------------------------------------------------------ #
    def _build_base_network(self):
        """Load IEEE 33-bus and attach DG, BESS, EV, and a switchable island slack."""
        net = getattr(nw, self.topology)()
        self.base_load_p = net.load.p_mw.values.copy()
        self.base_load_q = net.load.q_mvar.values.copy()
        if self.load_target_mw is not None and self.base_load_p.sum() > 0:
            _sc = self.load_target_mw / self.base_load_p.sum()
            self.base_load_p = self.base_load_p * _sc
            self.base_load_q = self.base_load_q * _sc
            net.load["p_mw"] = self.base_load_p
            net.load["q_mvar"] = self.base_load_q

        # Local grid-forming DG as a generator (becomes slack when islanded)
        pp.create_gen(net, self.dg_bus, p_mw=1.5, vm_pu=1.0, name="DG",
                      max_p_mw=4.0, min_p_mw=0.0, slack=False, in_service=True)
        self.dg_idx = net.gen.index[-1]

        # Renewable as a static generator at the DG bus (P only)
        pp.create_sgen(net, self.dg_bus, p_mw=0.0, q_mvar=0.0, name="REN")
        self.ren_idx = net.sgen.index[-1]

        # BESS and EV as controllable P/Q injections (sgen: +P = inject/discharge)
        pp.create_sgen(net, self.bess_bus, p_mw=0.0, q_mvar=0.0, name="BESS")
        self.bess_idx = net.sgen.index[-1]
        pp.create_sgen(net, self.ev_bus, p_mw=0.0, q_mvar=0.0, name="EV")
        self.ev_idx = net.sgen.index[-1]

        # Identify the PCC line (the line incident to the PCC bus) to open on islanding
        mask = (net.line.from_bus == self.pcc_bus) | (net.line.to_bus == self.pcc_bus)
        _idx = net.line.index[mask]
        self.pcc_line = int(_idx[0]) if len(_idx) else None   # None -> PCC behind a transformer
        # base PCC tie length — scaled by 1/grid_strength so a weaker grid presents
        # a higher tie impedance (more voltage drop under import). Affects grid-
        # connected operation only; irrelevant while islanded (PCC line open).
        self.pcc_line_base_len = (float(net.line.at[self.pcc_line, "length_km"])
                                  if self.pcc_line is not None else 0.0)

        self.net = net

    # ------------------------------------------------------------------ #
    #  Task sampling (Meta-RL p(T))                                      #
    # ------------------------------------------------------------------ #
    def sample_task(self, ood=False):
        # K in {4,8,12}: islanding starts at MILP hour 8, so K=16 would end at
        # hour 24 (horizon end) with no recovery window in the MILP reference.
        # Restricting to {4,8,12} keeps every task's MILP plan well-defined.
        K = self.rng.choice([4, 8, 12])
        soc_b0 = self.rng.choice([0.3, 0.5, 0.7])
        soc_e0 = self.rng.choice([0.3, 0.5, 0.7])
        if not ood:
            # ---- training (in-distribution) ----
            load_scale = self.rng.choice([0.7, 1.0, 1.0, 1.3])     # low / base / peak
            grid_strength = self.rng.choice([0.5, 1.0, 2.0])
            renewable = self.rng.choice([0.5, 1.5, 2.5])           # cloudy / windy / sunny
        else:
            # ---- held-out (out-of-distribution) test conditions, harder and
            #      never seen in training: heavier load, weaker grid, low renewable.
            #      Adaptation must recover the resulting zero-shot performance gap.
            load_scale = self.rng.choice([1.4, 1.5])               # > any training load
            grid_strength = self.rng.choice([0.4])                 # weaker than training
            renewable = self.rng.choice([0.3])                     # lower than training
        ev_windows = [(0, 7), (16, 24)]                            # proposal availability windows
        return Task(K, load_scale, grid_strength, soc_b0, soc_e0, renewable, ev_windows)

    # ------------------------------------------------------------------ #
    #  Episode reset                                                     #
    # ------------------------------------------------------------------ #
    def reset(self, task=None, island_offset_steps=0):
        self.task = task if task is not None else self.sample_task()
        self.K = self.task.K
        self.island_offset_steps = int(island_offset_steps)
        self.island_steps = int(round(self.K / self.dt_h))
        self.reconnect_step = self.island_offset_steps + self.island_steps
        self.settle_steps = int(round(self.settle_h / self.dt_h))
        self.H = self.reconnect_step + self.settle_steps

        self.t = 0
        self.soc_b = float(self.task.soc_b0)
        self.soc_e = float(self.task.soc_e0)
        self.prev_p_pcc = 0.0

        # apply task load scaling
        self.net.load.p_mw = self.base_load_p * self.task.load_scale
        self.net.load.q_mvar = self.base_load_q * self.task.load_scale
        self._scaled_load_p = (self.base_load_p * self.task.load_scale).copy()
        self._scaled_load_q = (self.base_load_q * self.task.load_scale).copy()
        # apply grid strength: weaker grid -> longer (higher-impedance) PCC tie
        if self.pcc_line is not None:
            self.net.line.at[self.pcc_line, "length_km"] = \
                self.pcc_line_base_len / max(self.task.grid_strength, 0.1)

        self._milp_ref = self._load_milp_reference()   # baseline trajectory (P,Q) per step
        self._set_island_mode(True)                     # episode begins islanded
        self._zero_injections()
        self._run_pf()
        return self._get_obs()

    # ------------------------------------------------------------------ #
    #  Step                                                              #
    # ------------------------------------------------------------------ #
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        # ---- scale normalized action to physical P/Q ------------------
        P_B = a[0] * self.S_B
        Q_B = a[1] * self.S_B
        eta = self._ev_availability(self.t)
        P_E = a[2] * self.S_E * eta
        Q_E = a[3] * self.S_E * eta

        # ---- feasibility projection -----------------------------------
        P_B, Q_B = self._project_apparent(P_B, Q_B, self.S_B)
        P_E, Q_E = self._project_apparent(P_E, Q_E, self.S_E * max(eta, 1e-6))
        P_B = self._project_soc(P_B, self.soc_b, self.E_B,
                                self.soc_b_min, self.soc_b_max, self.eff_b)
        E_E = max(self.E_E_full * eta, 1e-6)
        P_E = self._project_soc(P_E, self.soc_e, E_E,
                                self.soc_e_min, self.soc_e_max, self.eff_e)

        # ---- SoC update (active power only; +P = discharge -> SoC down) -
        self.soc_b = float(np.clip(self.soc_b - P_B * self.dt_h / self.E_B * self.eff_b,
                                   self.soc_b_min, self.soc_b_max))
        self.soc_e = float(np.clip(self.soc_e - P_E * self.dt_h / E_E * self.eff_e,
                                   self.soc_e_min, self.soc_e_max))

        # ---- exogenous: renewable + clock; islanded vs reconnected -----
        connected = (self.t < self.island_offset_steps) or (self.t >= self.reconnect_step)
        self._set_island_mode(not connected)
        if self.feasibility_gate:
            self.net.load["p_mw"] = self._scaled_load_p     # restore full load (gate sheds per-step)
            self.net.load["q_mvar"] = self._scaled_load_q
        self.net.sgen.at[self.ren_idx, "p_mw"] = self._renewable(self.t)
        self.net.sgen.at[self.bess_idx, "p_mw"] = P_B
        self.net.sgen.at[self.bess_idx, "q_mvar"] = Q_B
        self.net.sgen.at[self.ev_idx, "p_mw"] = P_E
        self.net.sgen.at[self.ev_idx, "q_mvar"] = Q_E

        converged = self._run_pf()
        shed_mw = self._feasibility_gate()      # bounded-DG + UFLS; no-op unless gate ON & islanded
        converged = bool(self.net.converged)  # final corrective solve, not stale initial flag

        # ---- reward ----------------------------------------------------
        reward, terms = self._reward(P_B, Q_B, P_E, Q_E, converged)
        reward = float(np.nan_to_num(reward, nan=-50.0, posinf=0.0, neginf=-50.0))
        self.prev_p_pcc = self._p_pcc()

        self.t += 1
        done = self.t >= self.H
        obs = self._get_obs()
        info = dict(privileged=self._privileged(), terms=terms,
                    converged=converged, P_B=P_B, Q_B=Q_B, P_E=P_E, Q_E=Q_E,
                    soc_b=self.soc_b, soc_e=self.soc_e, eta=eta,
                    connected=connected, p_pcc=self.prev_p_pcc,
                    shed_mw=shed_mw,
                    ens_frac=shed_mw / max(float(self._scaled_load_p.sum()), 1e-6))
        return obs, reward, done, info

    # ------------------------------------------------------------------ #
    #  Physical feasibility gate (bounded-DG under-frequency load shed)  #
    # ------------------------------------------------------------------ #
    def _feasibility_gate(self, max_iter=30, tol=1e-6):
        # Native proportional P/Q shedding, with explicit solved-bound acceptance.
        self.dg_gate_status = 'NOT_ISLANDED' if not self.islanded else 'DISABLED'
        self.dg_gate_iterations = 0
        if not self.feasibility_gate or not self.islanded:
            return 0.0
        requested = float(self.net.load.p_mw.sum())
        self.dg_gate_status = 'NOT_CHECKED'
        for iteration in range(max_iter + 1):
            if not bool(self.net.converged):
                self.dg_gate_status = 'AC_NONCONVERGENCE'
                break
            dg = float(self.net.res_gen.at[self.dg_idx, 'p_mw'])
            lower = float(self.net.gen.at[self.dg_idx, 'min_p_mw'])
            upper = float(self.net.gen.at[self.dg_idx, 'max_p_mw'])
            if not np.isfinite(dg):
                self.dg_gate_status = 'NONFINITE_DG'
                break
            if dg < lower - tol:
                self.dg_gate_status = 'LOWER_BOUND_SURPLUS_SHEDDING_CANNOT_FIX'
                break
            if dg <= upper + tol:
                self.dg_gate_status = 'ACCEPTED'
                break
            total = float(self.net.load.p_mw.sum())
            if total <= 1e-9 or iteration == max_iter:
                self.dg_gate_status = 'NO_DEMAND_LEFT' if total <= 1e-9 else 'ITERATION_LIMIT'
                break
            factor = max(0.0, (total - (dg-upper)) / total)
            self.net.load['p_mw'] *= factor
            self.net.load['q_mvar'] *= factor
            soc = (self.soc_b, self.soc_e)
            self._run_pf()
            assert soc == (self.soc_b, self.soc_e), 'Corrective PF changed SoC'
            self.dg_gate_iterations += 1
        return max(0.0, requested-float(self.net.load.p_mw.sum()))

    # ------------------------------------------------------------------ #
    #  Power-flow helpers                                                #
    # ------------------------------------------------------------------ #
    def _run_pf(self):
        numba = getattr(self, "_numba", True)
        try:
            pp.runpp(self.net, calculate_voltage_angles=True, init="results", numba=numba)
            return True
        except Exception:
            pass
        try:
            pp.runpp(self.net, init="flat", numba=numba)
            return True
        except Exception:
            pass
        if numba:
            # numba may be unavailable/incompatible on this machine; disable it
            # permanently for this env and retry the (slower) pure-Python solver.
            self._numba = False
            try:
                pp.runpp(self.net, init="flat", numba=False)
                return True
            except Exception:
                return False
        return False

    def _set_island_mode(self, islanded):
        """Toggle PCC line + slack assignment between grid-connected and islanded."""
        if self.pcc_line is not None:
            self.net.line.at[self.pcc_line, "in_service"] = (not islanded)
        # main-grid ext_grid is slack when connected; DG gen is slack when islanded
        self.net.ext_grid.at[0, "in_service"] = (not islanded)
        self.net.gen.at[self.dg_idx, "slack"] = islanded
        self.net.gen.at[self.dg_idx, "in_service"] = True
        self.islanded = islanded

    def _zero_injections(self):
        self.net.sgen.at[self.bess_idx, "p_mw"] = 0.0
        self.net.sgen.at[self.bess_idx, "q_mvar"] = 0.0
        self.net.sgen.at[self.ev_idx, "p_mw"] = 0.0
        self.net.sgen.at[self.ev_idx, "q_mvar"] = 0.0
        self.net.sgen.at[self.ren_idx, "p_mw"] = self._renewable(0)

    def _p_pcc(self):
        """Active power imported at the PCC (MW). 0 when islanded."""
        if self.islanded:
            return 0.0
        try:
            v = float(self.net.res_ext_grid.p_mw.iloc[0])
            return v if np.isfinite(v) else 0.0
        except Exception:
            return 0.0

    def _q_pcc(self):
        if self.islanded:
            return 0.0
        try:
            v = float(self.net.res_ext_grid.q_mvar.iloc[0])
            return v if np.isfinite(v) else 0.0
        except Exception:
            return 0.0

    # ------------------------------------------------------------------ #
    #  Feasibility projections                                           #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _project_apparent(P, Q, S):
        s = np.hypot(P, Q)
        if s > S and s > 1e-9:
            scale = S / s
            return P * scale, Q * scale
        return P, Q

    def _project_soc(self, P, soc, E, soc_min, soc_max, eff):
        """Clip active power so SoC stays within [soc_min, soc_max] over dt."""
        # discharging (P>0) lowers SoC; charging (P<0) raises it
        max_dis = (soc - soc_min) * E / (self.dt_h * eff)     # P>0 limit
        max_chg = (soc_max - soc) * E / (self.dt_h * eff)     # |P<0| limit
        return float(np.clip(P, -max_chg, max_dis))

    # ------------------------------------------------------------------ #
    #  Exogenous signals                                                 #
    # ------------------------------------------------------------------ #
    def _hour_of(self, step):
        """Map a control step to an hour-of-day for availability/renewable."""
        return (step * self.dt_h) % 24.0

    def _ev_availability(self, step):
        h = self._hour_of(step)
        for (a, b) in self.task.ev_windows:
            if a <= h < b:
                return 1.0
        return 0.0

    def _renewable(self, step):
        """Simple diurnal renewable shape scaled by task peak."""
        h = self._hour_of(step)
        shape = max(0.0, np.sin(np.pi * (h - 6) / 12.0))   # daylight bell, 0 at night
        return float(self.task.renewable * shape)

    # ------------------------------------------------------------------ #
    #  MILP reference loader (Innovation 2)                               #
    # ------------------------------------------------------------------ #
    # K-value -> (K_mg0 file, MG row). The sweep solves K_mg0 in {4,8,12};
    # per-MG K_value = K_mg0 + 4*MG, so every K in {4,8,12,16,20} is available.
    _K_TO_FILE = {4: (4, 0), 8: (8, 0), 12: (12, 0), 16: (8, 2), 20: (12, 2)}

    def _milp_hour(self, step):
        """Align env step to MILP hour: episode begins at MILP ISLAND_START."""
        return min(self.island_start_hour + int(step * self.dt_h), 23)

    def _load_milp_reference(self, bess_cap=4):
        """
        Per-step reference from the MILP CSVs:
          P_base_bess, P_base_ev (planned dispatch, MW, +discharge),
          cost_to_go (normalized 1->0), ramp_remaining (MW).
        Falls back to a heuristic if the CSVs are absent (so the env always runs).
        """
        import os, csv
        kmg0, mg = self._K_TO_FILE.get(self.K, (None, None))
        actor_p = os.path.join(self.milp_ref_dir,
                               f"milp_actor_ref_K{kmg0}_BESS{bess_cap}.csv")
        critic_p = os.path.join(self.milp_ref_dir,
                                f"milp_critic_ref_K{kmg0}_BESS{bess_cap}.csv")
        if kmg0 is None or not (os.path.exists(actor_p) and os.path.exists(critic_p)):
            return self._heuristic_reference()

        try:
            # actor rows for this MG, indexed by hour
            a_by_hour = {}
            with open(actor_p) as f:
                for row in csv.DictReader(f):
                    if int(row["MG"]) == mg:
                        a_by_hour[int(row["t"])] = row
            # critic rows by hour (system-level)
            c_by_hour = {}
            with open(critic_p) as f:
                for row in csv.DictReader(f):
                    c_by_hour[int(row["t"])] = row

            ctg0 = float(c_by_hour[self.island_start_hour]["milp_cost_to_go"]) + 1e-6
            ref = []
            for s in range(self.H + 1):
                h = self._milp_hour(s)
                a, c = a_by_hour[h], c_by_hour[h]
                ref.append(dict(
                    P_base_bess=float(a["P_base_bess"]),
                    P_base_ev=float(a["P_base_ev"]),
                    cost_to_go=float(c["milp_cost_to_go"]) / ctg0,   # normalized 1->0
                    ramp_remaining=float(c["ramp_remaining"]),
                    source="milp",
                ))
            return ref
        except Exception:
            return self._heuristic_reference()

    def _heuristic_reference(self):
        """Fallback used only when MILP CSVs are missing."""
        ref = []
        for s in range(self.H + 1):
            connected = s >= self.island_steps
            P_b = 0.4 if not connected else -0.3
            P_e = (0.3 if not connected else -0.2) * self._ev_availability(s)
            frac = max(0.0, (self.H - s) / max(self.H, 1))
            ref.append(dict(P_base_bess=P_b, P_base_ev=P_e,
                            cost_to_go=frac, ramp_remaining=self.dP_ramp,
                            source="heuristic"))
        return ref

    # ------------------------------------------------------------------ #
    #  Observation / privileged                                          #
    # ------------------------------------------------------------------ #
    def _get_obs(self):
        vm = self.net.res_bus.vm_pu.values
        v_pcc = float(vm[self.pcc_bus]) if np.isfinite(vm[self.pcc_bus]) else 1.0
        v_min = float(np.nanmin(vm)) if np.any(np.isfinite(vm)) else 1.0
        p_pcc = self._p_pcc()
        q_pcc = self._q_pcc()
        df = 0.0 if not self.islanded else self._freq_dev()
        if self.t < self.island_offset_steps:
            tau = 1.0
        elif self.t < self.reconnect_step:
            tau = (self.reconnect_step - self.t) / max(self.island_steps, 1)
        else:
            tau = 0.0
        eta = self._ev_availability(self.t)
        ref = self._milp_ref[min(max(self.t - self.island_offset_steps, 0), len(self._milp_ref) - 1)]
        p_net = (self.net.load.p_mw.sum() - self._renewable(self.t))
        p_base = (ref["P_base_bess"] + ref["P_base_ev"]) / (self.S_B + self.S_E)
        full = np.array([
            v_pcc, v_min,
            p_pcc / 5.0, q_pcc / 5.0,            # normalize by ~feeder base
            df, tau,
            self.soc_b, self.soc_e, eta,
            np.clip(p_base, -1, 1), 0.0,         # P_base (MILP storage plan), Q_base (MILP active-only)
            np.clip(p_net / 5.0, -1, 1),
            self._renewable(self.t) / max(self.task.renewable, 1e-6),
        ], dtype=np.float32)
        reduced = np.array([
            v_pcc, v_min,
            p_pcc / 5.0, q_pcc / 5.0,
            df, tau,
            self.soc_b, self.soc_e, eta,
            # P_base, Q_base intentionally HIDDEN from the actor (partial obs)
            np.clip(p_net / 5.0, -1, 1),
            self._renewable(self.t) / max(self.task.renewable, 1e-6),
        ], dtype=np.float32)
        obs = reduced if getattr(self, "partial_obs", False) else full
        if getattr(self, "energy_margin_obs", False):
            obs = np.concatenate([obs, [self._energy_margin()]])
        # safety net: a non-converged / degenerate power flow can leak NaN/inf;
        # keep the observation finite so the policy network is never corrupted.
        mode = getattr(self, 'timing_encoding', None)
        if mode is not None:
            if getattr(self, 'partial_obs', False) or self.energy_margin_obs:
                raise ValueError('Pilot requires full observation and no energy margin')
            h = float(self.K) if self.t < self.island_offset_steps else max((self.reconnect_step-self.t)*self.dt_h, 0.0)
            obs[5] = h / (float(self.K) if mode == 'normalized' else 12.0)
            obs = np.concatenate([obs, [float(self.K)/12.0]])
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    def _energy_margin(self):
        """K-invariant 'how long can storage hold' signal: dischargeable stored
        energy divided by the projected net-load energy deficit over the remaining
        island. Independent of absolute K, so it supports cross-K generalization."""
        eta = self._ev_availability(self.t)
        stored = ((self.soc_b - self.soc_b_min) * self.E_B
                  + (self.soc_e - self.soc_e_min) * self.E_E_full * eta)
        dg = float(self.net.gen.at[self.dg_idx, "p_mw"])
        deficit_p = max(float(self.net.load.p_mw.sum()) - self._renewable(self.t) - dg, 0.0)
        remain_h = max(self.reconnect_step - self.t, 1) * self.dt_h
        deficit_e = deficit_p * remain_h
        margin = stored / max(deficit_e, 1e-3)
        return float(np.clip(margin / 3.0, 0.0, 1.0))

    def _freq_dev(self):
        """Proxy frequency deviation from islanded power imbalance (normalized)."""
        gen = (self.net.res_sgen.p_mw.sum()
               + (self.net.res_gen.p_mw.sum() if len(self.net.res_gen) else 0.0))
        imbalance = (self.net.load.p_mw.sum() - gen)
        return float(np.clip(imbalance / 5.0, -1, 1))

    def _privileged(self):
        """z = [ramp_remaining, cost_to_go, dP_milp]  (critic-only, training).
        Sourced from the MILP CSVs (Innovation 2); dP_milp is the realised
        storage dispatch minus the MILP-planned dispatch."""
        ref = self._milp_ref[min(self.t, len(self._milp_ref) - 1)]
        ramp_remaining = ref["ramp_remaining"] / 3.0          # normalize by max ramp limit
        cost_to_go = ref["cost_to_go"]                        # already normalized 1->0
        actual_storage = (self.net.sgen.at[self.bess_idx, "p_mw"]
                          + self.net.sgen.at[self.ev_idx, "p_mw"])
        dP = actual_storage - (ref["P_base_bess"] + ref["P_base_ev"])
        z = np.array([ramp_remaining, cost_to_go, dP], dtype=np.float32)
        if getattr(self, "partial_obs", False):
            # critic gets the MILP baseline the actor can no longer see (genuine asymmetry)
            p_base = np.clip((ref["P_base_bess"] + ref["P_base_ev"])
                             / (self.S_B + self.S_E), -1, 1)
            z = np.concatenate([[p_base, 0.0], z]).astype(np.float32)  # [P_base, Q_base, ...]
        return np.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------ #
    #  Reward                                                            #
    # ------------------------------------------------------------------ #
    def _reward(self, P_B, Q_B, P_E, Q_E, converged):
        if not converged:
            return -50.0, dict(diverged=True)

        vm = self.net.res_bus.vm_pu.values
        vm_valid = vm[~np.isnan(vm)]          # islanded grid-side bus is isolated (NaN); exclude
        # cost: grid import + storage usage
        cost = max(self._p_pcc(), 0.0) * self.dt_h + 0.02 * (abs(P_B) + abs(P_E))
        # ramp at PCC
        ramp = max(0.0, abs(self._p_pcc() - self.prev_p_pcc) - self.dP_ramp)
        # voltage violation across energized buses
        volt = float(np.sum(np.maximum(0.0, np.abs(vm_valid - 1.0) - self.eps_v)))
        # frequency deviation (islanded)
        freq = abs(self._freq_dev()) if self.islanded else 0.0
        # plan deviation from MILP storage dispatch (active power only;
        # reactive Q is left free so the agent can use it for voltage support)
        ref = self._milp_ref[min(self.t, len(self._milp_ref) - 1)]
        plan = abs(P_B - ref["P_base_bess"]) + abs(P_E - ref["P_base_ev"])
        # EV degradation (throughput)
        deg = abs(P_E) * self.dt_h
        # terminal reconnection bonus: small PCC mismatch at reconnection
        bonus = 0.0
        if self.t == self.reconnect_step:   # the reconnection step
            bonus = max(0.0, 1.0 - abs(self._p_pcc()) / self.dP_ramp)

        r = -(self.w["cost"] * cost + self.w["ramp"] * ramp + self.w["volt"] * volt
              + self.w["freq"] * freq + self.w["plan"] * plan + self.w["deg"] * deg) \
            + self.w["bonus"] * bonus
        terms = dict(cost=cost, ramp=ramp, volt=volt, freq=freq,
                     plan=plan, deg=deg, bonus=bonus)
        return float(r), terms


# --------------------------------------------------------------------------- #
#  Self-test                                                                  #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    env = MicrogridResyncEnv(dt_minutes=30, seed=0, milp_ref_dir="./milp_refs/")
    print("Environment:", env.OBS_DIM, "obs |", env.ACT_DIM, "act |", env.PRIV_DIM, "priv")

    n_tasks, n_ok, n_milp = 5, 0, 0
    for ti in range(n_tasks):
        task = env.sample_task()
        obs = env.reset(task)
        src = env._milp_ref[0]["source"]
        n_milp += int(src == "milp")
        assert obs.shape == (env.OBS_DIM,), f"bad obs shape {obs.shape}"
        ep_r, steps, diverged = 0.0, 0, 0
        soc_b_trace, soc_e_trace = [env.soc_b], [env.soc_e]
        z_first = env._privileged()
        while True:
            a = env.rng.uniform(-1, 1, env.ACT_DIM)
            obs, r, done, info = env.step(a)
            ep_r += r
            steps += 1
            diverged += int(not info["converged"])
            soc_b_trace.append(info["soc_b"]); soc_e_trace.append(info["soc_e"])
            assert obs.shape == (env.OBS_DIM,)
            assert info["privileged"].shape == (env.PRIV_DIM,)
            if done:
                break
        n_ok += int(diverged == 0)
        print(f"  K={task.K:>2}h ref={src:<9} -> H={steps}, return={ep_r:7.2f}, "
              f"SoC_B {soc_b_trace[0]:.2f}->{soc_b_trace[-1]:.2f}, "
              f"SoC_E {soc_e_trace[0]:.2f}->{soc_e_trace[-1]:.2f}, "
              f"z0=[{z_first[0]:.2f},{z_first[1]:.2f},{z_first[2]:.2f}]")

    print(f"\nPower flow converged in all steps for {n_ok}/{n_tasks} episodes.")
    print(f"MILP reference loaded (not fallback) for {n_milp}/{n_tasks} episodes.")
    print("Self-test passed.")
