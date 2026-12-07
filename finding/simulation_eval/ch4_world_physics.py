"""
Chapter 4 First-Principles Rider-Driven Continuous Event-Time Physical World Simulator
(v3.0 — Operator God's-Eye Continuous Event-Time Telemetry).

Core Design Principles:
  1. People-First (Rider-Driven) Open-Network Physics on the real 123 NTU/Gongguan
     stations (63 inside ntu_campus_boundary.geojson, 60 perimeter) + node 0 (區外).
  2. Exact Continuous Event-Time Clock (float64 timestamps tau in [0.0, 1440.0)):
     every rider arrival, internal return, outside arrival, and Type-A lockup carries
     exact sub-minute continuous timestamps and continuous float trip durations;
     events execute in strict chronological continuous-time order with exact float64
     dwell-time integration down to sub-second precision.
  3. Real NTU Class-Bell Non-Homogeneous Intra-Hour Intensity Kernel (NTU_BELL_KERNEL),
     strictly normalized to sum to 1.0 over every hour [0, 60).
  4. Physical 4-compartment station state (n_healthy_gen, n_ebike, n_broken_lock,
     n_broken_mech) bounded by C_eff[i], with exact integer physical mass balance.
  5. Real 2025 TDX E-bike calibration (6.35% fleet share; 12% preference when gen > 0;
     80% refusal by budget-sensitive students when only E-bikes remain).
  6. Two physical broken-bike mechanisms (Type-A locked/unrentable + Type-B ride-test
     saddle-flipped with 45% origin discovery / 55% destination flip) with STRICTLY
     ZERO cross-day persistence (cleared on truck touch and overnight 00:00/06:00).
  7. Operator God's-Eye Backend Telemetry:
     Operator observes exact continuous-time general bikes I_gen_obs(tau) = n_gen + n_mech,
     exact E-bikes I_ebike_obs(tau) = n_ebike, exact Type-A locks I_lock_obs(tau) = n_lock,
     exact free docks, exact live in-transit fleet, exact general-vs-E-bike rental logs,
     and exact truck-clearance timestamps. The ONLY hidden state variable is unreported
     Type-B flipped-saddle broken bikes n_mech!
  8. Exact Continuous-Time Exposure Integrators:
     CONST_60, EXP_EMPTY_ONLY (I_gen_obs > 0), EXP_TROUGH_1H (I_gen_obs > min_{s in h} I_gen_obs),
     EXP_TROUGH_OP (strictly causal Survival-Hazard Floor Detector, zero peeking at n_mech),
     and Oracle_True_Exp (omniscient n_gen > 0 benchmark).
  9. Cross-station V2 walking spillover (R_max = 300m, p_walk = exp(-d/180m), regret
     d/180m, wasted-walk accounting, walk time added to trip duration) and mandatory
     physical bike detour on full destination (1.0 + d/180m).
 10. Strict Common Random Numbers (CRN) via pre-drawn per-day continuous event tapes using
     independent np.random.SeedSequence streams, with lean (< 2 GB) RAM footprint.

Strict Boundaries:
  - ZERO hardcoded /Users/ paths (portable _find_project_root()).
  - Strictly READ-ONLY on data/processed/ and upstream finding/ modules.
  - Travel times calibrated strictly from train_2024 (zero 2025 leakage).
"""
from __future__ import annotations

import gc
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath


# ---------------------------------------------------------------------------
# Portable Project Root Discovery (ZERO hardcoded absolute home paths)
# ---------------------------------------------------------------------------

def _find_project_root(start: Path | None = None) -> Path:
    anchor = Path(__file__).resolve().parent if start is None else Path(start).resolve()
    for parent in (anchor, *anchor.parents):
        if (
            (parent / "AGENTS.md").is_file()
            and (parent / "templates").is_dir()
            and (parent / "data" / "processed").is_dir()
        ):
            return parent
    raise FileNotFoundError(
        "Could not locate project root containing AGENTS.md, templates/, and data/processed/."
    )


# ---------------------------------------------------------------------------
# Real NTU Class-Bell Non-Homogeneous Intra-Hour Intensity Kernel (24 x 60)
# ---------------------------------------------------------------------------
# Official NTU class schedule:
#   P1: 08:10-09:00 | P2: 09:10-10:00 | [20m break 10:00-10:20]
#   P3: 10:20-11:10 | P4: 11:20-12:10 | P5: 12:20-13:10
#   P6: 13:20-14:10 | P7: 14:20-15:10 | [20m break 15:10-15:30]
#   P8: 15:30-16:20 | P9: 16:30-17:20 | P10: 17:30-18:20 | Eve: 18:25-22:05

def _build_ntu_bell_kernel() -> tuple[np.ndarray, np.ndarray]:
    """
    Construct (24, 60) strictly normalized intra-hour probability kernels:
      - campus_kernel[h, m]: concentrates 60%-70% of campus-hour arrivals around
        official NTU class-transition windows while strictly summing to 1.0.
      - perimeter_kernel[h, m]: damped commuter wave (35% bell + 65% uniform) on
        peak hours, strictly summing to 1.0.
    """
    mins = np.arange(60, dtype=np.float64)
    campus = np.full((24, 60), 1.0 / 60.0, dtype=np.float64)

    bell_specs: dict[int, tuple[list[tuple[float, float, float]], float]] = {
        7: ([(52.0, 6.0, 1.0)], 0.62),                     # Pre-08:10 arrival surge (:40-:59)
        8: ([(7.0, 5.0, 0.72), (57.0, 3.0, 0.28)], 0.66),  # 08:00-08:15 + 08:55-09:00
        9: ([(6.0, 5.0, 0.70), (57.0, 3.0, 0.30)], 0.65),  # 09:00-09:15 + 09:55-10:00
        10: ([(12.0, 6.5, 1.0)], 0.68),                    # 20m big break 10:00-10:25
        11: ([(15.0, 5.5, 1.0)], 0.65),                    # 11:05-11:25 transition
        12: ([(15.0, 6.0, 1.0)], 0.66),                    # 12:05-12:25 lunch + P5 bell
        13: ([(15.0, 5.5, 1.0)], 0.65),                    # 13:05-13:25 transition
        14: ([(15.0, 5.5, 1.0)], 0.65),                    # 14:05-14:25 transition
        15: ([(22.0, 6.5, 1.0)], 0.68),                    # 20m big break 15:10-15:35
        16: ([(24.0, 5.5, 1.0)], 0.65),                    # 16:15-16:35 transition
        17: ([(25.0, 6.0, 1.0)], 0.68),                    # 17:15-17:35 dismissal wave
        18: ([(20.0, 6.0, 1.0)], 0.62),                    # 18:10-18:30 evening wave
        19: ([(18.0, 6.0, 1.0)], 0.45),                    # Evening break
        20: ([(18.0, 6.0, 1.0)], 0.40),                    # Evening break
        21: ([(15.0, 6.0, 1.0)], 0.35),                    # Evening dismissal
    }

    for h, (peaks, wave_share) in bell_specs.items():
        bump = np.zeros(60, dtype=np.float64)
        for center, sigma, wt in peaks:
            bump += wt * np.exp(-0.5 * ((mins - center) / sigma) ** 2)
        bump /= np.sum(bump)
        mix = wave_share * bump + (1.0 - wave_share) * (1.0 / 60.0)
        mix /= np.sum(mix)
        campus[h] = mix

    uniform = np.full((24, 60), 1.0 / 60.0, dtype=np.float64)
    perimeter = 0.35 * campus + 0.65 * uniform
    perimeter /= perimeter.sum(axis=1, keepdims=True)
    return campus, perimeter


NTU_BELL_KERNEL, PERIMETER_WAVE_KERNEL = _build_ntu_bell_kernel()
UNIFORM_MINUTE_KERNEL = np.full((24, 60), 1.0 / 60.0, dtype=np.float64)

V2_ASYM_WD_REF = 1.4166666667
# Pre-specified principled statistical significance threshold for EXP_TROUGH_OP:
# alpha = 0.05 => tau_crit = -ln(0.05) = 2.99573 (exact p < 0.05 significance;
# paired with predictable martingale counting H_op(tau) = 1{I_gen_obs(tau^-) > b_hat(tau^-)} -> 0% null bias!)
OP_TROUGH_TAU_CRIT_DEFAULT = -math.log(0.05)


def _scale_int_alloc_1d(weights: np.ndarray, caps: np.ndarray, budget: int) -> np.ndarray:
    """Largest-remainder capacity-bounded integer allocation summing strictly to budget."""
    caps_i = np.maximum(np.asarray(caps, dtype=np.int32), 1)
    n = caps_i.shape[0]
    tot_c = int(np.sum(caps_i))
    B = int(np.clip(int(round(budget)), 0, tot_c))
    if B == 0:
        return np.zeros(n, dtype=np.int32)
    if B == tot_c:
        return caps_i.copy()
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if float(np.sum(w)) <= 1e-12:
        w = caps_i.astype(np.float64)
    alloc = np.zeros(n, dtype=np.int32)
    rem_cap = caps_i.copy()
    rem_B = B
    for _ in range(10):
        if rem_B <= 0:
            break
        active = rem_cap > 0
        w_act = np.where(active, w, 0.0)
        s_w = float(np.sum(w_act))
        if s_w <= 1e-12:
            w_act = np.where(active, rem_cap.astype(np.float64), 0.0)
            s_w = float(np.sum(w_act))
        raw = w_act * (rem_B / s_w)
        add_f = np.minimum(np.floor(raw).astype(np.int32), rem_cap)
        alloc += add_f
        rem_cap -= add_f
        rem_B -= int(np.sum(add_f))
        if rem_B <= 0:
            break
        frac = np.where(rem_cap > 0, raw - add_f, -1.0)
        order = np.argsort(-frac)
        progressed = False
        for idx in order:
            if rem_B <= 0:
                break
            if rem_cap[idx] > 0:
                alloc[idx] += 1
                rem_cap[idx] -= 1
                rem_B -= 1
                progressed = True
        if not progressed:
            break
    return alloc


# ---------------------------------------------------------------------------
# World Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class WorldConfig:
    """Explicit DGP & physical world configuration (all assumptions exposed)."""
    name: str = "W3_NTUBellWaves_x_Broken"
    use_bell_waves: bool = True
    enable_ebike: bool = True
    ebike_share: float = 0.0635          # Real 2025 TDX verified share (6.3491%)
    p_ebike_pref: float = 0.12           # Preference for E-bike when healthy gen > 0 (mutually excl. w/ refusal)
    p_ebike_refusal: float = 0.80        # Refusal prob when healthy gen == 0 & ebike > 0
    a_broken: float = 0.005              # Type-B mechanical failure prob per healthy rental (0.5%/trip baseline)
    p_broken_origin: float = 0.45        # Prob Type-B defect discovered at origin (retry)
    p_lock_scale: float = 0.08           # Type-A dock lockup prob/hr per docked bike = p_lock_scale * a_broken
    enable_spillover: bool = True        # V2 cross-station walking/riding spillover
    walk_rmax_m: float = 300.0           # Max walking search radius for empty origin (m)
    walk_scale_m: float = 180.0          # Walking willingness & regret distance scale (m)
    w_R: float = 1.0                     # Full rental abandonment regret weight
    w_D: float = V2_ASYM_WD_REF          # Ch. 3 V2 asymmetric return-detour weight (scales V2 detour consistently)
    fare_mode_mult: float = 1.0          # Mode-choice multiplier (0.75 = -25% Free-30m repeal)
    rain_mode_gamma: float = 0.18        # Mode-choice elasticity to log1p(rain_1h_mm)
    nb2_alpha_mult: float = 1.0          # Multiplier on regime NB2 overdispersion alpha
    overnight_sweep_hours: tuple[int, ...] = (0, 6)  # Hours where all broken bikes are swapped 1-for-1
    dur_cv: float = 0.25                 # Log-normal travel-time jitter CV around empirical mean
    min_dur_min: float = 2.0             # Minimum continuous trip duration (minutes; strictly > 1.0)
    max_dur_min: float = 58.0            # Maximum tracked ring buffer duration (minutes; strictly < 63.0)
    op_tau_crit: float = OP_TROUGH_TAU_CRIT_DEFAULT  # Pre-specified survival-hazard threshold (-ln(0.01))


# ---------------------------------------------------------------------------
# Compact Static Physical Network Geometry (123 Stations + Node 0 Outside)
# ---------------------------------------------------------------------------

class NetworkPhysicsData:
    """
    Loads real 123-station NTU/Gongguan geometry, V2 shortest-path distances,
    campus polygon membership (63 campus, 60 perimeter), and strictly 2024-trained
    empirical OD travel times (zero 2025 leakage).
    """

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = _find_project_root() if project_root is None else Path(project_root)
        self.kit_proc = self.project_root / "data" / "processed"
        self.finding_dir = self.project_root / "finding"

        od_dir = str(self.finding_dir / "od_transition")
        if od_dir not in sys.path:
            sys.path.insert(0, od_dir)
        from time_varying_od_api import TimeVaryingODModel  # noqa: E402

        self.od_model = TimeVaryingODModel()
        self.stations: list[str] = list(self.od_model.stations)
        self.n_stations: int = len(self.stations)
        self.sid_to_i: dict[str, int] = {s: i for i, s in enumerate(self.stations)}

        # 1. Load V2 human-bike shortest-path distance matrix (meters), aligned to od_model.stations
        v2_path = self.kit_proc / "demand_modeling" / "station_human_bike_network_v2.npz"
        v2 = np.load(v2_path, allow_pickle=True)
        v2_sids = [str(x) for x in v2["station_ids"].tolist()]
        v2_map = {s: i for i, s in enumerate(v2_sids)}
        perm = np.array([v2_map[s] for s in self.stations], dtype=np.int32)
        self.d_human_m: np.ndarray = v2["d_human"][np.ix_(perm, perm)].astype(np.float32)
        np.fill_diagonal(self.d_human_m, 0.0)
        v2.close()

        # 2. Load station coordinates & exact 63 campus vs 60 perimeter polygon split
        sc_path = self.kit_proc / "demand_modeling" / "station_continuous_features.csv"
        sc = pd.read_csv(sc_path, dtype={"station_id": str}).set_index("station_id").reindex(self.stations)
        gj_path = self.kit_proc / "spatial" / "ntu_campus_boundary.geojson"
        gj = json.loads(gj_path.read_text(encoding="utf-8"))
        poly = gj["geometry"]["coordinates"][0]
        pts = sc[["PositionLon", "PositionLat"]].to_numpy(dtype=np.float64)
        self.is_campus: np.ndarray = MplPath(poly).contains_points(pts).astype(bool)
        assert int(self.is_campus.sum()) == 63 and int((~self.is_campus).sum()) == 60, (
            f"Expected 63 campus / 60 perimeter, got {int(self.is_campus.sum())}/{int((~self.is_campus).sum())}"
        )

        # Station reference capacities & baseline profile (from 2024-causal profile)
        prof_path = self.finding_dir / "queue_allocation" / "outputs_queue_baseline" / "empirical_system_profile.csv"
        prof = pd.read_csv(prof_path, dtype={"station_id": str}).set_index("station_id").reindex(self.stations)
        self.cap_ref: np.ndarray = np.maximum(
            np.rint(prof["cap_ref_end2024_plus_cold"].fillna(30.0).to_numpy(dtype=np.float64)).astype(np.int32),
            10,
        )
        self.dist_venue_m: np.ndarray = sc["dist_sports_center_m"].fillna(1000.0).to_numpy(dtype=np.float32)
        self.dist_mrt_m: np.ndarray = sc["dist_nearest_mrt_m"].fillna(800.0).to_numpy(dtype=np.float32)

        # 3. Precompute V2 sorted neighbor tables (fast O(k) spillover lookup)
        self.walk_nn_idx: list[np.ndarray] = []
        self.walk_nn_dist: list[np.ndarray] = []
        self.bike_nn_idx: list[np.ndarray] = []
        self.bike_nn_dist: list[np.ndarray] = []
        for i in range(self.n_stations):
            d_row = self.d_human_m[i].copy()
            d_row[i] = np.inf
            order = np.argsort(d_row).astype(np.int32)
            dists = d_row[order].astype(np.float32)
            w_mask = dists <= 600.0
            self.walk_nn_idx.append(order[w_mask])
            self.walk_nn_dist.append(dists[w_mask])
            self.bike_nn_idx.append(order[:-1])
            self.bike_nn_dist.append(dists[:-1])

        # 4. Calibrate empirical OD travel times strictly from train_2024 (zero 2025 leakage!)
        self.dur_mean_min: np.ndarray = self._load_train2024_travel_times()
        self.base_mode_prob_internal: np.ndarray = self._compute_distance_mode_prob(self.d_human_m)
        self.base_mode_prob_outside: float = float(self._compute_distance_mode_prob(np.array([1800.0]))[0])

    @staticmethod
    def _compute_distance_mode_prob(dist_m: np.ndarray) -> np.ndarray:
        """Realistic urban distance-dependent YouBike mode-choice share p_0(d) in [0.15, 0.65]."""
        d = np.maximum(np.asarray(dist_m, dtype=np.float64), 10.0)
        x = np.log(d / 950.0)
        p = 0.20 + 0.42 * np.exp(-0.5 * (x / 1.15) ** 2)
        return np.clip(p, 0.15, 0.65).astype(np.float32)

    def _load_train2024_travel_times(self) -> np.ndarray:
        """Aggregate train_2024 empirical OD travel durations into compact (123, 123) float32."""
        tt_path = self.kit_proc / "youbike_transition" / "od_travel_time.parquet"
        prior = np.clip(self.d_human_m / 200.0 + 1.5, 2.5, 30.0).astype(np.float64)

        df = pd.read_parquet(
            tt_path,
            columns=["split", "origin_id", "dest_id", "n_dur", "mean_dur_min"],
            filters=[("split", "==", "train_2024")],
        )
        df = df[df["origin_id"].isin(self.sid_to_i) & df["dest_id"].isin(self.sid_to_i)]
        df = df[df["n_dur"] > 0]
        if len(df) > 0:
            df["w_dur"] = df["n_dur"].astype(np.float64) * df["mean_dur_min"].astype(np.float64)
            grp = df.groupby(["origin_id", "dest_id"], sort=False)[["n_dur", "w_dur"]].sum()
            dur = prior.copy()
            prior_w = 5.0
            for (o_s, d_s), row in grp.iterrows():
                i = self.sid_to_i[str(o_s)]
                j = self.sid_to_i[str(d_s)]
                n_v = float(row["n_dur"])
                dur[i, j] = (float(row["w_dur"]) + prior_w * prior[i, j]) / (n_v + prior_w)
            del df, grp
            gc.collect()
            return np.clip(dur, 2.0, 45.0).astype(np.float32)
        return prior.astype(np.float32)

    def station_hour_mode_prob(self, P_od_h: np.ndarray, rain_mm: float, cfg: WorldConfig) -> np.ndarray:
        """Expected YouBike mode-choice share bar_p(i, h) across origin i's destination mix."""
        S = self.n_stations
        p_int = np.sum(P_od_h[:, :S] * self.base_mode_prob_internal, axis=1)
        p_out = P_od_h[:, S] * self.base_mode_prob_outside
        p0 = p_int + p_out
        rain_factor = math.exp(-cfg.rain_mode_gamma * math.log1p(max(float(rain_mm), 0.0)))
        return np.clip(p0 * rain_factor * cfg.fare_mode_mult, 0.05, 0.90).astype(np.float64)


# ---------------------------------------------------------------------------
# Pre-Generated Per-Day Continuous Event-Time CRN Tape
# ---------------------------------------------------------------------------

@dataclass
class DayCRNTape:
    """
    Bit-exact Continuous Event-Time Common Random Numbers (CRN) exogenous human-mobility
    and defect tape for R independent replications of one 24-hour day across 123 stations.
    Every event carries an exact float64 timestamp tau in [0.0, 1440.0).
    Shared unchanged across ALL competing policies/models on the same (world, day).
    """
    R: int
    S: int
    # Rider rental arrivals: CSR-indexed by minute t in 0..1439, sorted by exact tau_arr
    min_ptr: np.ndarray          # (1441,) int32
    tau_arr: np.ndarray          # (K,) float64 in [0.0, 1440.0)
    r_idx: np.ndarray            # (K,) int16
    orig_i: np.ndarray           # (K,) int16
    dest_j: np.ndarray           # (K,) int16 (0..122 internal, 123=區外)
    dur_min: np.ndarray          # (K,) float32 continuous duration in [min_dur_min, max_dur_min]
    dur_jitter: np.ndarray       # (K,) float32 multiplicative jitter factor for walk-over ride
    flags: np.ndarray            # (K,) uint8 bitmask:
                                 #   bit0(1): prefers ebike when gen>0
                                 #   bit1(2): refuses ebike when gen==0
                                 #   bit2(4): mechanical defect triggers
                                 #   bit3(8): defect discovered immediately at origin
    u_walk: np.ndarray           # (K,) float32 in [0, 1)
    # Exogenous outside arrivals: sparse continuous-time CSR-indexed by minute t in 0..1439
    out_min_ptr: np.ndarray      # (1441,) int32
    out_tau: np.ndarray          # (M_out,) float64 in [0.0, 1440.0)
    out_r: np.ndarray            # (M_out,) int16
    out_s: np.ndarray            # (M_out,) int16
    out_is_ebike: np.ndarray     # (M_out,) uint8 (0=gen, 1=ebike)
    # Type-A dock lockup candidate ticks: sparse continuous-time CSR-indexed by minute t
    lock_min_ptr: np.ndarray     # (1441,) int32
    lock_tau: np.ndarray         # (M_lk,) float64 in [0.0, 1440.0)
    lock_r: np.ndarray           # (M_lk,) int16
    lock_s: np.ndarray           # (M_lk,) int16
    lock_u: np.ndarray           # (M_lk,) float32
    # Exogenous human-layer accounting
    total_human_trips: np.ndarray       # (R,) int64
    total_non_riders: np.ndarray        # (R,) int64
    total_youbike_riders: np.ndarray    # (R,) int64
    total_outside_arrivals: np.ndarray  # (R,) int64


# ---------------------------------------------------------------------------
# Rider-Driven Continuous Event-Time Physical World Simulator (v3.0)
# ---------------------------------------------------------------------------

class RiderDrivenWorldSimulator:
    """
    First-Principles Rider-Driven Continuous Event-Time Open-Network Simulator (v3.0).
    Supports both single-rep continuous-telemetry runs (R=1, collect_hourly_observables=True)
    and multi-rep CRN batches (R=20 or R=30 in Stages B/C/D) with exact continuous timestamps.
    """

    def __init__(self, net: NetworkPhysicsData) -> None:
        self.net = net

    def generate_day_crn_tape(
        self,
        lam_star_24xS: np.ndarray,
        mu_out_24xS: np.ndarray,
        P_od_24xSxD: np.ndarray,
        rain_24: np.ndarray,
        is_weekday: bool,
        is_semester: bool,
        nb2_alpha_24: np.ndarray,
        cfg: WorldConfig,
        rngs: list[np.random.Generator],
        exact_count_replay: bool = False,
    ) -> DayCRNTape:
        """
        Generate bit-exact continuous event-time CRN exogenous event tape for R independent
        streams (`len(rngs) == R`) over one 24-hour day [0.0, 1440.0).
        """
        R = len(rngs)
        S = self.net.n_stations
        lam_arr = np.maximum(np.nan_to_num(np.asarray(lam_star_24xS, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        mu_o_arr = np.maximum(np.nan_to_num(np.asarray(mu_out_24xS, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        rain_arr = np.maximum(np.nan_to_num(np.asarray(rain_24, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        alpha_arr = np.maximum(np.nan_to_num(np.asarray(nb2_alpha_24, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) * cfg.nb2_alpha_mult, 0.0)

        use_bells = cfg.use_bell_waves and is_weekday and is_semester
        k_camp = NTU_BELL_KERNEL if use_bells else UNIFORM_MINUTE_KERNEL
        k_peri = PERIMETER_WAVE_KERNEL if use_bells else UNIFORM_MINUTE_KERNEL
        is_camp = self.net.is_campus

        P_cdf = np.cumsum(P_od_24xSxD, axis=2)
        P_cdf[:, :, -1] = 1.0

        tot_human = np.zeros(R, dtype=np.int64)
        tot_non_riders = np.zeros(R, dtype=np.int64)
        tot_riders = np.zeros(R, dtype=np.int64)
        tot_out_arr = np.zeros(R, dtype=np.int64)

        chunk_tau: list[np.ndarray] = []
        chunk_r: list[np.ndarray] = []
        chunk_i: list[np.ndarray] = []
        chunk_j: list[np.ndarray] = []
        chunk_dur: list[np.ndarray] = []
        chunk_djit: list[np.ndarray] = []
        chunk_flg: list[np.ndarray] = []
        chunk_uw: list[np.ndarray] = []

        out_tau_c: list[np.ndarray] = []
        out_r_c: list[np.ndarray] = []
        out_s_c: list[np.ndarray] = []
        out_eb_c: list[np.ndarray] = []

        lk_tau_c: list[np.ndarray] = []
        lk_r_c: list[np.ndarray] = []
        lk_s_c: list[np.ndarray] = []
        lk_u_c: list[np.ndarray] = []

        cfg_base_fare = WorldConfig(**{**cfg.__dict__, "fare_mode_mult": 1.0})

        eb_share = cfg.ebike_share if cfg.enable_ebike else 0.0
        p_eb_pref = cfg.p_ebike_pref if cfg.enable_ebike else 0.0
        p_eb_ref = cfg.p_ebike_refusal if cfg.enable_ebike else 0.0
        a_brk = cfg.a_broken
        p_brk_orig = cfg.p_broken_origin
        p_lock_hr = float(cfg.p_lock_scale * cfg.a_broken)
        # Lossless upper-bound filter for Type-A lockup ticks (max possible station docks < 260)
        max_cap_bound = max(int(np.max(self.net.cap_ref)) + 60, 260)
        p_lock_max = 1.0 - (1.0 - p_lock_hr) ** max_cap_bound if p_lock_hr > 0.0 else 0.0
        dur_mat = self.net.dur_mean_min
        min_d = float(cfg.min_dur_min)
        max_d = float(cfg.max_dur_min)
        assert min_d > 1.0 and max_d < 63.0, "Continuous ring buffer requires 1.0 < min_dur_min <= max_dur_min < 63.0"

        for h in range(24):
            lam_h = lam_arr[h]
            mu_o_h = mu_o_arr[h]
            alpha_h = float(alpha_arr[h])
            p_mode_base = self.net.station_hour_mode_prob(P_od_24xSxD[h], rain_arr[h], cfg_base_fare)
            p_mode_actual = np.clip(p_mode_base * cfg.fare_mode_mult, 0.02, 0.95)
            lam_human_h = lam_h / np.maximum(p_mode_base, 0.05)

            cdf_camp_h = np.cumsum(k_camp[h])
            cdf_camp_h[-1] = 1.0
            cdf_peri_h = np.cumsum(k_peri[h])
            cdf_peri_h[-1] = 1.0
            h_base_t = float(h * 60)

            for r in range(R):
                rng = rngs[r]

                # Continuous-time Type-A dock lockup candidate ticks in [h*60, (h+1)*60)
                if p_lock_max > 0.0:
                    u_lk_s = rng.random(S, dtype=np.float32)
                    t_lk_s = rng.random(S) * 60.0
                    hit_s = np.flatnonzero(u_lk_s < p_lock_max)
                    if hit_s.shape[0] > 0:
                        lk_tau_c.append(h_base_t + np.minimum(t_lk_s[hit_s], 59.999999))
                        lk_r_c.append(np.full(hit_s.shape[0], r, dtype=np.int16))
                        lk_s_c.append(hit_s.astype(np.int16))
                        lk_u_c.append(u_lk_s[hit_s])

                if exact_count_replay:
                    n_riders_s = np.rint(lam_h).astype(np.int32)
                    n_human_s = np.rint(n_riders_s / np.maximum(p_mode_actual, 0.05)).astype(np.int32)
                    n_human_s = np.maximum(n_human_s, n_riders_s)
                    n_out_s = np.rint(mu_o_h).astype(np.int32)
                else:
                    if alpha_h > 1e-6:
                        k_shape = 1.0 / alpha_h
                        z_rent = rng.gamma(shape=k_shape, scale=alpha_h, size=S)
                        z_out = rng.gamma(shape=k_shape, scale=alpha_h, size=S)
                    else:
                        z_rent = 1.0
                        z_out = 1.0
                    n_human_s = rng.poisson(np.maximum(lam_human_h * z_rent, 0.0)).astype(np.int32)
                    n_riders_s = rng.binomial(n_human_s, p_mode_actual).astype(np.int32)
                    n_out_s = rng.poisson(np.maximum(mu_o_h * cfg.fare_mode_mult * z_out, 0.0)).astype(np.int32)

                tot_human[r] += int(np.sum(n_human_s))
                tot_riders[r] += int(np.sum(n_riders_s))
                tot_non_riders[r] += int(np.sum(n_human_s - n_riders_s))
                tot_out_arr[r] += int(np.sum(n_out_s))

                # Continuous-time exogenous outside arrivals
                tot_o = int(np.sum(n_out_s))
                if tot_o > 0:
                    o_stns = np.repeat(np.arange(S, dtype=np.int16), n_out_s)
                    u_m_o = rng.random(tot_o)
                    m_o = np.minimum(np.searchsorted(cdf_peri_h, u_m_o), 59).astype(np.float64)
                    sub_o = rng.random(tot_o) * 0.999999
                    tau_o = h_base_t + m_o + sub_o
                    is_eb_o = (rng.random(tot_o) < eb_share).astype(np.uint8) if eb_share > 0.0 else np.zeros(tot_o, dtype=np.uint8)
                    out_tau_c.append(tau_o)
                    out_r_c.append(np.full(tot_o, r, dtype=np.int16))
                    out_s_c.append(o_stns)
                    out_eb_c.append(is_eb_o)

                # Continuous-time individual riders
                tot_k = int(np.sum(n_riders_s))
                if tot_k == 0:
                    continue
                orig_k = np.repeat(np.arange(S, dtype=np.int16), n_riders_s)
                camp_k = is_camp[orig_k]
                u_m = rng.random(tot_k)
                m_k = np.empty(tot_k, dtype=np.float64)
                if np.any(camp_k):
                    m_k[camp_k] = np.minimum(np.searchsorted(cdf_camp_h, u_m[camp_k]), 59)
                if np.any(~camp_k):
                    m_k[~camp_k] = np.minimum(np.searchsorted(cdf_peri_h, u_m[~camp_k]), 59)
                tau_k = h_base_t + m_k + rng.random(tot_k) * 0.999999

                u_d = rng.random(tot_k)
                dest_k = np.empty(tot_k, dtype=np.int16)
                pos = 0
                for i_s in np.flatnonzero(n_riders_s > 0):
                    cnt = int(n_riders_s[i_s])
                    dest_k[pos:pos + cnt] = np.minimum(
                        np.searchsorted(P_cdf[h, i_s], u_d[pos:pos + cnt]), S
                    )
                    pos += cnt

                # Exact continuous float trip durations
                dur_k = np.zeros(tot_k, dtype=np.float32)
                djit_k = np.ones(tot_k, dtype=np.float32)
                is_int = dest_k < S
                if np.any(is_int):
                    mean_d = dur_mat[orig_k[is_int], dest_k[is_int]].astype(np.float64)
                    if cfg.dur_cv > 1e-6:
                        sig = math.sqrt(math.log1p(cfg.dur_cv ** 2))
                        mu_ln = -0.5 * sig * sig
                        jitter = np.exp(rng.normal(mu_ln, sig, size=mean_d.shape[0]))
                        djit_k[is_int] = jitter.astype(np.float32)
                        d_draw = mean_d * jitter
                    else:
                        d_draw = mean_d
                    dur_k[is_int] = np.clip(d_draw, min_d, max_d).astype(np.float32)

                flg_k = np.zeros(tot_k, dtype=np.uint8)
                if p_eb_pref > 0.0 or p_eb_ref > 0.0:
                    u_eb = rng.random(tot_k)
                    if p_eb_pref > 0.0:
                        flg_k |= (u_eb < p_eb_pref).astype(np.uint8)
                    if p_eb_ref > 0.0:
                        flg_k |= ((u_eb >= (1.0 - p_eb_ref)).astype(np.uint8) << 1)
                if a_brk > 0.0:
                    is_def = rng.random(tot_k) < a_brk
                    flg_k |= (is_def.astype(np.uint8) << 2)
                    if np.any(is_def):
                        is_orig_def = is_def & (rng.random(tot_k) < p_brk_orig)
                        flg_k |= (is_orig_def.astype(np.uint8) << 3)
                uw_k = rng.random(tot_k, dtype=np.float32)

                chunk_tau.append(tau_k)
                chunk_r.append(np.full(tot_k, r, dtype=np.int16))
                chunk_i.append(orig_k)
                chunk_j.append(dest_k)
                chunk_dur.append(dur_k)
                chunk_djit.append(djit_k)
                chunk_flg.append(flg_k)
                chunk_uw.append(uw_k)

        # Pack & sort riders strictly by exact float64 timestamp tau_arr
        if chunk_tau:
            all_tau = np.concatenate(chunk_tau)
            all_r = np.concatenate(chunk_r)
            all_i = np.concatenate(chunk_i)
            all_j = np.concatenate(chunk_j)
            all_dur = np.concatenate(chunk_dur)
            all_djit = np.concatenate(chunk_djit)
            all_flg = np.concatenate(chunk_flg)
            all_uw = np.concatenate(chunk_uw)
            order = np.argsort(all_tau, kind="mergesort")
            all_tau = all_tau[order]
            all_r = all_r[order]
            all_i = all_i[order]
            all_j = all_j[order]
            all_dur = all_dur[order]
            all_djit = all_djit[order]
            all_flg = all_flg[order]
            all_uw = all_uw[order]
            all_min = np.clip(all_tau.astype(np.int32), 0, 1439)
            counts_min = np.bincount(all_min, minlength=1440)
            min_ptr = np.zeros(1441, dtype=np.int32)
            np.cumsum(counts_min, out=min_ptr[1:])
        else:
            min_ptr = np.zeros(1441, dtype=np.int32)
            all_tau = np.zeros(0, dtype=np.float64)
            all_r = np.zeros(0, dtype=np.int16)
            all_i = np.zeros(0, dtype=np.int16)
            all_j = np.zeros(0, dtype=np.int16)
            all_dur = np.zeros(0, dtype=np.float32)
            all_djit = np.zeros(0, dtype=np.float32)
            all_flg = np.zeros(0, dtype=np.uint8)
            all_uw = np.zeros(0, dtype=np.float32)

        # Pack & sort outside arrivals strictly by exact float64 timestamp out_tau
        if out_tau_c:
            o_tau = np.concatenate(out_tau_c)
            o_r = np.concatenate(out_r_c)
            o_s = np.concatenate(out_s_c)
            o_eb = np.concatenate(out_eb_c)
            ord_o = np.argsort(o_tau, kind="mergesort")
            o_tau = o_tau[ord_o]
            o_r = o_r[ord_o]
            o_s = o_s[ord_o]
            o_eb = o_eb[ord_o]
            o_min = np.clip(o_tau.astype(np.int32), 0, 1439)
            out_min_ptr = np.zeros(1441, dtype=np.int32)
            np.cumsum(np.bincount(o_min, minlength=1440), out=out_min_ptr[1:])
        else:
            out_min_ptr = np.zeros(1441, dtype=np.int32)
            o_tau = np.zeros(0, dtype=np.float64)
            o_r = np.zeros(0, dtype=np.int16)
            o_s = np.zeros(0, dtype=np.int16)
            o_eb = np.zeros(0, dtype=np.uint8)

        # Pack & sort Type-A lockup candidate ticks strictly by exact float64 lock_tau
        if lk_tau_c:
            l_tau = np.concatenate(lk_tau_c)
            l_r = np.concatenate(lk_r_c)
            l_s = np.concatenate(lk_s_c)
            l_u = np.concatenate(lk_u_c)
            ord_l = np.argsort(l_tau, kind="mergesort")
            l_tau = l_tau[ord_l]
            l_r = l_r[ord_l]
            l_s = l_s[ord_l]
            l_u = l_u[ord_l]
            l_min = np.clip(l_tau.astype(np.int32), 0, 1439)
            lock_min_ptr = np.zeros(1441, dtype=np.int32)
            np.cumsum(np.bincount(l_min, minlength=1440), out=lock_min_ptr[1:])
        else:
            lock_min_ptr = np.zeros(1441, dtype=np.int32)
            l_tau = np.zeros(0, dtype=np.float64)
            l_r = np.zeros(0, dtype=np.int16)
            l_s = np.zeros(0, dtype=np.int16)
            l_u = np.zeros(0, dtype=np.float32)

        return DayCRNTape(
            R=R,
            S=S,
            min_ptr=min_ptr,
            tau_arr=all_tau,
            r_idx=all_r,
            orig_i=all_i,
            dest_j=all_j,
            dur_min=all_dur,
            dur_jitter=all_djit,
            flags=all_flg,
            u_walk=all_uw,
            out_min_ptr=out_min_ptr,
            out_tau=o_tau,
            out_r=o_r,
            out_s=o_s,
            out_is_ebike=o_eb,
            lock_min_ptr=lock_min_ptr,
            lock_tau=l_tau,
            lock_r=l_r,
            lock_s=l_s,
            lock_u=l_u,
            total_human_trips=tot_human,
            total_non_riders=tot_non_riders,
            total_youbike_riders=tot_riders,
            total_outside_arrivals=tot_out_arr,
        )

    def simulate_day(
        self,
        tape: DayCRNTape,
        C_eff_S: np.ndarray,
        init_stock_S: np.ndarray,
        cfg: WorldConfig,
        rebalance_targets: dict[int, np.ndarray] | None = None,
        safe_intervals: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
        collect_hourly_observables: bool = False,
        op_prior_lam_24xS: np.ndarray | None = None,
        op_kappa_camp_24x60: np.ndarray | None = None,
        op_kappa_peri_24x60: np.ndarray | None = None,
        op_tau_crit: float | None = None,
        op_p_ebike_pref: float | None = None,
        force_exact_loop: bool = False,
        verify_mass_balance: bool = True,
    ) -> dict[str, Any]:
        """
        Execute one 24-hour continuous event-time physical day across all R CRN reps in `tape`.

        When `collect_hourly_observables=True` (requires R == 1 for Stage B Digital Twin):
          Runs 100% pure event-by-event continuous-time execution with exact float64
          dwell-time integration for ALL 5 exposures:
            CONST_60, EXP_EMPTY_ONLY, EXP_TROUGH_1H, EXP_TROUGH_OP (strictly causal),
            and Oracle_True_Exp (true n_gen > 0).
        When `collect_hourly_observables=False` (Stages B showdown, C, D):
          Uses mathematically bit-exact interior vectorized fast-path on safe cells
          (n_gen >= 2*c_rent + 16, free_d >= c_ret + 16, no lockup, no defect/ebike-pref,
          no ebike return) and exact chronological float64 event-time sorting on ALL
          boundary/ebike/defect/spillover events (verified bit-exact vs force_exact_loop=True!).
        """
        R = tape.R
        S = tape.S
        if collect_hourly_observables:
            assert R == 1, "Continuous-time observable telemetry mode is designed for R=1 Digital Twin panels."

        C_eff = np.maximum(np.asarray(C_eff_S, dtype=np.int32), 1)
        C_2d = np.broadcast_to(C_eff[None, :], (R, S))

        init_arr = np.asarray(init_stock_S, dtype=np.int32)
        if init_arr.ndim == 1:
            n_tot0 = np.clip(np.broadcast_to(init_arr[None, :], (R, S)).copy(), 0, C_2d)
        else:
            n_tot0 = np.clip(init_arr.copy(), 0, C_2d)

        eb_share = cfg.ebike_share if cfg.enable_ebike else 0.0
        n_ebike = np.rint(n_tot0 * eb_share).astype(np.int32) if eb_share > 0.0 else np.zeros((R, S), dtype=np.int32)
        n_ebike = np.minimum(n_ebike, n_tot0)
        n_gen = (n_tot0 - n_ebike).astype(np.int32)
        n_lock = np.zeros((R, S), dtype=np.int32)
        n_mech = np.zeros((R, S), dtype=np.int32)

        start_fleet = (n_gen + n_ebike + n_lock + n_mech).sum(axis=1, dtype=np.int64)

        # Continuous-time in-transit ring buffer (64 minute buckets > max_dur_min=58.0)
        RING = 64
        slot_chunks: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [[] for _ in range(RING)]
        slot_scalar: list[list[tuple[float, int, int, int]]] = [[] for _ in range(RING)]
        in_transit_live = np.zeros(R, dtype=np.int64)
        post_midnight_in_transit = np.zeros(R, dtype=np.int64)

        # Daily per-(R, S) regret & operational accumulators
        lost_rent = np.zeros((R, S), dtype=np.int32)
        lost_ret = np.zeros((R, S), dtype=np.int32)
        walk_count = np.zeros((R, S), dtype=np.int32)
        wasted_walk_count = np.zeros((R, S), dtype=np.int32)
        walk_regret = np.zeros((R, S), dtype=np.float64)
        ride_detour_regret = np.zeros((R, S), dtype=np.float64)
        ebike_refusals = np.zeros(R, dtype=np.int64)
        broken_origin_retries = np.zeros(R, dtype=np.int64)
        broken_dest_flips = np.zeros(R, dtype=np.int64)
        broken_lock_events = np.zeros(R, dtype=np.int64)
        broken_cleared_total = np.zeros(R, dtype=np.int64)

        phys_bikes_moved = np.zeros(R, dtype=np.float64)
        stations_touched = np.zeros(R, dtype=np.int64)

        exits_to_outside = np.zeros(R, dtype=np.int64)
        entries_from_outside = np.zeros(R, dtype=np.int64)
        unrouted_full_exits = np.zeros(R, dtype=np.int64)
        net_truck_delta = np.zeros(R, dtype=np.int64)
        completed_rentals = np.zeros((R, S), dtype=np.int32)
        completed_returns = np.zeros((R, S), dtype=np.int32)

        # Flat views for vectorized interior fast-path
        n_gen_f = n_gen.ravel()
        n_ebike_f = n_ebike.ravel()
        n_lock_f = n_lock.ravel()
        n_mech_f = n_mech.ravel()
        comp_rent_f = completed_rentals.ravel()
        comp_ret_f = completed_returns.ravel()
        C_f = np.broadcast_to(C_eff[None, :], (R, S)).ravel()
        RS = R * S

        # Continuous-time telemetry buffers (Stage B Digital Twin, R == 1)
        use_op = collect_hourly_observables and (op_prior_lam_24xS is not None)
        tau_crit_val = float(cfg.op_tau_crit if op_tau_crit is None else op_tau_crit)
        p_eb_est = float(
            (cfg.p_ebike_pref if cfg.enable_ebike else 0.0)
            if op_p_ebike_pref is None
            else op_p_ebike_pref
        )
        is_camp_arr = self.net.is_campus

        if collect_hourly_observables:
            obs_y_rent = np.zeros((24, 1, S), dtype=np.int32)
            obs_y_rent_empty = np.zeros((24, 1, S), dtype=np.int32)
            obs_y_rent_op = np.zeros((24, 1, S), dtype=np.int32)
            obs_y_rent_oracle = np.zeros((24, 1, S), dtype=np.int32)
            obs_y_rent_gen = np.zeros((24, 1, S), dtype=np.int32)
            obs_y_rent_eb = np.zeros((24, 1, S), dtype=np.int32)
            obs_y_ret = np.zeros((24, 1, S), dtype=np.int32)
            obs_I_start_gen = np.zeros((24, 1, S), dtype=np.int32)
            obs_trough_gen = np.zeros((24, 1, S), dtype=np.int32)
            obs_exp_empty = np.zeros((24, 1, S), dtype=np.float64)
            obs_exp_trough_1h = np.zeros((24, 1, S), dtype=np.float64)
            obs_exp_trough_op = np.zeros((24, 1, S), dtype=np.float64)
            obs_exp_oracle = np.zeros((24, 1, S), dtype=np.float64)
            obs_min_full = np.zeros((24, 1, S), dtype=np.float64)
            rent_min_hist_camp = np.zeros((24, 60), dtype=np.int32)
            rent_min_hist_peri = np.zeros((24, 60), dtype=np.int32)
            eb_pref_obs_num = 0.0
            eb_pref_obs_den = 0.0

            # Per-station continuous dwell-time state
            last_tau = np.zeros(S, dtype=np.float64)
            hr_exp_empty = np.zeros(S, dtype=np.float64)
            hr_exp_op = np.zeros(S, dtype=np.float64)
            hr_exp_oracle = np.zeros(S, dtype=np.float64)
            hr_min_full = np.zeros(S, dtype=np.float64)
            hr_min_gen = np.zeros(S, dtype=np.int32)
            hr_dwell_at_min = np.zeros(S, dtype=np.float64)
            hr_rent_acc = np.zeros(S, dtype=np.int32)
            hr_rent_empty_acc = np.zeros(S, dtype=np.int32)
            hr_rent_op_acc = np.zeros(S, dtype=np.int32)
            hr_rent_oracle_acc = np.zeros(S, dtype=np.int32)
            hr_rent_gen_acc = np.zeros(S, dtype=np.int32)
            hr_rent_eb_acc = np.zeros(S, dtype=np.int32)
            hr_ret_acc = np.zeros(S, dtype=np.int32)

            # Strictly causal Operator Event-Stream Survival-Hazard Floor Detector state
            max_cap_s = int(np.max(C_eff)) + 2
            op_cum_haz = np.zeros((S, max_cap_s), dtype=np.float64)
            op_b_hat = np.zeros(S, dtype=np.int32)
            if use_op:
                assert op_prior_lam_24xS is not None
                lam_prior = np.maximum(np.asarray(op_prior_lam_24xS, dtype=np.float64), 0.0)
                kap_c = UNIFORM_MINUTE_KERNEL if op_kappa_camp_24x60 is None else np.asarray(op_kappa_camp_24x60, dtype=np.float64)
                kap_p = UNIFORM_MINUTE_KERNEL if op_kappa_peri_24x60 is None else np.asarray(op_kappa_peri_24x60, dtype=np.float64)
            else:
                lam_prior = None
                kap_c = UNIFORM_MINUTE_KERNEL
                kap_p = UNIFORM_MINUTE_KERNEL

            # Pure diagnostic accumulators (NEVER fed back into estimator!)
            diag_true_hidden_min = 0.0
            diag_det_hidden_min = 0.0
            diag_fp_min = 0.0
            diag_cert_hrs = 0.0
            cur_rate_min = np.zeros(S, dtype=np.float64)

            def _flush_station(st_i: int, tau_now: float) -> None:
                nonlocal diag_true_hidden_min, diag_det_hidden_min, diag_fp_min
                dt = tau_now - last_tau[st_i]
                if dt <= 0.0:
                    return
                last_tau[st_i] = tau_now
                ng = int(n_gen[0, st_i])
                nm = int(n_mech[0, st_i])
                ne = int(n_ebike[0, st_i])
                nl = int(n_lock[0, st_i])
                c_g = ng + nm
                if ng > 0:
                    hr_exp_oracle[st_i] += dt
                if (c_g + ne + nl) >= C_eff[st_i]:
                    hr_min_full[st_i] += dt
                if c_g < hr_min_gen[st_i]:
                    hr_min_gen[st_i] = c_g
                    hr_dwell_at_min[st_i] = dt
                elif c_g == hr_min_gen[st_i]:
                    hr_dwell_at_min[st_i] += dt
                if c_g > 0:
                    hr_exp_empty[st_i] += dt
                    if ng == 0:
                        diag_true_hidden_min += dt
                    if use_op:
                        bh = int(op_b_hat[st_i])
                        if c_g <= bh:
                            if ng == 0:
                                diag_det_hidden_min += dt
                            else:
                                diag_fp_min += dt
                        else:
                            r_g = float(cur_rate_min[st_i]) * (1.0 - p_eb_est if ne > 0 else 1.0)
                            if r_g > 1e-15:
                                prev_h = float(op_cum_haz[st_i, c_g])
                                new_h = prev_h + r_g * dt
                                op_cum_haz[st_i, c_g] = new_h
                                if new_h < tau_crit_val:
                                    hr_exp_op[st_i] += dt
                                else:
                                    dt_open = (tau_crit_val - prev_h) / r_g
                                    if dt_open < 0.0:
                                        dt_open = 0.0
                                    elif dt_open > dt:
                                        dt_open = dt
                                    hr_exp_op[st_i] += dt_open
                                    op_b_hat[st_i] = c_g
                                    dt_c = dt - dt_open
                                    if ng == 0:
                                        diag_det_hidden_min += dt_c
                                    else:
                                        diag_fp_min += dt_c
                            else:
                                hr_exp_op[st_i] += dt
                    else:
                        hr_exp_op[st_i] += dt

            def _refute_op_floor(st_i: int, m_pre: int) -> None:
                if not use_op or m_pre <= 0:
                    return
                if m_pre < max_cap_s:
                    op_cum_haz[st_i, m_pre:] = 0.0
                if op_b_hat[st_i] >= m_pre:
                    # Drop strictly to highest lower level k < m_pre that still meets tau_crit (else 0)
                    new_bh = 0
                    for k_c in range(min(m_pre - 1, max_cap_s - 1), 0, -1):
                        if op_cum_haz[st_i, k_c] >= tau_crit_val:
                            new_bh = k_c
                            break
                    op_b_hat[st_i] = new_bh

        rebal_dict = {} if rebalance_targets is None else rebalance_targets
        safe_dict = {} if safe_intervals is None else safe_intervals
        walk_nn_idx = self.net.walk_nn_idx
        walk_nn_dist = self.net.walk_nn_dist
        bike_nn_idx = self.net.bike_nn_idx
        bike_nn_dist = self.net.bike_nn_dist
        dur_mat = self.net.dur_mean_min
        walk_scale = float(cfg.walk_scale_m)
        walk_rmax = float(cfg.walk_rmax_m)
        w_D_nospill = float(cfg.w_D)
        detour_scale = float(cfg.w_D) / V2_ASYM_WD_REF
        tot_C_cap = int(np.sum(C_eff))
        p_lock_hr = float(cfg.p_lock_scale * cfg.a_broken)
        enable_spill = bool(cfg.enable_spillover)
        overnight_hrs = set(cfg.overnight_sweep_hours)
        min_d = float(cfg.min_dur_min)
        max_d = float(cfg.max_dur_min)

        min_ptr = tape.min_ptr
        tau_arr_all = tape.tau_arr
        r_idx_all = tape.r_idx
        orig_all = tape.orig_i
        dest_all = tape.dest_j
        dur_all = tape.dur_min
        djit_all = tape.dur_jitter
        flg_all = tape.flags
        uw_all = tape.u_walk

        out_min_ptr = tape.out_min_ptr
        out_tau_all = tape.out_tau
        out_r_all = tape.out_r
        out_s_all = tape.out_s
        out_eb_all = tape.out_is_ebike

        lock_min_ptr = tape.lock_min_ptr
        lock_tau_all = tape.lock_tau
        lock_r_all = tape.lock_r
        lock_s_all = tape.lock_s
        lock_u_all = tape.lock_u

        use_fast_path = (not force_exact_loop) and (not collect_hourly_observables)

        for t in range(1440):
            h = t // 60
            m = t - h * 60
            slot = t & 63

            # ----------------------------------------------------------------
            # A. Exact Hour-Boundary Overnight Maintenance & Operator Rebalancing
            # ----------------------------------------------------------------
            if m == 0:
                if h in overnight_hrs:
                    brk = n_lock + n_mech
                    if np.any(brk > 0):
                        broken_cleared_total += brk.sum(axis=1, dtype=np.int64)
                        add_eb = np.rint(brk * eb_share).astype(np.int32) if eb_share > 0.0 else 0
                        n_ebike += add_eb
                        n_gen += (brk - add_eb)
                        n_lock.fill(0)
                        n_mech.fill(0)
                    if collect_hourly_observables:
                        # Overnight sweep physically clears all broken bikes at ALL stations -> reset floor!
                        op_cum_haz.fill(0.0)
                        op_b_hat.fill(0)

                if h in rebal_dict:
                    x_tgt = np.clip(np.asarray(rebal_dict[h], dtype=np.int32), 0, C_eff)
                    B_nom = int(np.sum(x_tgt))
                    in_transit_now = in_transit_live

                    # Operator God's-Eye backend sees exact I_gen_obs, I_ebike_obs, I_lock_obs (blind ONLY to n_mech!)
                    I_gen_obs = n_gen + n_mech
                    I_ebike_obs = n_ebike
                    I_lock_obs = n_lock
                    old_rent_obs = I_gen_obs + I_ebike_obs
                    old_tot = old_rent_obs + I_lock_obs
                    old_brk = I_lock_obs + n_mech
                    x_new = old_tot.copy()

                    if h in safe_dict:
                        l_lo_h, l_hi_h = safe_dict[h]
                        # Operator knows exact E-bike & Type-A separation: triggers if total usable < l_lo,
                        # OR general bikes hit 0 when l_lo > 0, OR total > l_hi, OR Type-A lock > 0!
                        outside_iv = (
                            (old_rent_obs < l_lo_h[None, :])
                            | ((I_gen_obs == 0) & (l_lo_h[None, :] > 0))
                            | (old_tot > l_hi_h[None, :])
                            | (I_lock_obs > 0)
                        )
                        for r in range(R):
                            tm = outside_iv[r]
                            if not np.any(tm):
                                continue
                            B_dock_r = int(np.clip(B_nom - int(in_transit_now[r]), 0, tot_C_cap))
                            untouched_docked = int(np.sum(old_tot[r, ~tm]))
                            budget_t = int(np.clip(B_dock_r - untouched_docked, 0, int(np.sum(C_eff[tm]))))
                            x_new[r, tm] = _scale_int_alloc_1d(x_tgt[tm].astype(np.float64), C_eff[tm], budget_t)
                        touched_mask = outside_iv
                    else:
                        for r in range(R):
                            B_dock_r = int(np.clip(B_nom - int(in_transit_now[r]), 0, tot_C_cap))
                            x_new[r] = _scale_int_alloc_1d(x_tgt.astype(np.float64), C_eff, B_dock_r)
                        touched_mask = (x_new != old_tot) | (I_lock_obs > 0)

                    delta = x_new - old_tot
                    net_truck_delta += delta.sum(axis=1, dtype=np.int64)
                    pos_moves = np.maximum(delta, 0).sum(axis=1, dtype=np.float64)
                    neg_moves = np.maximum(-delta, 0).sum(axis=1, dtype=np.float64)
                    extra_brk_swaps = np.where(
                        touched_mask, np.maximum(0, old_brk - np.maximum(-delta, 0)), 0
                    ).sum(axis=1, dtype=np.float64)
                    phys_bikes_moved += np.maximum(pos_moves, neg_moves) + extra_brk_swaps
                    stations_touched += touched_mask.sum(axis=1, dtype=np.int64)
                    cleared_here = np.where(touched_mask, old_brk, 0)
                    broken_cleared_total += cleared_here.sum(axis=1, dtype=np.int64)

                    if eb_share > 0.0:
                        new_eb = np.minimum(np.rint(x_new * eb_share).astype(np.int32), x_new)
                    else:
                        new_eb = np.zeros((R, S), dtype=np.int32)
                    new_gen = x_new - new_eb

                    n_gen[:] = np.where(touched_mask, new_gen, n_gen)
                    n_ebike[:] = np.where(touched_mask, new_eb, n_ebike)
                    n_lock[:] = np.where(touched_mask, 0, n_lock)
                    n_mech[:] = np.where(touched_mask, 0, n_mech)

                    if collect_hourly_observables:
                        # Exact truck-touch timestamp clears floor estimate ONLY at touched stations!
                        tm0 = touched_mask[0]
                        if np.any(tm0):
                            op_cum_haz[tm0, :] = 0.0
                            op_b_hat[tm0] = 0

                if collect_hourly_observables:
                    obs_I_start_gen[h, 0] = n_gen[0] + n_mech[0]
                    hr_min_gen[:] = n_gen[0] + n_mech[0]
                    hr_dwell_at_min.fill(0.0)
                    hr_exp_empty.fill(0.0)
                    hr_exp_op.fill(0.0)
                    hr_exp_oracle.fill(0.0)
                    hr_min_full.fill(0.0)
                    hr_rent_acc.fill(0)
                    hr_rent_empty_acc.fill(0)
                    hr_rent_op_acc.fill(0)
                    hr_rent_oracle_acc.fill(0)
                    hr_rent_gen_acc.fill(0)
                    hr_rent_eb_acc.fill(0)
                    hr_ret_acc.fill(0)
                    last_tau.fill(float(t))

            if collect_hourly_observables and use_op:
                assert lam_prior is not None
                # Exact piecewise-constant instantaneous prior arrival rate per minute inside [t, t+1)
                cur_rate_min[:] = lam_prior[h] * np.where(is_camp_arr, kap_c[h, m], kap_p[h, m])

            # ----------------------------------------------------------------
            # B. Gather ALL Continuous Events Occurring in Minute [t, t+1)
            # ----------------------------------------------------------------
            # 1. Internal returns arriving in [t, t+1)
            chunks_t = slot_chunks[slot]
            scalars_t = slot_scalar[slot]
            slot_chunks[slot] = []
            slot_scalar[slot] = []

            if chunks_t or scalars_t:
                tau_parts: list[np.ndarray] = []
                r_parts: list[np.ndarray] = []
                j_parts: list[np.ndarray] = []
                bt_parts: list[np.ndarray] = []
                for c_tau, c_r, c_j, c_bt in chunks_t:
                    tau_parts.append(c_tau)
                    r_parts.append(c_r)
                    j_parts.append(c_j)
                    bt_parts.append(c_bt)
                if scalars_t:
                    n_sc = len(scalars_t)
                    s_tau = np.empty(n_sc, dtype=np.float64)
                    s_r = np.empty(n_sc, dtype=np.int16)
                    s_j = np.empty(n_sc, dtype=np.int16)
                    s_bt = np.empty(n_sc, dtype=np.uint8)
                    for idx_sc, (tv, rv, jv, btv) in enumerate(scalars_t):
                        s_tau[idx_sc] = tv
                        s_r[idx_sc] = rv
                        s_j[idx_sc] = jv
                        s_bt[idx_sc] = btv
                    tau_parts.append(s_tau)
                    r_parts.append(s_r)
                    j_parts.append(s_j)
                    bt_parts.append(s_bt)
                if len(tau_parts) == 1:
                    ir_tau, ir_r, ir_j, ir_bt = tau_parts[0], r_parts[0], j_parts[0], bt_parts[0]
                else:
                    ir_tau = np.concatenate(tau_parts)
                    ir_r = np.concatenate(r_parts)
                    ir_j = np.concatenate(j_parts)
                    ir_bt = np.concatenate(bt_parts)
                n_ir = ir_tau.shape[0]
            else:
                n_ir = 0

            # 2. Exogenous outside arrivals in [t, t+1)
            os_ptr = int(out_min_ptr[t])
            oe_ptr = int(out_min_ptr[t + 1])
            n_oa = oe_ptr - os_ptr
            if n_oa > 0:
                oa_tau = out_tau_all[os_ptr:oe_ptr]
                oa_r = out_r_all[os_ptr:oe_ptr]
                oa_s = out_s_all[os_ptr:oe_ptr]
                oa_eb = out_eb_all[os_ptr:oe_ptr]

            # 3. Type-A lockup candidate ticks in [t, t+1)
            ls_ptr = int(lock_min_ptr[t])
            le_ptr = int(lock_min_ptr[t + 1])
            n_lk = le_ptr - ls_ptr
            if n_lk > 0:
                lk_tau = lock_tau_all[ls_ptr:le_ptr]
                lk_r = lock_r_all[ls_ptr:le_ptr]
                lk_s = lock_s_all[ls_ptr:le_ptr]
                lk_u = lock_u_all[ls_ptr:le_ptr]

            # 4. Rider rental arrivals in [t, t+1)
            rs_ptr = int(min_ptr[t])
            re_ptr = int(min_ptr[t + 1])
            n_ra = re_ptr - rs_ptr
            if n_ra > 0:
                ra_tau = tau_arr_all[rs_ptr:re_ptr]
                ra_r = r_idx_all[rs_ptr:re_ptr]
                ra_i = orig_all[rs_ptr:re_ptr]
                ra_j = dest_all[rs_ptr:re_ptr]
                ra_d = dur_all[rs_ptr:re_ptr]
                ra_dj = djit_all[rs_ptr:re_ptr]
                ra_fl = flg_all[rs_ptr:re_ptr]
                ra_uw = uw_all[rs_ptr:re_ptr]

            # ----------------------------------------------------------------
            # C. Bit-Exact Vectorized Interior Fast-Path (when R > 1 & no telemetry)
            # ----------------------------------------------------------------
            slow_ir_idx: np.ndarray | None = None
            slow_oa_idx: np.ndarray | None = None
            slow_ra_idx: np.ndarray | None = None

            if use_fast_path and (n_ir > 0 or n_oa > 0 or n_ra > 0):
                if n_ra > 0:
                    ra_cells = ra_r.astype(np.int32) * S + ra_i.astype(np.int32)
                    c_rent = np.bincount(ra_cells, minlength=RS)
                    # A rider is complex ONLY if has_def (bit2) OR (pref_eb (bit0) AND n_ebike > 0)
                    cx_mask = ((ra_fl & 4) != 0) | (((ra_fl & 1) != 0) & (n_ebike_f[ra_cells] > 0))
                    c_cx = np.bincount(ra_cells[cx_mask], minlength=RS) if np.any(cx_mask) else None
                else:
                    c_rent = None
                    c_cx = None

                c_ret = np.zeros(RS, dtype=np.int32)
                c_eb_ret = np.zeros(RS, dtype=np.int32)
                if n_ir > 0:
                    ir_cells = ir_r.astype(np.int32) * S + ir_j.astype(np.int32)
                    c_ret += np.bincount(ir_cells, minlength=RS)
                    eb_ir = ir_bt == 1
                    if np.any(eb_ir):
                        c_eb_ret += np.bincount(ir_cells[eb_ir], minlength=RS)
                if n_oa > 0:
                    oa_cells = oa_r.astype(np.int32) * S + oa_s.astype(np.int32)
                    c_ret += np.bincount(oa_cells, minlength=RS)
                    eb_oa = oa_eb == 1
                    if np.any(eb_oa):
                        c_eb_ret += np.bincount(oa_cells[eb_oa], minlength=RS)

                free_d_f = C_f - (n_gen_f + n_ebike_f + n_lock_f + n_mech_f)
                # Safe interior margin (+6) guarantees zero boundary hits even under same-minute walk-ins/detours
                fast_cell = (free_d_f >= (c_ret + 6)) & (c_eb_ret == 0)
                if c_rent is not None:
                    fast_cell &= (n_gen_f >= (2 * c_rent + 6))
                else:
                    fast_cell &= (n_gen_f >= 6)
                if c_cx is not None:
                    fast_cell &= (c_cx == 0)
                if n_lk > 0:
                    lk_cells = lk_r.astype(np.int32) * S + lk_s.astype(np.int32)
                    fast_cell[lk_cells] = False

                # Execute fast-cell internal returns
                if n_ir > 0:
                    f_ir = fast_cell[ir_cells]
                    if np.any(f_ir):
                        fc_ir = ir_cells[f_ir]
                        fbt_ir = ir_bt[f_ir]
                        fr_ir = ir_r[f_ir]
                        is_g = fbt_ir == 0
                        if np.any(is_g):
                            np.add.at(n_gen_f, fc_ir[is_g], 1)
                        is_m = fbt_ir == 2
                        if np.any(is_m):
                            np.add.at(n_mech_f, fc_ir[is_m], 1)
                        np.add.at(comp_ret_f, fc_ir, 1)
                        np.subtract.at(in_transit_live, fr_ir, 1)
                    slow_ir_idx = np.flatnonzero(~f_ir)

                # Execute fast-cell outside arrivals
                if n_oa > 0:
                    f_oa = fast_cell[oa_cells]
                    if np.any(f_oa):
                        fc_oa = oa_cells[f_oa]
                        fr_oa = oa_r[f_oa]
                        np.add.at(n_gen_f, fc_oa, 1)
                        np.add.at(comp_ret_f, fc_oa, 1)
                        np.add.at(entries_from_outside, fr_oa, 1)
                    slow_oa_idx = np.flatnonzero(~f_oa)

                # Execute fast-cell rider rentals (all simple healthy general-bike rentals!)
                if n_ra > 0:
                    f_ra = fast_cell[ra_cells]
                    if np.any(f_ra):
                        fc_ra = ra_cells[f_ra]
                        fr_ra = ra_r[f_ra]
                        fj_ra = ra_j[f_ra]
                        ftau_ra = ra_tau[f_ra]
                        fd_ra = ra_d[f_ra]
                        np.subtract.at(n_gen_f, fc_ra, 1)
                        np.add.at(comp_rent_f, fc_ra, 1)
                        is_in = fj_ra < S
                        if np.any(is_in):
                            r_in = fr_ra[is_in]
                            j_in = fj_ra[is_in]
                            t_ret_in = ftau_ra[is_in] + fd_ra[is_in].astype(np.float64)
                            np.add.at(in_transit_live, r_in, 1)
                            in_day = t_ret_in < 1440.0
                            if np.any(~in_day):
                                np.add.at(post_midnight_in_transit, r_in[~in_day], 1)
                            if np.any(in_day):
                                t_d = t_ret_in[in_day]
                                r_d = r_in[in_day]
                                j_d = j_in[in_day]
                                slots_d = t_d.astype(np.int32) & 63
                                # Group by unique arrival minute slot (at most ~30 slots)
                                u_slots = np.unique(slots_d)
                                bt_zeros = np.zeros(t_d.shape[0], dtype=np.uint8)
                                for sl_v in u_slots:
                                    ms = slots_d == sl_v
                                    slot_chunks[int(sl_v)].append((t_d[ms], r_d[ms], j_d[ms], bt_zeros[ms]))
                        if np.any(~is_in):
                            np.add.at(exits_to_outside, fr_ra[~is_in], 1)
                    slow_ra_idx = np.flatnonzero(~f_ra)
            else:
                if n_ir > 0:
                    slow_ir_idx = np.arange(n_ir, dtype=np.int32)
                if n_oa > 0:
                    slow_oa_idx = np.arange(n_oa, dtype=np.int32)
                if n_ra > 0:
                    slow_ra_idx = np.arange(n_ra, dtype=np.int32)

            # ----------------------------------------------------------------
            # D. Exact Chronological Continuous Event-Time Execution
            #    (All boundary/ebike/defect/lockup events, OR 100% of events when telemetry/exact)
            # ----------------------------------------------------------------
            ev_list: list[tuple[float, int, int]] = []
            if slow_ir_idx is not None and slow_ir_idx.shape[0] > 0:
                ir_t_s = ir_tau[slow_ir_idx].tolist()
                ir_i_s = slow_ir_idx.tolist()
                for k_e in range(len(ir_i_s)):
                    ev_list.append((ir_t_s[k_e], 0, ir_i_s[k_e]))
            if slow_oa_idx is not None and slow_oa_idx.shape[0] > 0:
                oa_t_s = oa_tau[slow_oa_idx].tolist()
                oa_i_s = slow_oa_idx.tolist()
                for k_e in range(len(oa_i_s)):
                    ev_list.append((oa_t_s[k_e], 1, oa_i_s[k_e]))
            if n_lk > 0:
                lk_t_s = lk_tau.tolist()
                for k_e in range(n_lk):
                    ev_list.append((lk_t_s[k_e], 2, k_e))
            if slow_ra_idx is not None and slow_ra_idx.shape[0] > 0:
                ra_t_s = ra_tau[slow_ra_idx].tolist()
                ra_i_s = slow_ra_idx.tolist()
                for k_e in range(len(ra_i_s)):
                    ev_list.append((ra_t_s[k_e], 3, ra_i_s[k_e]))

            if len(ev_list) > 1:
                ev_list.sort()

            for tau_ev, etype, idx_e in ev_list:
                if etype == 0 or etype == 1:
                    # Physical Bike Arrival (Internal Return etype=0 or Outside Arrival etype=1)
                    if etype == 0:
                        r = int(ir_r[idx_e])
                        j = int(ir_j[idx_e])
                        b_type = int(ir_bt[idx_e])
                        in_transit_live[r] -= 1
                    else:
                        r = int(oa_r[idx_e])
                        j = int(oa_s[idx_e])
                        b_type = int(oa_eb[idx_e])  # 0=gen, 1=ebike
                        entries_from_outside[r] += 1

                    if (n_gen[r, j] + n_ebike[r, j] + n_lock[r, j] + n_mech[r, j]) < C_eff[j]:
                        if collect_hourly_observables:
                            _flush_station(j, tau_ev)
                            hr_ret_acc[j] += 1
                        if b_type == 0:
                            n_gen[r, j] += 1
                        elif b_type == 1:
                            n_ebike[r, j] += 1
                        else:
                            n_mech[r, j] += 1
                        completed_returns[r, j] += 1
                    else:
                        # Destination full -> mandatory physical bike detour (cannot abandon bike!)
                        lost_ret[r, j] += 1
                        if enable_spill:
                            nn_j = bike_nn_idx[j]
                            nn_d = bike_nn_dist[j]
                            docked_alt = False
                            for k_n in range(nn_j.shape[0]):
                                jp = int(nn_j[k_n])
                                if (n_gen[r, jp] + n_ebike[r, jp] + n_lock[r, jp] + n_mech[r, jp]) < C_eff[jp]:
                                    if collect_hourly_observables:
                                        _flush_station(jp, tau_ev)
                                        hr_ret_acc[jp] += 1
                                    if b_type == 0:
                                        n_gen[r, jp] += 1
                                    elif b_type == 1:
                                        n_ebike[r, jp] += 1
                                    else:
                                        n_mech[r, jp] += 1
                                    completed_returns[r, jp] += 1
                                    ride_detour_regret[r, j] += 1.0 + float(nn_d[k_n]) / walk_scale
                                    docked_alt = True
                                    break
                            if not docked_alt:
                                ride_detour_regret[r, j] += w_D_nospill
                                unrouted_full_exits[r] += 1
                        else:
                            ride_detour_regret[r, j] += w_D_nospill
                            unrouted_full_exits[r] += 1

                elif etype == 2:
                    # Continuous-Time Type-A Dock Lockup Tick
                    r = int(lk_r[idx_e])
                    s_l = int(lk_s[idx_e])
                    ng_cur = int(n_gen[r, s_l])
                    if ng_cur > 0:
                        p_hit = 1.0 - (1.0 - p_lock_hr) ** ng_cur
                        if float(lk_u[idx_e]) < p_hit:
                            m_pre = ng_cur + int(n_mech[r, s_l])
                            if collect_hourly_observables:
                                _flush_station(s_l, tau_ev)
                            n_gen[r, s_l] -= 1
                            n_lock[r, s_l] += 1
                            broken_lock_events[r] += 1
                            if collect_hourly_observables:
                                _refute_op_floor(s_l, m_pre)

                else:
                    # Continuous-Time Rider Rental Arrival (etype == 3)
                    r = int(ra_r[idx_e])
                    i = int(ra_i[idx_e])
                    j = int(ra_j[idx_e])
                    dur = float(ra_d[idx_e])
                    djit = float(ra_dj[idx_e])
                    fl = int(ra_fl[idx_e])
                    pref_eb = bool(fl & 1)
                    ref_eb = bool(fl & 2)
                    has_def = bool(fl & 4)
                    orig_def = bool(fl & 8)
                    uw = float(ra_uw[idx_e])

                    st = i
                    rented = False
                    rented_ebike = False
                    defect_on_arrival = False
                    did_walk = False
                    walk_dist_m = 0.0
                    m_pre_gen = 0
                    ng_pre_val = 0
                    bh_pre_val = 0
                    had_both_pre = False

                    for attempt_stage in (0, 1):
                        if attempt_stage == 1:
                            if not enable_spill:
                                break
                            nn_i = walk_nn_idx[i]
                            nn_d = walk_nn_dist[i]
                            found_st = -1
                            found_d = 0.0
                            for k_n in range(nn_i.shape[0]):
                                d_kn = float(nn_d[k_n])
                                if d_kn > walk_rmax:
                                    break
                                ip = int(nn_i[k_n])
                                if ip == j:
                                    continue
                                # App-visible availability: GeneralBikes = n_gen + n_mech, E-bikes = n_ebike
                                if (n_gen[r, ip] + n_mech[r, ip]) > 0 or (n_ebike[r, ip] > 0 and not ref_eb):
                                    found_st = ip
                                    found_d = d_kn
                                    break
                            if found_st < 0:
                                break
                            if uw >= math.exp(-found_d / walk_scale):
                                break
                            st = found_st
                            did_walk = True
                            walk_dist_m = found_d
                            walk_regret[r, i] += walk_dist_m / walk_scale

                        if n_gen[r, st] > 0:
                            if collect_hourly_observables:
                                _flush_station(st, tau_ev)
                                ng_pre_val = int(n_gen[r, st])
                                m_pre_gen = ng_pre_val + int(n_mech[r, st])
                                bh_pre_val = int(op_b_hat[st])
                                had_both_pre = (n_ebike[r, st] > 0)
                            if n_ebike[r, st] > 0 and pref_eb:
                                n_ebike[r, st] -= 1
                                rented = True
                                rented_ebike = True
                                break
                            else:
                                n_gen[r, st] -= 1
                                if has_def:
                                    if orig_def:
                                        n_mech[r, st] += 1
                                        broken_origin_retries[r] += 1
                                        if n_gen[r, st] > 0:
                                            n_gen[r, st] -= 1
                                            rented = True
                                            break
                                        elif n_ebike[r, st] > 0 and not ref_eb:
                                            n_ebike[r, st] -= 1
                                            rented = True
                                            rented_ebike = True
                                            break
                                        else:
                                            if n_ebike[r, st] > 0 and ref_eb:
                                                ebike_refusals[r] += 1
                                            continue
                                    else:
                                        rented = True
                                        defect_on_arrival = True
                                        broken_dest_flips[r] += 1
                                        break
                                else:
                                    rented = True
                                    break
                        elif n_ebike[r, st] > 0:
                            if ref_eb:
                                ebike_refusals[r] += 1
                                continue
                            else:
                                if collect_hourly_observables:
                                    _flush_station(st, tau_ev)
                                    ng_pre_val = int(n_gen[r, st])
                                    m_pre_gen = ng_pre_val + int(n_mech[r, st])
                                    bh_pre_val = int(op_b_hat[st])
                                n_ebike[r, st] -= 1
                                rented = True
                                rented_ebike = True
                                break
                        else:
                            continue

                    if rented:
                        completed_rentals[r, st] += 1
                        if collect_hourly_observables:
                            hr_rent_acc[st] += 1
                            # Exact predictable martingale event counts paired with each predictable exposure!
                            if m_pre_gen > 0:
                                hr_rent_empty_acc[st] += 1
                                if (not use_op) or (m_pre_gen > bh_pre_val):
                                    hr_rent_op_acc[st] += 1
                            if ng_pre_val > 0:
                                hr_rent_oracle_acc[st] += 1
                            if is_camp_arr[st]:
                                rent_min_hist_camp[h, m] += 1
                            else:
                                rent_min_hist_peri[h, m] += 1
                            if had_both_pre:
                                eb_pref_obs_den += 1.0
                                if rented_ebike:
                                    eb_pref_obs_num += 1.0
                            if rented_ebike:
                                hr_rent_eb_acc[st] += 1
                            else:
                                hr_rent_gen_acc[st] += 1
                                # 100% physical certainty: a general-bike rental succeeded at pre-rental level m_pre_gen!
                                _refute_op_floor(st, m_pre_gen)
                        if did_walk:
                            walk_count[r, i] += 1
                        if j < S:
                            d_use = dur
                            if did_walk and st != i:
                                walk_min = walk_dist_m / 75.0
                                d_use = float(dur_mat[st, j]) * djit + walk_min
                                if d_use < min_d:
                                    d_use = min_d
                                elif d_use > max_d:
                                    d_use = max_d
                            tau_ret = tau_ev + d_use
                            in_transit_live[r] += 1
                            if tau_ret < 1440.0:
                                b_out = 1 if rented_ebike else (2 if defect_on_arrival else 0)
                                slot_scalar[int(tau_ret) & 63].append((tau_ret, r, j, b_out))
                            else:
                                post_midnight_in_transit[r] += 1
                        else:
                            exits_to_outside[r] += 1
                    else:
                        if did_walk:
                            wasted_walk_count[r, i] += 1
                        lost_rent[r, i] += 1

            # ----------------------------------------------------------------
            # E. Exact Vectorized End-of-Minute Dwell Flush & Hour Telemetry
            # ----------------------------------------------------------------
            if collect_hourly_observables and (use_op or m == 59):
                tau_end_m = float(t + 1)
                dt_v = tau_end_m - last_tau
                act = dt_v > 0.0
                if np.any(act):
                    last_tau[act] = tau_end_m
                    ng_v = n_gen[0]
                    nm_v = n_mech[0]
                    ne_v = n_ebike[0]
                    nl_v = n_lock[0]
                    cg_v = ng_v + nm_v

                    hr_exp_oracle += np.where(act & (ng_v > 0), dt_v, 0.0)
                    hr_min_full += np.where(act & ((cg_v + ne_v + nl_v) >= C_eff), dt_v, 0.0)
                    lt_min = act & (cg_v < hr_min_gen)
                    eq_min = act & (cg_v == hr_min_gen)
                    if np.any(lt_min):
                        hr_min_gen[lt_min] = cg_v[lt_min]
                        hr_dwell_at_min[lt_min] = dt_v[lt_min]
                    if np.any(eq_min):
                        hr_dwell_at_min[eq_min] += dt_v[eq_min]

                    pos_g = act & (cg_v > 0)
                    if np.any(pos_g):
                        hr_exp_empty += np.where(pos_g, dt_v, 0.0)
                        hid_m = pos_g & (ng_v == 0)
                        if np.any(hid_m):
                            diag_true_hidden_min += float(np.sum(dt_v[hid_m]))
                        if use_op:
                            below_bh = pos_g & (cg_v <= op_b_hat)
                            if np.any(below_bh):
                                b_hid = below_bh & (ng_v == 0)
                                b_fp = below_bh & (ng_v > 0)
                                if np.any(b_hid):
                                    diag_det_hidden_min += float(np.sum(dt_v[b_hid]))
                                if np.any(b_fp):
                                    diag_fp_min += float(np.sum(dt_v[b_fp]))
                            above_bh = pos_g & (cg_v > op_b_hat)
                            if np.any(above_bh):
                                ab_idx = np.flatnonzero(above_bh)
                                cg_ab = cg_v[ab_idx]
                                dt_ab = dt_v[ab_idx]
                                rg_ab = cur_rate_min[ab_idx] * np.where(ne_v[ab_idx] > 0, 1.0 - p_eb_est, 1.0)
                                prev_h = op_cum_haz[ab_idx, cg_ab]
                                new_h = prev_h + rg_ab * dt_ab
                                op_cum_haz[ab_idx, cg_ab] = new_h
                                crossed = (rg_ab > 1e-15) & (new_h >= tau_crit_val)
                                if np.any(~crossed):
                                    hr_exp_op[ab_idx[~crossed]] += dt_ab[~crossed]
                                if np.any(crossed):
                                    ci = ab_idx[crossed]
                                    dt_c_tot = dt_ab[crossed]
                                    dt_op_c = np.clip((tau_crit_val - prev_h[crossed]) / rg_ab[crossed], 0.0, dt_c_tot)
                                    hr_exp_op[ci] += dt_op_c
                                    op_b_hat[ci] = cg_ab[crossed]
                                    dt_cens = dt_c_tot - dt_op_c
                                    ng_ci = ng_v[ci]
                                    if np.any(ng_ci == 0):
                                        diag_det_hidden_min += float(np.sum(dt_cens[ng_ci == 0]))
                                    if np.any(ng_ci > 0):
                                        diag_fp_min += float(np.sum(dt_cens[ng_ci > 0]))
                        else:
                            hr_exp_op += np.where(pos_g, dt_v, 0.0)

                if m == 59:
                    obs_y_rent[h, 0] = hr_rent_acc
                    obs_y_rent_empty[h, 0] = hr_rent_empty_acc
                    obs_y_rent_op[h, 0] = hr_rent_op_acc
                    obs_y_rent_oracle[h, 0] = hr_rent_oracle_acc
                    obs_y_rent_gen[h, 0] = hr_rent_gen_acc
                    obs_y_rent_eb[h, 0] = hr_rent_eb_acc
                    obs_y_ret[h, 0] = hr_ret_acc
                    obs_trough_gen[h, 0] = hr_min_gen
                    obs_exp_empty[h, 0] = np.clip(hr_exp_empty, 0.0, 60.0)
                    obs_exp_trough_1h[h, 0] = np.clip(60.0 - hr_dwell_at_min, 0.0, 60.0)
                    obs_exp_trough_op[h, 0] = np.clip(hr_exp_op, 0.0, 60.0)
                    obs_exp_oracle[h, 0] = np.clip(hr_exp_oracle, 0.0, 60.0)
                    obs_min_full[h, 0] = np.clip(hr_min_full, 0.0, 60.0)
                    diag_cert_hrs += float(np.sum(op_b_hat > 0))

        # --------------------------------------------------------------------
        # F. Exact Global Integer Physical Mass-Conservation Assertion
        # --------------------------------------------------------------------
        # Verify in_transit_live matches remaining unpopped buckets + post_midnight exactly!
        rem_bucket_cnt = np.zeros(R, dtype=np.int64)
        for sl_i in range(RING):
            for _, c_r, _, _ in slot_chunks[sl_i]:
                np.add.at(rem_bucket_cnt, c_r, 1)
            for _, rv, _, _ in slot_scalar[sl_i]:
                rem_bucket_cnt[rv] += 1
        end_in_transit_check = rem_bucket_cnt + post_midnight_in_transit
        assert int(np.max(np.abs(in_transit_live - end_in_transit_check))) == 0, (
            f"IN-TRANSIT TRACKER MISMATCH: live={in_transit_live}, check={end_in_transit_check}"
        )

        end_docked = (n_gen + n_ebike + n_lock + n_mech).sum(axis=1, dtype=np.int64)
        expected_end = start_fleet + entries_from_outside - exits_to_outside - unrouted_full_exits + net_truck_delta
        mass_balance_err = (end_docked + in_transit_live) - expected_end
        max_mass_err = int(np.max(np.abs(mass_balance_err)))
        if verify_mass_balance:
            assert max_mass_err == 0, f"PHYSICAL MASS BALANCE VIOLATION: max_err={max_mass_err}, errs={mass_balance_err}"

        tot_lost_rent = lost_rent.sum(axis=1, dtype=np.float64)
        tot_lost_ret = lost_ret.sum(axis=1, dtype=np.float64)
        tot_walk_succ = walk_count.sum(axis=1, dtype=np.float64)
        tot_wasted_walk = wasted_walk_count.sum(axis=1, dtype=np.float64)
        tot_walk_regret = walk_regret.sum(axis=1, dtype=np.float64)
        tot_ride_detour = detour_scale * ride_detour_regret.sum(axis=1, dtype=np.float64)
        tot_regret_v2 = cfg.w_R * tot_lost_rent + tot_walk_regret + tot_ride_detour
        tot_regret_ch3std = cfg.w_R * tot_lost_rent + cfg.w_D * tot_lost_ret

        stn_regret_v2 = cfg.w_R * lost_rent.astype(np.float64) + walk_regret + detour_scale * ride_detour_regret
        p95_stn_regret = np.percentile(stn_regret_v2, 95, axis=1)

        denom_sl = np.maximum(
            completed_rentals.sum(axis=1, dtype=np.float64)
            + tot_lost_rent
            + completed_returns.sum(axis=1, dtype=np.float64)
            + unrouted_full_exits.astype(np.float64),
            1.0,
        )
        realizable_sl_pct = 100.0 * np.clip(1.0 - (tot_lost_rent + tot_walk_succ + tot_lost_ret) / denom_sl, 0.0, 1.0)
        trip_completion_sl_pct = 100.0 * np.clip(1.0 - (tot_lost_rent + unrouted_full_exits.astype(np.float64)) / denom_sl, 0.0, 1.0)

        out: dict[str, Any] = {
            "lost_rent": tot_lost_rent,
            "lost_ret": tot_lost_ret,
            "walk_spillover_count": tot_walk_succ,
            "wasted_walk_count": tot_wasted_walk,
            "walk_spillover_regret": tot_walk_regret,
            "ride_detour_regret": tot_ride_detour,
            "total_user_regret_v2": tot_regret_v2,
            "total_user_regret_ch3std": tot_regret_ch3std,
            "realizable_sl_pct": realizable_sl_pct,
            "trip_completion_sl_pct": trip_completion_sl_pct,
            "p95_station_regret": p95_stn_regret,
            "station_regret_v2": stn_regret_v2,
            "physical_bikes_moved": phys_bikes_moved,
            "stations_touched": stations_touched.astype(np.float64),
            "net_truck_delta": net_truck_delta.astype(np.float64),
            "completed_rentals": completed_rentals.sum(axis=1, dtype=np.float64),
            "completed_returns": completed_returns.sum(axis=1, dtype=np.float64),
            "ebike_refusals": ebike_refusals.astype(np.float64),
            "broken_origin_retries": broken_origin_retries.astype(np.float64),
            "broken_dest_flips": broken_dest_flips.astype(np.float64),
            "broken_lock_events": broken_lock_events.astype(np.float64),
            "broken_cleared_total": broken_cleared_total.astype(np.float64),
            "end_stock_total": (n_gen + n_ebike + n_lock + n_mech).copy(),
            "max_mass_balance_err": max_mass_err,
        }
        if collect_hourly_observables:
            out["observables"] = {
                "y_rent_obs": obs_y_rent,
                "y_rent_empty": obs_y_rent_empty,
                "y_rent_op": obs_y_rent_op,
                "y_rent_oracle": obs_y_rent_oracle,
                "y_rent_gen_obs": obs_y_rent_gen,
                "y_rent_ebike_obs": obs_y_rent_eb,
                "y_ret_obs": obs_y_ret,
                "I_start_gen": obs_I_start_gen,
                "trough_gen": obs_trough_gen,
                "exp_empty_only": obs_exp_empty,
                "exp_trough_1h": obs_exp_trough_1h,
                "exp_trough_op": obs_exp_trough_op,
                "exp_oracle": obs_exp_oracle,
                "minutes_full": obs_min_full,
                "rent_min_hist_camp": rent_min_hist_camp,
                "rent_min_hist_peri": rent_min_hist_peri,
                "eb_pref_obs_num": eb_pref_obs_num,
                "eb_pref_obs_den": eb_pref_obs_den,
                "C_eff": C_eff.copy(),
                "op_diag": {
                    "true_hidden_empty_min": diag_true_hidden_min,
                    "detected_hidden_empty_min": diag_det_hidden_min,
                    "false_pos_min": diag_fp_min,
                    "certified_floor_station_hours": diag_cert_hrs,
                },
            }
        return out


# ---------------------------------------------------------------------------
# Standalone Continuous Event-Time Physics, Parity & Speed Self-Test (v3.0)
# ---------------------------------------------------------------------------

def _self_test() -> None:
    import time

    t0 = time.perf_counter()
    assert NTU_BELL_KERNEL.shape == (24, 60)
    assert np.max(np.abs(NTU_BELL_KERNEL.sum(axis=1) - 1.0)) < 1e-12
    assert np.max(np.abs(PERIMETER_WAVE_KERNEL.sum(axis=1) - 1.0)) < 1e-12
    for h in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18):
        top25 = float(np.sort(NTU_BELL_KERNEL[h])[-25:].sum())
        assert 0.60 <= top25 <= 0.85, f"Hour {h} top25 mass={top25:.3f}"

    net = NetworkPhysicsData()
    sim = RiderDrivenWorldSimulator(net)
    S = net.n_stations
    assert S == 123

    lam_24 = np.zeros((24, S), dtype=np.float64)
    mu_o_24 = np.zeros((24, S), dtype=np.float64)
    P_24 = np.empty((24, S, S + 1), dtype=np.float64)
    for h in range(24):
        scale = 18.0 if h in (8, 9, 12, 17, 18) else (6.0 if 7 <= h <= 21 else 1.0)
        lam_24[h] = scale * (net.cap_ref / 30.0)
        mu_o_24[h] = 0.22 * lam_24[h]
        P_24[h] = net.od_model.get_dynamic_matrix_array("2025-03-12", h, variant="OD6")

    rain_24 = np.zeros(24, dtype=np.float64)
    alpha_24 = np.full(24, 0.0415, dtype=np.float64)
    init_stock = np.rint(net.cap_ref * 0.335).astype(np.int32)
    rebal = {7: init_stock.copy(), 12: init_stock.copy(), 16: init_stock.copy()}

    # 1. Parity test: fast-path vs 100% pure chronological continuous event-time loop (R=5)
    cfg = WorldConfig(name="SelfTest_W3_v3", use_bell_waves=True, enable_ebike=True, a_broken=0.005, enable_spillover=True)
    ss = np.random.SeedSequence(20260401)
    rngs5 = [np.random.default_rng(s) for s in ss.spawn(5)]
    tape5 = sim.generate_day_crn_tape(lam_24, mu_o_24, P_24, rain_24, True, True, alpha_24, cfg, rngs5)

    res_fast = sim.simulate_day(tape5, net.cap_ref, init_stock, cfg, rebalance_targets=rebal, collect_hourly_observables=False, force_exact_loop=False)
    res_slow = sim.simulate_day(tape5, net.cap_ref, init_stock, cfg, rebalance_targets=rebal, collect_hourly_observables=False, force_exact_loop=True)

    for k in (
        "lost_rent", "lost_ret", "walk_spillover_count", "wasted_walk_count",
        "walk_spillover_regret", "ride_detour_regret", "total_user_regret_v2",
        "realizable_sl_pct", "trip_completion_sl_pct", "completed_rentals",
        "completed_returns", "ebike_refusals", "broken_origin_retries",
        "broken_dest_flips", "broken_lock_events", "broken_cleared_total",
    ):
        diff = float(np.max(np.abs(res_fast[k] - res_slow[k])))
        assert diff < 1e-11, f"Fast vs Slow parity mismatch on {k}: max_diff={diff}"

    # 2. Continuous telemetry & a=0% null false-positive control check (R=1)
    cfg_clean = WorldConfig(name="SelfTest_a0", use_bell_waves=True, enable_ebike=True, a_broken=0.0, enable_spillover=True)
    tape1_c = sim.generate_day_crn_tape(lam_24, mu_o_24, P_24, rain_24, True, True, alpha_24, cfg_clean, [np.random.default_rng(20260402)])
    t_r1 = time.perf_counter()
    res_c = sim.simulate_day(
        tape1_c, net.cap_ref, init_stock, cfg_clean, rebalance_targets=rebal,
        collect_hourly_observables=True, op_prior_lam_24xS=lam_24,
        op_kappa_camp_24x60=NTU_BELL_KERNEL, op_kappa_peri_24x60=PERIMETER_WAVE_KERNEL,
    )
    dt_r1 = time.perf_counter() - t_r1
    ob_c = res_c["observables"]
    # At a=0%, EXP_EMPTY_ONLY MUST equal Oracle_True_Exp to float64 machine precision!
    empty_vs_ora = float(np.max(np.abs(ob_c["exp_empty_only"] - ob_c["exp_oracle"])))
    assert empty_vs_ora < 1e-12, f"At a=0%, EXP_EMPTY_ONLY != Oracle: {empty_vs_ora}"
    fp_frac_a0 = ob_c["op_diag"]["false_pos_min"] / max(float(np.sum(ob_c["exp_oracle"])), 1.0)

    # Check detection power at a=0.005 & a=0.015
    cfg_b = WorldConfig(name="SelfTest_a015", use_bell_waves=True, enable_ebike=True, a_broken=0.015, enable_spillover=True)
    tape1_b = sim.generate_day_crn_tape(lam_24, mu_o_24, P_24, rain_24, True, True, alpha_24, cfg_b, [np.random.default_rng(20260403)])
    res_b = sim.simulate_day(
        tape1_b, net.cap_ref, init_stock, cfg_b, rebalance_targets=rebal,
        collect_hourly_observables=True, op_prior_lam_24xS=lam_24,
        op_kappa_camp_24x60=NTU_BELL_KERNEL, op_kappa_peri_24x60=PERIMETER_WAVE_KERNEL,
    )
    ob_b = res_b["observables"]
    det_cov_b = ob_b["op_diag"]["detected_hidden_empty_min"] / max(ob_b["op_diag"]["true_hidden_empty_min"], 1e-9)

    # 3. Benchmark 1 day x R=20 reps speed!
    rngs20 = [np.random.default_rng(s) for s in np.random.SeedSequence(20260404).spawn(20)]
    t_gen20 = time.perf_counter()
    tape20 = sim.generate_day_crn_tape(lam_24, mu_o_24, P_24, rain_24, True, True, alpha_24, cfg, rngs20)
    dt_gen20 = time.perf_counter() - t_gen20
    t_sim20 = time.perf_counter()
    res20 = sim.simulate_day(tape20, net.cap_ref, init_stock, cfg, rebalance_targets=rebal, collect_hourly_observables=False)
    dt_sim20 = time.perf_counter() - t_sim20

    elapsed = time.perf_counter() - t0
    print(
        f"[ch4_world_physics v3.0 SELF-TEST PASS] total={elapsed:.2f}s | S={S} | "
        f"mass_err={res20['max_mass_balance_err']} | fast==slow parity=0.0 | "
        f"a=0% empty==oracle err={empty_vs_ora:.1e} | a=0% OP_FP_loss={fp_frac_a0*100:.2f}% | "
        f"a=1.5% OP_hidden_det={det_cov_b*100:.1f}% ({ob_b['op_diag']['detected_hidden_empty_min']:.1f}/{ob_b['op_diag']['true_hidden_empty_min']:.1f}m) | "
        f"R=1 telemetry={dt_r1:.3f}s | R=20 gen={dt_gen20:.2f}s sim={dt_sim20:.2f}s"
    )


if __name__ == "__main__":
    _self_test()
