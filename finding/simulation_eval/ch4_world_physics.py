"""
Chapter 4 First-Principles Rider-Driven Non-Homogeneous Physical World Simulator.

Core Design Principles:
  1. People-First (Rider-Driven) Open-Network Physics on the real 123 NTU/Gongguan
     stations (63 inside ntu_campus_boundary.geojson, 60 perimeter) + node 0 (區外).
  2. Exogenous human trip demand + distance/rain/fare mode-choice filter: bike
     rentals emerge from humans choosing YouBike vs. walking/bus.
  3. Real NTU Class-Bell Non-Homogeneous Intra-Hour Intensity Kernel (NTU_BELL_KERNEL),
     strictly normalized to sum to 1.0 over every hour [0, 60).
  4. Physical 4-compartment station state (n_healthy_gen, n_ebike, n_broken_lock,
     n_broken_mech) bounded by C_eff[i], with exact integer physical mass balance.
  5. Real 2025 TDX E-bike calibration (6.35% fleet share; 12% preference when gen > 0;
     80% refusal by budget-sensitive students when only E-bikes remain).
  6. Two physical broken-bike mechanisms (Type-A locked/unrentable + Type-B ride-test
     saddle-flipped with 45% origin discovery / 55% destination flip) with STRICTLY
     ZERO cross-day persistence (cleared on truck touch and overnight 00:00/06:00).
  7. Cross-station V2 walking spillover (R_max = 300m, p_walk = exp(-d/180m), regret
     d/180m) and mandatory physical bike detour on full destination (1.0 + d/180m).
  8. Exact observable TDX + hourly ticket emitter (blind to latent state).
  9. Strict Common Random Numbers (CRN) via pre-drawn per-day rider event tapes using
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
from dataclasses import dataclass, field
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

    # (hour, [(center_min, sigma_min, rel_weight), ...], wave_share_target)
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
        # Convex blend of wave bump and uniform floor -> strictly positive, sums to 1.0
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
    a_broken: float = 0.005              # Type-B mechanical failure prob per healthy rental (0.5%/trip -> ~3-5% standing stock)
    p_broken_origin: float = 0.45        # Prob Type-B defect discovered at origin (retry)
    p_lock_scale: float = 0.08           # Type-A dock lockup prob/hr per docked bike = p_lock_scale * a_broken (~0.0004/hr)
    enable_spillover: bool = True        # V2 cross-station walking/riding spillover
    walk_rmax_m: float = 300.0           # Max walking search radius for empty origin (m; dynamically wired!)
    walk_scale_m: float = 180.0          # Walking willingness & regret distance scale (m)
    w_R: float = 1.0                     # Full rental abandonment regret weight
    w_D: float = V2_ASYM_WD_REF          # Ch. 3 V2 asymmetric return-detour weight (scales V2 detour consistently)
    fare_mode_mult: float = 1.0          # Mode-choice multiplier (0.75 = -25% Free-30m repeal)
    rain_mode_gamma: float = 0.18        # Mode-choice elasticity to log1p(rain_1h_mm)
    nb2_alpha_mult: float = 1.0          # Multiplier on regime NB2 overdispersion alpha
    tdx_poll_step_min: int = 5           # Observable TDX polling cadence (5 min = 12 upd/h)
    overnight_sweep_hours: tuple[int, ...] = (0, 6)  # Hours where all broken bikes are swapped 1-for-1
    dur_cv: float = 0.25                 # Log-normal travel-time jitter CV around empirical mean
    min_dur_min: int = 2                 # Minimum trip duration (minutes)
    max_dur_min: int = 58                # Maximum tracked intra-hour/next-hour ring buffer duration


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
            # Walking spillover candidate table: store up to 600m; runtime filters dynamically by cfg.walk_rmax_m
            w_mask = dists <= 600.0
            self.walk_nn_idx.append(order[w_mask])
            self.walk_nn_dist.append(dists[w_mask])
            # Full-destination bike detour: all other stations sorted by V2 distance
            self.bike_nn_idx.append(order[:-1])  # exclude self (inf at end)
            self.bike_nn_dist.append(dists[:-1])

        # 4. Calibrate empirical OD travel times strictly from train_2024 (zero 2025 leakage!)
        self.dur_mean_min: np.ndarray = self._load_train2024_travel_times()
        # Base distance mode-choice probability p_0(d) for human-to-bike mode choice
        # Short walks < 150m favor walking; 400m-2000m favor YouBike; outside ~1800m
        self.base_mode_prob_internal: np.ndarray = self._compute_distance_mode_prob(self.d_human_m)
        self.base_mode_prob_outside: float = float(self._compute_distance_mode_prob(np.array([1800.0]))[0])

    @staticmethod
    def _compute_distance_mode_prob(dist_m: np.ndarray) -> np.ndarray:
        """
        Realistic urban distance-dependent YouBike mode-choice share p_0(d) in [0.15, 0.65]:
          - Very short (< 200m): walking dominates (~0.18-0.25)
          - Sweet spot (500m-1800m): YouBike peaks (~0.55-0.62)
          - Longer (> 2500m): MRT/bus compete (~0.42)
        """
        d = np.maximum(np.asarray(dist_m, dtype=np.float64), 10.0)
        # Smooth unimodal utility curve peaking around 950m
        x = np.log(d / 950.0)
        p = 0.20 + 0.42 * np.exp(-0.5 * (x / 1.15) ** 2)
        return np.clip(p, 0.15, 0.65).astype(np.float32)

    def _load_train2024_travel_times(self) -> np.ndarray:
        """Aggregate train_2024 empirical OD travel durations into compact (123, 123) float32."""
        tt_path = self.kit_proc / "youbike_transition" / "od_travel_time.parquet"
        S = self.n_stations
        # Fallback physics prior: 12 km/h (200 m/min) + 1.5 min docking overhead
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
            prior_w = 5.0  # Empirical Bayes shrinkage toward V2 distance prior for rare pairs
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
        """
        Expected YouBike mode-choice share bar_p(i, h) across origin i's destination mix
        given rainfall and fare multiplier. Strictly positive in [0.05, 0.90].
        """
        S = self.n_stations
        p_int = np.sum(P_od_h[:, :S] * self.base_mode_prob_internal, axis=1)
        p_out = P_od_h[:, S] * self.base_mode_prob_outside
        p0 = p_int + p_out
        rain_factor = math.exp(-cfg.rain_mode_gamma * math.log1p(max(float(rain_mm), 0.0)))
        return np.clip(p0 * rain_factor * cfg.fare_mode_mult, 0.05, 0.90).astype(np.float64)


# ---------------------------------------------------------------------------
# Pre-Generated Per-Day CRN Exogenous Event Tape (Compact ~10 MB for R=30!)
# ---------------------------------------------------------------------------

@dataclass
class DayCRNTape:
    """
    Bit-exact Common Random Numbers (CRN) exogenous human-mobility & defect tape
    for R independent replications of one 24-hour day across 123 stations.
    Shared unchanged across ALL competing policies/models on the same (world, day).
    """
    R: int
    S: int
    # CSR-indexed by minute t in 0..1439
    min_ptr: np.ndarray          # (1441,) int32
    r_idx: np.ndarray            # (K,) int16
    orig_i: np.ndarray           # (K,) int16
    dest_j: np.ndarray           # (K,) int16 (0..122 internal, 123=區外)
    dur_min: np.ndarray          # (K,) int16
    flags: np.ndarray            # (K,) uint8 bitmask:
                                 #   bit0(1): prefers ebike when gen>0
                                 #   bit1(2): refuses ebike when gen==0
                                 #   bit2(4): mechanical defect triggers
                                 #   bit3(8): defect discovered immediately at origin
    u_walk: np.ndarray           # (K,) float32 in [0, 1)
    # Exogenous outside arrivals (minute, R, S) stored compactly as uint8
    out_gen: np.ndarray          # (1440, R, S) uint8
    out_ebike: np.ndarray        # (1440, R, S) uint8
    # Type-A hourly dock lockup uniform draws (24, R, S) float32
    u_lock: np.ndarray           # (24, R, S) float32
    # Exogenous human-layer accounting (for people-first transparency!)
    total_human_trips: np.ndarray    # (R,) int64
    total_non_riders: np.ndarray     # (R,) int64
    total_youbike_riders: np.ndarray # (R,) int64
    total_outside_arrivals: np.ndarray  # (R,) int64


# ---------------------------------------------------------------------------
# Rider-Driven Physical World Simulator
# ---------------------------------------------------------------------------

class RiderDrivenWorldSimulator:
    """
    First-Principles Rider-Driven Non-Homogeneous Open-Network Simulator.
    Supports both single-rep (R=1, e.g. 365-day Year 1 Digital Twin) and
    vectorized multi-rep CRN batches (e.g. R=30 replications in Stage C).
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
        Generate bit-exact per-rider CRN exogenous event tape for R independent
        streams (`len(rngs) == R`) over one 24-hour day (1440 minutes).

        When `exact_count_replay=True` (World W0_Real2025_Replay):
          Hourly YouBike arrival counts equal exact integer `round(lam_star_24xS)`
          and outside inflows equal exact integer `round(mu_out_24xS)`, randomly
          allocated across minutes inside each hour using each rep's stream.
        Otherwise (Worlds W1-W4 and Digital Twin):
          Exogenous human trips arrive via NB2 overdispersed intensity -> filtered
          by distance/rain/fare mode-choice Bernoulli draw -> YouBike riders!
        """
        R = len(rngs)
        S = self.net.n_stations
        lam_arr = np.maximum(np.nan_to_num(np.asarray(lam_star_24xS, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        mu_o_arr = np.maximum(np.nan_to_num(np.asarray(mu_out_24xS, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        rain_arr = np.maximum(np.nan_to_num(np.asarray(rain_24, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        alpha_arr = np.maximum(np.nan_to_num(np.asarray(nb2_alpha_24, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) * cfg.nb2_alpha_mult, 0.0)

        # Select intra-hour minute kernels (campus vs perimeter)
        use_bells = cfg.use_bell_waves and is_weekday and is_semester
        k_camp = NTU_BELL_KERNEL if use_bells else UNIFORM_MINUTE_KERNEL
        k_peri = PERIMETER_WAVE_KERNEL if use_bells else UNIFORM_MINUTE_KERNEL
        is_camp = self.net.is_campus

        # Precompute OD CDFs per hour for fast vectorized inverse-CDF destination sampling
        # Shape: (24, S, S+1)
        P_cdf = np.cumsum(P_od_24xSxD, axis=2)
        P_cdf[:, :, -1] = 1.0

        # Allocate per-minute buckets
        out_gen = np.zeros((1440, R, S), dtype=np.uint8)
        out_ebike = np.zeros((1440, R, S), dtype=np.uint8)
        u_lock = np.empty((24, R, S), dtype=np.float32)

        tot_human = np.zeros(R, dtype=np.int64)
        tot_non_riders = np.zeros(R, dtype=np.int64)
        tot_riders = np.zeros(R, dtype=np.int64)
        tot_out_arr = np.zeros(R, dtype=np.int64)

        # Collect riders per hour first, then sort once by minute (fast & tiny RAM!)
        chunk_min: list[np.ndarray] = []
        chunk_r: list[np.ndarray] = []
        chunk_i: list[np.ndarray] = []
        chunk_j: list[np.ndarray] = []
        chunk_dur: list[np.ndarray] = []
        chunk_flg: list[np.ndarray] = []
        chunk_uw: list[np.ndarray] = []

        # Base mode-choice ratios for human-layer accounting
        # Note: in W4 where fare_mode_mult < 1.0, human demand stays at baseline (fare_mult=1.0),
        # while rider mode choice shrinks by fare_mode_mult!
        cfg_base_fare = WorldConfig(**{**cfg.__dict__, "fare_mode_mult": 1.0})

        eb_share = cfg.ebike_share if cfg.enable_ebike else 0.0
        p_eb_pref = cfg.p_ebike_pref if cfg.enable_ebike else 0.0
        p_eb_ref = cfg.p_ebike_refusal if cfg.enable_ebike else 0.0
        a_brk = cfg.a_broken
        p_brk_orig = cfg.p_broken_origin
        dur_mat = self.net.dur_mean_min

        for h in range(24):
            lam_h = lam_arr[h]       # (S,)
            mu_o_h = mu_o_arr[h]     # (S,)
            alpha_h = float(alpha_arr[h])
            p_mode_base = self.net.station_hour_mode_prob(P_od_24xSxD[h], rain_arr[h], cfg_base_fare)
            p_mode_actual = np.clip(p_mode_base * cfg.fare_mode_mult, 0.02, 0.95)
            # Exogenous human demand intensity (independent of fare policy!)
            lam_human_h = lam_h / np.maximum(p_mode_base, 0.05)

            cdf_camp_h = np.cumsum(k_camp[h])
            cdf_camp_h[-1] = 1.0
            cdf_peri_h = np.cumsum(k_peri[h])
            cdf_peri_h[-1] = 1.0

            # Draw all R reps for hour h using each rep's strictly independent RNG
            for r in range(R):
                rng = rngs[r]
                u_lock[h, r] = rng.random(S, dtype=np.float32)

                if exact_count_replay:
                    n_riders_s = np.rint(lam_h).astype(np.int32)
                    n_human_s = np.rint(n_riders_s / np.maximum(p_mode_actual, 0.05)).astype(np.int32)
                    n_human_s = np.maximum(n_human_s, n_riders_s)
                    n_out_s = np.rint(mu_o_h).astype(np.int32)
                else:
                    # NB2 Gamma-Poisson overdispersion in exogenous human mobility
                    if alpha_h > 1e-6:
                        k_shape = 1.0 / alpha_h
                        z_rent = rng.gamma(shape=k_shape, scale=alpha_h, size=S)
                        z_out = rng.gamma(shape=k_shape, scale=alpha_h, size=S)
                    else:
                        z_rent = 1.0
                        z_out = 1.0
                    # Step 1: Exogenous humans arrive on the map
                    n_human_s = rng.poisson(np.maximum(lam_human_h * z_rent, 0.0)).astype(np.int32)
                    # Step 2: Mode-choice filter (human -> YouBike rider vs walk/bus)
                    n_riders_s = rng.binomial(n_human_s, p_mode_actual).astype(np.int32)
                    # Outside YouBike inflows (also subject to fare_mode_mult)
                    n_out_s = rng.poisson(np.maximum(mu_o_h * cfg.fare_mode_mult * z_out, 0.0)).astype(np.int32)

                tot_human[r] += int(np.sum(n_human_s))
                tot_riders[r] += int(np.sum(n_riders_s))
                tot_non_riders[r] += int(np.sum(n_human_s - n_riders_s))
                tot_out_arr[r] += int(np.sum(n_out_s))

                # Place outside arrivals into minute buckets
                tot_o = int(np.sum(n_out_s))
                if tot_o > 0:
                    o_stns = np.repeat(np.arange(S, dtype=np.int16), n_out_s)
                    # Outside arrivals follow damped perimeter timing
                    u_m_o = rng.random(tot_o)
                    m_o = np.searchsorted(cdf_peri_h, u_m_o).astype(np.int32)
                    m_o = np.minimum(m_o, 59) + h * 60
                    if eb_share > 0.0:
                        is_eb_o = rng.random(tot_o) < eb_share
                        if np.any(~is_eb_o):
                            np.add.at(out_gen, (m_o[~is_eb_o], r, o_stns[~is_eb_o]), 1)
                        if np.any(is_eb_o):
                            np.add.at(out_ebike, (m_o[is_eb_o], r, o_stns[is_eb_o]), 1)
                    else:
                        np.add.at(out_gen, (m_o, r, o_stns), 1)

                # Generate individual riders for hour h, rep r
                tot_k = int(np.sum(n_riders_s))
                if tot_k == 0:
                    continue
                orig_k = np.repeat(np.arange(S, dtype=np.int16), n_riders_s)
                camp_k = is_camp[orig_k]
                u_m = rng.random(tot_k)
                m_k = np.empty(tot_k, dtype=np.int16)
                if np.any(camp_k):
                    m_k[camp_k] = np.minimum(np.searchsorted(cdf_camp_h, u_m[camp_k]), 59)
                if np.any(~camp_k):
                    m_k[~camp_k] = np.minimum(np.searchsorted(cdf_peri_h, u_m[~camp_k]), 59)
                m_k = (m_k + h * 60).astype(np.int16)

                # Vectorized destination draw from P_cdf[h, orig_k, :]
                u_d = rng.random(tot_k)
                # Fast vectorized searchsorted per row using broadcasting only on active origins
                dest_k = np.empty(tot_k, dtype=np.int16)
                # Group by origin station (already contiguous because of np.repeat!)
                pos = 0
                for i_s in np.flatnonzero(n_riders_s > 0):
                    cnt = int(n_riders_s[i_s])
                    dest_k[pos:pos + cnt] = np.minimum(
                        np.searchsorted(P_cdf[h, i_s], u_d[pos:pos + cnt]), S
                    )
                    pos += cnt

                # Trip durations (internal trips only; outside trips dur=0)
                dur_k = np.zeros(tot_k, dtype=np.int16)
                is_int = dest_k < S
                if np.any(is_int):
                    mean_d = dur_mat[orig_k[is_int], dest_k[is_int]].astype(np.float64)
                    if cfg.dur_cv > 1e-6:
                        sig = math.sqrt(math.log1p(cfg.dur_cv ** 2))
                        mu_ln = -0.5 * sig * sig
                        jitter = np.exp(rng.normal(mu_ln, sig, size=mean_d.shape[0]))
                        d_draw = np.rint(mean_d * jitter).astype(np.int16)
                    else:
                        d_draw = np.rint(mean_d).astype(np.int16)
                    dur_k[is_int] = np.clip(d_draw, cfg.min_dur_min, cfg.max_dur_min)

                # Compact 4-bit behavior/defect flags + walking uniform
                # Fix #3: E-bike preference (12%) and refusal (80%) are strictly mutually exclusive on one draw u_eb!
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

                chunk_min.append(m_k)
                chunk_r.append(np.full(tot_k, r, dtype=np.int16))
                chunk_i.append(orig_k)
                chunk_j.append(dest_k)
                chunk_dur.append(dur_k)
                chunk_flg.append(flg_k)
                chunk_uw.append(uw_k)

        if chunk_min:
            all_min = np.concatenate(chunk_min)
            all_r = np.concatenate(chunk_r)
            all_i = np.concatenate(chunk_i)
            all_j = np.concatenate(chunk_j)
            all_dur = np.concatenate(chunk_dur)
            all_flg = np.concatenate(chunk_flg)
            all_uw = np.concatenate(chunk_uw)
            # Stable sort by minute t in 0..1439
            order = np.argsort(all_min, kind="mergesort")
            all_min = all_min[order]
            all_r = all_r[order]
            all_i = all_i[order]
            all_j = all_j[order]
            all_dur = all_dur[order]
            all_flg = all_flg[order]
            all_uw = all_uw[order]
            counts_min = np.bincount(all_min, minlength=1440)
            min_ptr = np.zeros(1441, dtype=np.int32)
            np.cumsum(counts_min, out=min_ptr[1:])
        else:
            min_ptr = np.zeros(1441, dtype=np.int32)
            all_r = np.zeros(0, dtype=np.int16)
            all_i = np.zeros(0, dtype=np.int16)
            all_j = np.zeros(0, dtype=np.int16)
            all_dur = np.zeros(0, dtype=np.int16)
            all_flg = np.zeros(0, dtype=np.uint8)
            all_uw = np.zeros(0, dtype=np.float32)

        return DayCRNTape(
            R=R,
            S=S,
            min_ptr=min_ptr,
            r_idx=all_r,
            orig_i=all_i,
            dest_j=all_j,
            dur_min=all_dur,
            flags=all_flg,
            u_walk=all_uw,
            out_gen=out_gen,
            out_ebike=out_ebike,
            u_lock=u_lock,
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
        force_exact_loop: bool = False,
        verify_mass_balance: bool = True,
    ) -> dict[str, Any]:
        """
        Execute one 24-hour physical day across all R CRN replications in `tape`.

        Parameters
        ----------
        tape : DayCRNTape
            Pre-generated exogenous CRN rider & outside arrival tape.
        C_eff_S : (S,) int32
            Usable dock capacity per station.
        init_stock_S : (S,) or (R, S) int32
            Initial total bikes at minute 00:00 (0 broken bikes; ebike share applied).
        cfg : WorldConfig
            World physics parameters.
        rebalance_targets : dict[hour -> (S,) int32], optional
            Operator rebalancing target stock vector at specified trigger hours (e.g. {7, 12, 16}).
        safe_intervals : dict[hour -> (l_lo (S,), l_hi (S,))], optional
            When provided for a trigger hour (Liang Safe-Interval Trigger), the operator ONLY
            touches stations whose current usable stock lies strictly outside [l_lo, l_hi]
            (or has broken bikes), scaling excess/deficit across touched stations to preserve
            exact fleet budget!
        collect_hourly_observables : bool
            If True (used in Stage B Year-1/Year-2 Digital Twin), emit exact TDX + ticket
            observable arrays of shape (24, R, S): y_rent_obs, y_ret_obs, trough_bikes,
            minutes_empty, minutes_full, minutes_at_trough, I_start, C_eff, n_updates.
        force_exact_loop : bool
            If True, disable vectorized interior fast-path (used in unit tests to verify
            bit-exact equivalence between fast-path and pure rider-by-rider loop!).
        verify_mass_balance : bool
            Assert exact global integer bike conservation at end of day.
        """
        R = tape.R
        S = tape.S
        C_eff = np.maximum(np.asarray(C_eff_S, dtype=np.int32), 1)
        C_2d = np.broadcast_to(C_eff[None, :], (R, S))

        # Initialize 4 physical compartments (00:00 starts clean after overnight maintenance)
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

        # In-transit ring buffer (horizon 64 minutes > max_dur_min=58)
        RING = 64
        arr_gen = np.zeros((RING, R, S), dtype=np.int32)
        arr_ebike = np.zeros((RING, R, S), dtype=np.int32)
        arr_mech = np.zeros((RING, R, S), dtype=np.int32)

        # Daily per-(R, S) regret & operational accumulators
        lost_rent = np.zeros((R, S), dtype=np.int32)
        lost_ret = np.zeros((R, S), dtype=np.int32)
        walk_count = np.zeros((R, S), dtype=np.int32)          # Successful walk-to-neighbor rentals
        wasted_walk_count = np.zeros((R, S), dtype=np.int32)   # Wasted walks (neighbor had only n_mech or origin defect)
        walk_regret = np.zeros((R, S), dtype=np.float64)       # Charged on ALL walks (successful + wasted!)
        ride_detour_regret = np.zeros((R, S), dtype=np.float64)
        ebike_refusals = np.zeros(R, dtype=np.int64)
        broken_origin_retries = np.zeros(R, dtype=np.int64)
        broken_dest_flips = np.zeros(R, dtype=np.int64)
        broken_lock_events = np.zeros(R, dtype=np.int64)
        broken_cleared_total = np.zeros(R, dtype=np.int64)

        # Physical effort diagnostics (NO monetary truck cost!)
        phys_bikes_moved = np.zeros(R, dtype=np.float64)
        stations_touched = np.zeros(R, dtype=np.int64)

        # Exact mass-balance trackers
        exits_to_outside = np.zeros(R, dtype=np.int64)
        entries_from_outside = np.zeros(R, dtype=np.int64)
        unrouted_full_exits = np.zeros(R, dtype=np.int64)
        net_truck_delta = np.zeros(R, dtype=np.int64)
        completed_rentals = np.zeros((R, S), dtype=np.int32)
        completed_returns = np.zeros((R, S), dtype=np.int32)

        # Optional hourly TDX + ticket observable buffers
        if collect_hourly_observables:
            obs_y_rent = np.zeros((24, R, S), dtype=np.int32)
            obs_y_ret = np.zeros((24, R, S), dtype=np.int32)
            obs_I_start = np.zeros((24, R, S), dtype=np.int32)
            obs_trough = np.zeros((24, R, S), dtype=np.int32)
            obs_min_empty = np.zeros((24, R, S), dtype=np.float32)
            obs_min_full = np.zeros((24, R, S), dtype=np.float32)
            obs_min_at_trough = np.zeros((24, R, S), dtype=np.float32)
            poll_step = max(int(cfg.tdx_poll_step_min), 1)
            n_polls_hr = 60 // poll_step
            poll_buf = np.empty((n_polls_hr, R, S), dtype=np.int32)
            poll_full_buf = np.empty((n_polls_hr, R, S), dtype=np.bool_)
        else:
            poll_step = 5
            n_polls_hr = 12

        # Flat views for ultra-fast vectorized indexing
        n_gen_f = n_gen.ravel()
        n_ebike_f = n_ebike.ravel()
        n_lock_f = n_lock.ravel()
        n_mech_f = n_mech.ravel()
        comp_rent_f = completed_rentals.ravel()

        rebal_dict = {} if rebalance_targets is None else rebalance_targets
        safe_dict = {} if safe_intervals is None else safe_intervals
        walk_nn_idx = self.net.walk_nn_idx
        walk_nn_dist = self.net.walk_nn_dist
        bike_nn_idx = self.net.bike_nn_idx
        bike_nn_dist = self.net.bike_nn_dist
        walk_scale = float(cfg.walk_scale_m)
        walk_rmax = float(cfg.walk_rmax_m)
        w_D_nospill = float(cfg.w_D)
        detour_scale = float(cfg.w_D) / V2_ASYM_WD_REF
        tot_C_cap = int(np.sum(C_eff))
        p_lock_hr = float(cfg.p_lock_scale * cfg.a_broken)
        enable_spill = bool(cfg.enable_spillover)
        overnight_hrs = set(cfg.overnight_sweep_hours)

        min_ptr = tape.min_ptr
        r_idx_all = tape.r_idx
        orig_all = tape.orig_i
        dest_all = tape.dest_j
        dur_all = tape.dur_min
        flg_all = tape.flags
        uw_all = tape.u_walk
        out_gen_all = tape.out_gen
        out_eb_all = tape.out_ebike
        u_lock_all = tape.u_lock

        for t in range(1440):
            h = t // 60
            m = t - h * 60
            slot = t & 63

            # ----------------------------------------------------------------
            # A. Hour-Boundary Overnight Maintenance & Operator Rebalancing
            # ----------------------------------------------------------------
            if m == 0:
                if collect_hourly_observables:
                    hour_rent_acc = np.zeros((R, S), dtype=np.int32)
                    hour_ret_acc = np.zeros((R, S), dtype=np.int32)
                    obs_I_start[h] = n_gen + n_ebike + n_mech

                # 1. Overnight maintenance sweep (00:00 and 06:00): zero cross-day broken persistence!
                if h in overnight_hrs:
                    brk = n_lock + n_mech
                    if np.any(brk > 0):
                        broken_cleared_total += brk.sum(axis=1, dtype=np.int64)
                        # Swap broken bikes 1-for-1 with healthy bikes (exact mass conservation!)
                        add_eb = np.rint(brk * eb_share).astype(np.int32) if eb_share > 0.0 else 0
                        n_ebike += add_eb
                        n_gen += (brk - add_eb)
                        n_lock.fill(0)
                        n_mech.fill(0)

                # 2. Scheduled Operator Rebalancing Trigger (Fix #4 Unified Live-Fleet Cap & Fix #5 Strict TDX-Visible Trigger)
                if h in rebal_dict:
                    x_tgt = np.clip(np.asarray(rebal_dict[h], dtype=np.int32), 0, C_eff)
                    B_nom = int(np.sum(x_tgt))
                    # Exact live in-transit bikes per replication at trigger minute (prevent double-injecting road bikes!)
                    in_transit_now = (
                        arr_gen.sum(axis=(0, 2), dtype=np.int64)
                        + arr_ebike.sum(axis=(0, 2), dtype=np.int64)
                        + arr_mech.sum(axis=(0, 2), dtype=np.int64)
                    )
                    # TDX-visible quantities ONLY (operator CANNOT remotely see flipped saddles n_mech!)
                    tdx_rent = n_gen + n_ebike + n_mech
                    old_tot = tdx_rent + n_lock
                    old_brk = n_lock + n_mech
                    x_new = old_tot.copy()

                    if h in safe_dict:
                        # Liang Safe-Interval Trigger: strictly TDX-visible trigger (tdx_rent, old_tot, n_lock > 0)
                        l_lo_h, l_hi_h = safe_dict[h]
                        outside_iv = (tdx_rent < l_lo_h[None, :]) | (old_tot > l_hi_h[None, :]) | (n_lock > 0)
                        for r in range(R):
                            tm = outside_iv[r]
                            if not np.any(tm):
                                continue
                            # Unified Open-Network Live-Fleet Cap: total docked + in_transit == B_nom
                            B_dock_r = int(np.clip(B_nom - int(in_transit_now[r]), 0, tot_C_cap))
                            untouched_docked = int(np.sum(old_tot[r, ~tm]))
                            budget_t = int(np.clip(B_dock_r - untouched_docked, 0, int(np.sum(C_eff[tm]))))
                            x_new[r, tm] = _scale_int_alloc_1d(x_tgt[tm].astype(np.float64), C_eff[tm], budget_t)
                        touched_mask = outside_iv
                    else:
                        # Point-Target Reset: IDENTICAL Open-Network Live-Fleet Cap B_dock_r = max(0, B_nom - in_transit)!
                        for r in range(R):
                            B_dock_r = int(np.clip(B_nom - int(in_transit_now[r]), 0, tot_C_cap))
                            x_new[r] = _scale_int_alloc_1d(x_tgt.astype(np.float64), C_eff, B_dock_r)
                        # Strict TDX-visible dispatch trigger: NEVER dispatch solely on invisible n_mech!
                        touched_mask = (x_new != old_tot) | (n_lock > 0)

                    # Apply rebalancing & opportunistic on-site clearance of BOTH n_lock and n_mech at touched stations
                    delta = x_new - old_tot
                    net_truck_delta += delta.sum(axis=1, dtype=np.int64)
                    # Exact physical moves: max(pos_moves, neg_moves) + extra 1-for-1 broken swaps not covered by removals
                    pos_moves = np.maximum(delta, 0).sum(axis=1, dtype=np.float64)
                    neg_moves = np.maximum(-delta, 0).sum(axis=1, dtype=np.float64)
                    extra_brk_swaps = np.where(
                        touched_mask, np.maximum(0, old_brk - np.maximum(-delta, 0)), 0
                    ).sum(axis=1, dtype=np.float64)
                    phys_bikes_moved += np.maximum(pos_moves, neg_moves) + extra_brk_swaps
                    stations_touched += touched_mask.sum(axis=1, dtype=np.int64)
                    cleared_here = np.where(touched_mask, old_brk, 0)
                    broken_cleared_total += cleared_here.sum(axis=1, dtype=np.int64)

                    # Reconstruct clean healthy/ebike compartments at touched stations
                    if eb_share > 0.0:
                        new_eb = np.minimum(np.rint(x_new * eb_share).astype(np.int32), x_new)
                    else:
                        new_eb = np.zeros((R, S), dtype=np.int32)
                    new_gen = x_new - new_eb

                    n_gen[:] = np.where(touched_mask, new_gen, n_gen)
                    n_ebike[:] = np.where(touched_mask, new_eb, n_ebike)
                    n_lock[:] = np.where(touched_mask, 0, n_lock)
                    n_mech[:] = np.where(touched_mask, 0, n_mech)

                # 3. Type-A Locked/Unrentable ("暫停營運") hourly dock lockup tick
                if p_lock_hr > 0.0:
                    # Probability at least 1 healthy bike locks at station i: 1 - (1 - p_lock_hr)^n_gen
                    # Exact first-order single-bike lockup (clean, bounded, mass-preserving)
                    p_hit = 1.0 - np.power(1.0 - p_lock_hr, np.maximum(n_gen, 0))
                    locks = ((u_lock_all[h] < p_hit) & (n_gen > 0)).astype(np.int32)
                    if np.any(locks):
                        n_gen -= locks
                        n_lock += locks
                        broken_lock_events += locks.sum(axis=1, dtype=np.int64)

            # ----------------------------------------------------------------
            # B. Process Physical Bike Arrivals at Minute t (Internal + Outside)
            # ----------------------------------------------------------------
            ag = arr_gen[slot] + out_gen_all[t].astype(np.int32)
            ae = arr_ebike[slot] + out_eb_all[t].astype(np.int32)
            am = arr_mech[slot].copy()
            # Clear consumed ring slot immediately
            arr_gen[slot].fill(0)
            arr_ebike[slot].fill(0)
            arr_mech[slot].fill(0)

            entries_from_outside += out_gen_all[t].sum(axis=1, dtype=np.int64) + out_eb_all[t].sum(axis=1, dtype=np.int64)

            a_tot = ag + ae + am
            if np.any(a_tot > 0):
                free_d = C_2d - (n_gen + n_ebike + n_lock + n_mech)
                overflow_mask = a_tot > free_d

                # Fast vectorized path for all non-overflowing cells
                safe_arr = (a_tot > 0) & (~overflow_mask)
                if np.any(safe_arr):
                    n_gen[safe_arr] += ag[safe_arr]
                    n_ebike[safe_arr] += ae[safe_arr]
                    n_mech[safe_arr] += am[safe_arr]
                    completed_returns[safe_arr] += a_tot[safe_arr]
                    if collect_hourly_observables:
                        hour_ret_acc[safe_arr] += a_tot[safe_arr]

                # Exact full-destination detour handling for overflowing cells (2-pass:
                # Pass 1 docks primary arrivals up to live free docks; Pass 2 detours overflow)
                if np.any(overflow_mask):
                    ov_r, ov_j = np.nonzero(overflow_mask)
                    pending_detours: list[tuple[int, int, int, int, int]] = []
                    for idx_o in range(ov_r.shape[0]):
                        r = int(ov_r[idx_o])
                        j = int(ov_j[idx_o])
                        cg = int(ag[r, j])
                        ce = int(ae[r, j])
                        cm = int(am[r, j])
                        fd = max(0, int(C_eff[j]) - int(n_gen[r, j] + n_ebike[r, j] + n_lock[r, j] + n_mech[r, j]))
                        dock_g = min(cg, fd)
                        fd -= dock_g
                        dock_e = min(ce, fd)
                        fd -= dock_e
                        dock_m = min(cm, fd)
                        fd -= dock_m
                        docked = dock_g + dock_e + dock_m
                        if docked > 0:
                            n_gen[r, j] += dock_g
                            n_ebike[r, j] += dock_e
                            n_mech[r, j] += dock_m
                            completed_returns[r, j] += docked
                            if collect_hourly_observables:
                                hour_ret_acc[r, j] += docked
                        rem_g = cg - dock_g
                        rem_e = ce - dock_e
                        rem_m = cm - dock_m
                        if rem_g + rem_e + rem_m > 0:
                            pending_detours.append((r, j, rem_g, rem_e, rem_m))

                    for r, j, rem_g, rem_e, rem_m in pending_detours:
                        n_ov = rem_g + rem_e + rem_m
                        lost_ret[r, j] += n_ov

                        # Each overflowing rider holds a physical bike and CANNOT abandon it!
                        if enable_spill:
                            nn_j = bike_nn_idx[j]
                            nn_d = bike_nn_dist[j]
                            for b_type, cnt_b in ((0, rem_g), (1, rem_e), (2, rem_m)):
                                for _ in range(cnt_b):
                                    docked_alt = False
                                    for k_n in range(nn_j.shape[0]):
                                        jp = int(nn_j[k_n])
                                        if (n_gen[r, jp] + n_ebike[r, jp] + n_lock[r, jp] + n_mech[r, jp]) < C_eff[jp]:
                                            if b_type == 0:
                                                n_gen[r, jp] += 1
                                            elif b_type == 1:
                                                n_ebike[r, jp] += 1
                                            else:
                                                n_mech[r, jp] += 1
                                            completed_returns[r, jp] += 1
                                            if collect_hourly_observables:
                                                hour_ret_acc[r, jp] += 1
                                            ride_detour_regret[r, j] += 1.0 + float(nn_d[k_n]) / walk_scale
                                            docked_alt = True
                                            break
                                    if not docked_alt:
                                        # Entire 123-station network 100% full (only extreme >99% fleet)
                                        ride_detour_regret[r, j] += w_D_nospill
                                        unrouted_full_exits[r] += 1
                        else:
                            # Direct blocking ablation (no spillover): charge w_D & route bike out
                            ride_detour_regret[r, j] += n_ov * w_D_nospill
                            unrouted_full_exits[r] += n_ov

            # ----------------------------------------------------------------
            # C. Process Rider Rental Arrivals at Minute t
            # ----------------------------------------------------------------
            s_ptr = int(min_ptr[t])
            e_ptr = int(min_ptr[t + 1])
            if e_ptr > s_ptr:
                rk = r_idx_all[s_ptr:e_ptr]
                ik = orig_all[s_ptr:e_ptr]
                jk = dest_all[s_ptr:e_ptr]
                dk = dur_all[s_ptr:e_ptr]
                fk = flg_all[s_ptr:e_ptr]
                uk = uw_all[s_ptr:e_ptr]
                n_k = e_ptr - s_ptr

                if not force_exact_loop:
                    cells = rk.astype(np.int32) * S + ik.astype(np.int32)
                    # Fast O(n_k) bincount instead of O(n_k log n_k) np.unique!
                    cell_cnt = np.bincount(cells, minlength=R * S)[cells]
                    # A cell is strictly safe for vectorized interior execution iff:
                    #   n_healthy_gen >= 2 * cell_cnt + 8  (cannot exhaust even with origin retries or same-min walk-ins!)
                    # AND individual rider has NO defect (bit2=0) AND (NO ebike pref (bit0=0) OR n_ebike == 0)
                    safe_cell = n_gen_f[cells] >= (2 * cell_cnt + 8)
                    simple_rider = ((fk & 4) == 0) & (((fk & 1) == 0) | (n_ebike_f[cells] == 0))
                    fast_mask = safe_cell & simple_rider
                else:
                    fast_mask = np.zeros(n_k, dtype=bool)

                if np.any(fast_mask):
                    fc = cells[fast_mask]
                    fr = rk[fast_mask]
                    fj = jk[fast_mask]
                    fd = dk[fast_mask]
                    np.subtract.at(n_gen_f, fc, 1)
                    np.add.at(comp_rent_f, fc, 1)
                    if collect_hourly_observables:
                        np.add.at(hour_rent_acc.ravel(), fc, 1)
                    is_in = fj < S
                    if np.any(is_in):
                        arr_slots = (t + fd[is_in].astype(np.int32)) & 63
                        np.add.at(arr_gen, (arr_slots, fr[is_in], fj[is_in]), 1)
                    if np.any(~is_in):
                        np.add.at(exits_to_outside, fr[~is_in], 1)

                # Exact rider-by-rider boundary/defect/E-bike/spillover path
                slow_idx = np.flatnonzero(~fast_mask)
                if slow_idx.shape[0] > 0:
                    s_rk = rk[slow_idx].tolist()
                    s_ik = ik[slow_idx].tolist()
                    s_jk = jk[slow_idx].tolist()
                    s_dk = dk[slow_idx].tolist()
                    s_fk = fk[slow_idx].tolist()
                    s_uk = uk[slow_idx].tolist()
                else:
                    s_rk = ()
                for idx_loc in range(len(s_rk)):
                    r = s_rk[idx_loc]
                    i = s_ik[idx_loc]
                    j = s_jk[idx_loc]
                    dur = s_dk[idx_loc]
                    fl = s_fk[idx_loc]
                    pref_eb = bool(fl & 1)
                    ref_eb = bool(fl & 2)
                    has_def = bool(fl & 4)
                    orig_def = bool(fl & 8)
                    uw = s_uk[idx_loc]

                    # Helper inline: try renting at station `st`
                    st = i
                    rented = False
                    rented_ebike = False
                    defect_on_arrival = False
                    did_walk = False
                    walk_dist_m = 0.0

                    # Attempt at primary station i (or spillover neighbor i')
                    for attempt_stage in (0, 1):
                        if attempt_stage == 1:
                            # Fix #2: App-visible V2 walking spillover within cfg.walk_rmax_m, excluding self-dest ip==j!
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
                                    continue  # Never walk to own destination j just to rent a loop back to j!
                                # App-visible availability: TDX GeneralBikes = n_gen + n_mech (cannot see flipped saddles!)
                                if (n_gen[r, ip] + n_mech[r, ip]) > 0 or (n_ebike[r, ip] > 0 and not ref_eb):
                                    found_st = ip
                                    found_d = d_kn
                                    break
                            if found_st < 0:
                                break
                            # Walking willingness p_walk(d) = exp(-d / 180m)
                            if uw >= math.exp(-found_d / walk_scale):
                                break
                            st = found_st
                            did_walk = True
                            walk_dist_m = found_d
                            # Charge walking regret immediately (so wasted walks to phantom n_mech still incur walk_regret!)
                            walk_regret[r, i] += walk_dist_m / walk_scale

                        # Check physical bikes at `st`
                        if n_gen[r, st] > 0:
                            if n_ebike[r, st] > 0 and pref_eb:
                                n_ebike[r, st] -= 1
                                rented = True
                                rented_ebike = True
                                break
                            else:
                                # Rent healthy general bike -> check Type-B mechanical defect!
                                n_gen[r, st] -= 1
                                if has_def:
                                    if orig_def:
                                        # Rider discovers defect immediately at origin, returns & flips saddle!
                                        n_mech[r, st] += 1
                                        broken_origin_retries[r] += 1
                                        # Immediately tries another healthy bike at same station `st`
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
                                            # No usable backup bike at `st` -> fall through to spillover/abandon
                                            continue
                                    else:
                                        # Completes trip and flips saddle at destination!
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
                                continue  # Phantom empty! Try spillover or abandon
                            else:
                                n_ebike[r, st] -= 1
                                rented = True
                                rented_ebike = True
                                break
                        else:
                            continue  # Station empty (or only broken bikes)

                    if rented:
                        completed_rentals[r, st] += 1
                        if collect_hourly_observables:
                            hour_rent_acc[r, st] += 1
                        if did_walk:
                            walk_count[r, i] += 1
                        # Dispatch physical bike into network or to 區外
                        if j < S:
                            # If walked to neighbor i', add realistic walking duration (75 m/min) + i'->j ride time
                            d_use = dur
                            if did_walk and st != i:
                                walk_min = int(round(walk_dist_m / 75.0))
                                d_use = int(
                                    np.clip(
                                        round(float(self.net.dur_mean_min[st, j])) + walk_min,
                                        cfg.min_dur_min,
                                        cfg.max_dur_min,
                                    )
                                )
                            arr_slot = (t + d_use) & 63
                            if rented_ebike:
                                arr_ebike[arr_slot, r, j] += 1
                            elif defect_on_arrival:
                                arr_mech[arr_slot, r, j] += 1
                            else:
                                arr_gen[arr_slot, r, j] += 1
                        else:
                            exits_to_outside[r] += 1
                    else:
                        if did_walk:
                            wasted_walk_count[r, i] += 1
                        lost_rent[r, i] += 1

            # ----------------------------------------------------------------
            # D. Observable TDX Snapshot Polling (Blind to Latent State!)
            # ----------------------------------------------------------------
            if collect_hourly_observables and (m % poll_step == 0):
                p_idx = m // poll_step
                # Real Taipei TDX reports:
                #   AvailableRentBikes = n_healthy_gen + n_ebike + n_broken_mech (cannot see flipped saddle!)
                #   AvailableReturnBikes = C_eff - (n_healthy_gen + n_ebike + n_broken_lock + n_broken_mech)
                i_tdx_rent = n_gen + n_ebike + n_mech
                i_tdx_tot = i_tdx_rent + n_lock
                poll_buf[p_idx] = i_tdx_rent
                poll_full_buf[p_idx] = i_tdx_tot >= C_2d

            # End-of-hour observable aggregation
            if collect_hourly_observables and m == 59:
                obs_y_rent[h] = hour_rent_acc
                obs_y_ret[h] = hour_ret_acc
                trough_h = np.min(poll_buf, axis=0)
                obs_trough[h] = trough_h
                obs_min_empty[h] = np.sum(poll_buf == 0, axis=0, dtype=np.float32) * float(poll_step)
                obs_min_full[h] = np.sum(poll_full_buf, axis=0, dtype=np.float32) * float(poll_step)
                obs_min_at_trough[h] = np.sum(poll_buf == trough_h[None, :, :], axis=0, dtype=np.float32) * float(poll_step)

        # --------------------------------------------------------------------
        # E. Exact Global Integer Physical Mass-Conservation Assertion
        # --------------------------------------------------------------------
        end_docked = (n_gen + n_ebike + n_lock + n_mech).sum(axis=1, dtype=np.int64)
        end_in_transit = (arr_gen.sum(axis=(0, 2), dtype=np.int64)
                          + arr_ebike.sum(axis=(0, 2), dtype=np.int64)
                          + arr_mech.sum(axis=(0, 2), dtype=np.int64))
        expected_end = start_fleet + entries_from_outside - exits_to_outside - unrouted_full_exits + net_truck_delta
        mass_balance_err = (end_docked + end_in_transit) - expected_end
        max_mass_err = int(np.max(np.abs(mass_balance_err)))
        if verify_mass_balance:
            assert max_mass_err == 0, f"PHYSICAL MASS BALANCE VIOLATION: max_err={max_mass_err}, errs={mass_balance_err}"

        # Compute per-rep metrics (Fix #3 Dual Symmetric SL w/ zero double-count; Fix #11 w_D-scaled V2 detour)
        tot_lost_rent = lost_rent.sum(axis=1, dtype=np.float64)
        tot_lost_ret = lost_ret.sum(axis=1, dtype=np.float64)
        tot_walk_succ = walk_count.sum(axis=1, dtype=np.float64)
        tot_wasted_walk = wasted_walk_count.sum(axis=1, dtype=np.float64)
        tot_walk_regret = walk_regret.sum(axis=1, dtype=np.float64)
        tot_ride_detour = detour_scale * ride_detour_regret.sum(axis=1, dtype=np.float64)
        tot_regret_v2 = cfg.w_R * tot_lost_rent + tot_walk_regret + tot_ride_detour
        tot_regret_ch3std = cfg.w_R * tot_lost_rent + cfg.w_D * tot_lost_ret

        # Per-station regret for tail-risk & spatial-equity diagnostics: shape (R, S)
        stn_regret_v2 = cfg.w_R * lost_rent.astype(np.float64) + walk_regret + detour_scale * ride_detour_regret
        p95_stn_regret = np.percentile(stn_regret_v2, 95, axis=1)

        # Exact zero-double-count denominator = total rent attempts + total return attempts
        denom_sl = np.maximum(
            completed_rentals.sum(axis=1, dtype=np.float64)
            + tot_lost_rent
            + completed_returns.sum(axis=1, dtype=np.float64)
            + unrouted_full_exits.astype(np.float64),
            1.0,
        )
        # Primary symmetric First-Choice SL (any abandonment, walk-over, or full-dock detour counts as primary failure)
        realizable_sl_pct = 100.0 * np.clip(1.0 - (tot_lost_rent + tot_walk_succ + tot_lost_ret) / denom_sl, 0.0, 1.0)
        # Secondary Trip-Completion SL (only full rental abandonments + unrouted returns)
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
                "y_ret_obs": obs_y_ret,
                "trough_bikes": obs_trough,
                "minutes_empty": obs_min_empty,
                "minutes_full": obs_min_full,
                "minutes_at_trough": obs_min_at_trough,
                "I_start": obs_I_start,
                "C_eff": C_eff.copy(),
                "n_updates": int(n_polls_hr),
            }
        return out


# ---------------------------------------------------------------------------
# Standalone Physics & Bit-Exact Fast-Path Verification Self-Test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    import time

    t0 = time.perf_counter()
    # 1. Kernel normalization check
    assert NTU_BELL_KERNEL.shape == (24, 60)
    assert np.max(np.abs(NTU_BELL_KERNEL.sum(axis=1) - 1.0)) < 1e-12
    assert np.max(np.abs(PERIMETER_WAVE_KERNEL.sum(axis=1) - 1.0)) < 1e-12
    # Verify class-transition concentration on campus peak hours (8..18)
    for h in (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18):
        top25 = float(np.sort(NTU_BELL_KERNEL[h])[-25:].sum())
        assert 0.60 <= top25 <= 0.85, f"Hour {h} top25 mass={top25:.3f} out of [0.60, 0.85]"

    net = NetworkPhysicsData()
    sim = RiderDrivenWorldSimulator(net)
    S = net.n_stations
    assert S == 123

    # Build a synthetic test day with realistic peak rates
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
    cfg = WorldConfig(name="SelfTest_W3", use_bell_waves=True, enable_ebike=True, a_broken=0.005, enable_spillover=True)

    # 2. Generate R=5 CRN reps and verify fast-path == pure exact rider-by-rider loop!
    ss = np.random.SeedSequence(20260401)
    rngs = [np.random.default_rng(s) for s in ss.spawn(5)]
    tape = sim.generate_day_crn_tape(lam_24, mu_o_24, P_24, rain_24, True, True, alpha_24, cfg, rngs)

    init_stock = np.rint(net.cap_ref * 0.335).astype(np.int32)
    rebal = {7: init_stock.copy(), 12: init_stock.copy(), 16: init_stock.copy()}

    res_fast = sim.simulate_day(tape, net.cap_ref, init_stock, cfg, rebalance_targets=rebal, collect_hourly_observables=True, force_exact_loop=False)
    res_slow = sim.simulate_day(tape, net.cap_ref, init_stock, cfg, rebalance_targets=rebal, collect_hourly_observables=True, force_exact_loop=True)

    for k in ("lost_rent", "lost_ret", "walk_spillover_count", "wasted_walk_count", "walk_spillover_regret", "ride_detour_regret", "total_user_regret_v2", "realizable_sl_pct", "trip_completion_sl_pct", "completed_rentals", "completed_returns", "ebike_refusals", "broken_origin_retries", "broken_dest_flips", "broken_cleared_total"):
        diff = float(np.max(np.abs(res_fast[k] - res_slow[k])))
        assert diff < 1e-11, f"Fast vs Slow parity mismatch on {k}: max_diff={diff}"

    # Verify observables match bit-for-bit
    for ok in ("y_rent_obs", "y_ret_obs", "trough_bikes", "minutes_empty", "minutes_full", "minutes_at_trough"):
        odiff = float(np.max(np.abs(res_fast["observables"][ok] - res_slow["observables"][ok])))
        assert odiff == 0.0, f"Observable mismatch on {ok}: {odiff}"

    elapsed = time.perf_counter() - t0
    print(
        f"[ch4_world_physics v2.0 SELF-TEST PASS] {elapsed:.2f}s | S={S} (63 campus, 60 perimeter) | "
        f"mass_err={res_fast['max_mass_balance_err']} | fast==slow exact parity=0.0 | "
        f"mean_regret_v2={res_fast['total_user_regret_v2'].mean():.1f} | "
        f"FirstChoice_SL={res_fast['realizable_sl_pct'].mean():.2f}% | "
        f"TripComp_SL={res_fast['trip_completion_sl_pct'].mean():.2f}% | "
        f"ebike_refusals={res_fast['ebike_refusals'].mean():.1f} | "
        f"broken_cleared={res_fast['broken_cleared_total'].mean():.1f} | "
        f"wasted_walks={res_fast['wasted_walk_count'].mean():.1f}"
    )


if __name__ == "__main__":
    _self_test()
