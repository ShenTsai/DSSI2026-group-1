#!/usr/bin/env python3
"""
Publication-Grade LaTeX-Style Spatial Figures for Chapter 3:
  1. map8_spatial_kernel_heatmap.pdf / .png
     - Single-panel continuous Gaussian kernel traffic-height field H(x)
     - Clean LaTeX serif typography (Songti TC + STIX mathtext), zero HTML-style white boxes
     - Parallel bottom-right 500 m scale bar + horizontal colorbar (transparent background)
     - Minimal scientific distance-decay inset (bottom-left)
  2. map9a_dual_graph_Lgeo.pdf / .png
     - Independent single-panel Geographic Diffusion Graph L_geo (sigma = 320 m)
  3. map9b_dual_graph_Lfunc.pdf / .png
     - Independent single-panel Functional Similarity Graph L_func (tidal polarity)
  4. map10a_bike_network_dijkstra.pdf / .png
     - Independent single-panel Human-Cyclist Dijkstra shortest-path verification
  5. map10b_bike_network_reachability.pdf / .png
     - Independent single-panel Sports Center bike-network reachability field & 2025 cold-start stations

Self-contained (zero pandas dependency): reads station_continuous_features.csv via csv,
panel_minute_floored_2024_2025.parquet via pyarrow, and osm_pbf_cache via mapbox_vector_tile.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import mapbox_vector_tile as mvt
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pyarrow.parquet as pq
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

def _find_project_root(start: Path) -> Path:
    for p in (start.resolve(), *start.resolve().parents):
        if (p / "AGENTS.md").is_file() and (p / "templates").is_dir() and (p / "data" / "processed").is_dir():
            return p
    raise FileNotFoundError("Unable to locate project root (containing AGENTS.md, templates/, and data/processed/).")


MAP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _find_project_root(MAP_DIR)
DERIVED_DIR = PROJECT_ROOT / "data" / "processed" / "demand_modeling"
SPATIAL_DIR = PROJECT_ROOT / "data" / "processed" / "spatial"
OSM_CACHE_DIR = SPATIAL_DIR / "osm_pbf_cache"

SPORTS_CENTER_LAT, SPORTS_CENTER_LON = 25.02166, 121.53608
# Translucent white pill background for map labels — completely avoids PDF Type 0 CJK
# path_effects stroke artifacts under pdf.fonttype=42 across Poppler/XeLaTeX/Preview.
LABEL_BBOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
TIGHT_BBOX = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82)


def setup_latex_style_font() -> str:
    """Configure unified modern sans-serif Traditional Chinese + STIXSans typography.

    Matches generate_report_figures.py (LiHei Pro + STIXSans, pdf.fonttype=42)
    so every spatial map and statistical chart shares identical visual hierarchy.
    Note: PingFang.ttc breaks glyph IDs under matplotlib pdf.fonttype=42; LiHei Pro
    and Heiti TC embed cleanly as Type 0 subsets with crisp Traditional Chinese.
    """
    candidates = [
        "LiHei Pro", "Heiti TC", "Apple LiGothic", "Noto Sans CJK TC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in candidates if n in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, "Helvetica Neue", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.65,
    })
    return chosen


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_projection_and_data():
    """Load 123 stations, daily flow, and exact Mercator pixel framing (2600 x 1772)."""
    TILE, LON_PAD, LAT_PAD, ZOOM = 256, 0.004, 0.0015, 17

    rows = []
    with (DERIVED_DIR / "station_continuous_features.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name = r["station_name_short"]
            if name.startswith("YouBike2.0_"):
                name = name[len("YouBike2.0_"):]
            rows.append({
                "station_id": str(r["station_id"]),
                "name": name,
                "lat": float(r["PositionLat"]),
                "lon": float(r["PositionLon"]),
                "svd_func_1": float(r["svd_func_1"]),
                "svd_func_2": float(r["svd_func_2"]),
                "svd_func_3": float(r["svd_func_3"]),
                "tidal_index_2024": float(r["tidal_index_2024"]),
                "log_wd_we_ratio_2024": float(r["log_wd_we_ratio_2024"]),
            })

    # Compute daily_flow per station from panel parquet via pyarrow
    tbl = pq.read_table(
        DERIVED_DIR / "panel_minute_floored_2024_2025.parquet",
        columns=["station_id", "date", "y_rent", "y_ret"],
    )
    sids_col = tbl["station_id"].to_pylist()
    dates_col = tbl["date"].to_pylist()
    y_rent = tbl["y_rent"].to_numpy(zero_copy_only=False).astype(np.float64)
    y_ret = tbl["y_ret"].to_numpy(zero_copy_only=False).astype(np.float64)
    n_days = len(set(dates_col))
    flow_sum: dict[str, float] = {}
    for sid, yr, yt in zip(sids_col, y_rent, y_ret):
        if math.isfinite(yr) and math.isfinite(yt):
            flow_sum[sid] = flow_sum.get(sid, 0.0) + yr + yt
    for r in rows:
        r["daily_flow"] = flow_sum.get(r["station_id"], 0.0) / max(n_days, 1)

    lats = np.array([r["lat"] for r in rows], dtype=np.float64)
    lons = np.array([r["lon"] for r in rows], dtype=np.float64)
    lon_min, lat_min = float(lons.min()) - LON_PAD, float(lats.min()) - LAT_PAD
    lon_max, lat_max = float(lons.max()) + LON_PAD, float(lats.max()) + LAT_PAD

    def lon_to_x(lon):
        return (np.asarray(lon, dtype=float) + 180.0) / 360.0 * (2 ** ZOOM) * TILE

    def lat_to_y(lat):
        rad = np.radians(np.asarray(lat, dtype=float))
        return (1.0 - np.log(np.tan(rad) + 1.0 / np.cos(rad)) / np.pi) / 2.0 * (2 ** ZOOM) * TILE

    X0, Y0 = float(lon_to_x(lon_min)), float(lat_to_y(lat_max))
    MAP_W = int(round(float(lon_to_x(lon_max)) - X0))
    MAP_H = int(round(float(lat_to_y(lat_min)) - Y0))

    def to_px(lon, lat):
        return lon_to_x(lon) - X0, lat_to_y(lat) - Y0

    def px_to_lonlat(px, py):
        x = np.asarray(px, dtype=float) + X0
        y = np.asarray(py, dtype=float) + Y0
        n = (2 ** ZOOM) * TILE
        lon = x / n * 360.0 - 180.0
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * y / n))))
        return lon, lat

    m_per_px = 156543.03392 * math.cos(math.radians(float(lats.mean()))) / (2 ** ZOOM)
    pxs, pys = to_px(lons, lats)
    for i, r in enumerate(rows):
        r["px"] = float(pxs[i])
        r["py"] = float(pys[i])

    gj = json.loads((SPATIAL_DIR / "ntu_campus_boundary.geojson").read_text(encoding="utf-8"))
    if "features" in gj:
        coords = gj["features"][0]["geometry"]["coordinates"][0]
    elif "geometry" in gj:
        coords = gj["geometry"]["coordinates"][0]
    else:
        coords = gj["coordinates"][0]
    poly_px, poly_py = to_px([c[0] for c in coords], [c[1] for c in coords])

    return rows, (MAP_W, MAP_H, m_per_px, to_px, px_to_lonlat, poly_px, poly_py, coords)


def draw_clean_scalebar(ax, MAP_W: int, MAP_H: int, m_per_px: float,
                        x_right_frac: float = 0.965, y_bottom_frac: float = 0.045,
                        length_m: float = 500.0) -> None:
    """Draw a minimal borderless cartographic scale bar aligned to bottom-right (no white box)."""
    bar_px = length_m / m_per_px
    x1 = MAP_W * x_right_frac
    x0 = x1 - bar_px
    y0 = MAP_H * (1.0 - y_bottom_frac)
    tick_h = 8.0
    # Subtle white halo behind the dark bar for legibility over basemap roads
    ax.plot([x0, x1], [y0, y0], color="white", lw=3.8, alpha=0.85, zorder=9.1, solid_capstyle="butt")
    ax.plot([x0, x1], [y0, y0], color="#1a1a1a", lw=1.6, zorder=9.3, solid_capstyle="butt")
    for xt in (x0, 0.5 * (x0 + x1), x1):
        h = tick_h if xt != 0.5 * (x0 + x1) else tick_h * 0.65
        ax.plot([xt, xt], [y0 - h, y0 + 2], color="white", lw=2.8, alpha=0.85, zorder=9.1)
        ax.plot([xt, xt], [y0 - h, y0 + 2], color="#1a1a1a", lw=1.2, zorder=9.3)
    ax.text(
        0.5 * (x0 + x1), y0 - 11.0, r"$500\,\mathrm{m}$",
        ha="center", va="bottom", fontsize=8.0, color="#1a1a1a",
        zorder=9.5, bbox=TIGHT_BBOX,
    )


def add_borderless_colorbar(fig, cmap, norm, ticks, ticklabels, title: str,
                            left: float = 0.725, bottom: float = 0.050,
                            width: float = 0.240, height: float = 0.017) -> None:
    """Place a sleek horizontal colorbar directly on the map with crisp dark typography."""
    cax = fig.add_axes([left, bottom, width, height])
    cax.set_facecolor("none")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("#222222")
    cb.outline.set_linewidth(0.65)
    cb.set_ticks(ticks)
    cb.set_ticklabels(ticklabels)
    cb.ax.tick_params(labelsize=7.2, length=2.8, width=0.65, pad=2.0, colors="#1a1a1a")
    cb.ax.set_title(title, fontsize=7.8, color="#1a1a1a", pad=4.5, bbox=TIGHT_BBOX)


def make_transparent_thermal_cmap() -> mcolors.LinearSegmentedColormap:
    stops = [
        (0.00, (1.00, 0.99, 0.88, 0.00)),
        (0.08, (1.00, 0.96, 0.72, 0.20)),
        (0.22, (1.00, 0.86, 0.42, 0.42)),
        (0.45, (0.99, 0.60, 0.18, 0.60)),
        (0.70, (0.90, 0.26, 0.12, 0.72)),
        (0.90, (0.68, 0.05, 0.15, 0.80)),
        (1.00, (0.45, 0.00, 0.18, 0.86)),
    ]
    return mcolors.LinearSegmentedColormap.from_list("ntu_thermal", stops, N=256)


def make_opaque_thermal_cmap() -> mcolors.LinearSegmentedColormap:
    stops = [
        (0.00, "#fffde6"),
        (0.15, "#fee999"),
        (0.35, "#fec049"),
        (0.58, "#f56b20"),
        (0.80, "#ce221c"),
        (1.00, "#75002c"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("ntu_thermal_opaque", stops, N=256)


# =============================================================================
# 1. MAP 8: Continuous Spatial Gaussian Kernel Traffic-Height Field (Fig 3.1)
# =============================================================================
def render_map8_spatial_kernel_heatmap(rows: list[dict], meta) -> None:
    MAP_W, MAP_H, m_per_px, to_px, px_to_lonlat, poly_px, poly_py, _ = meta
    base_raw = Image.open(MAP_DIR / "basemap_osm_clean_raw.png").convert("RGBA")

    gx = np.linspace(0, MAP_W, 520)
    gy = np.linspace(0, MAP_H, 355)
    GX, GY = np.meshgrid(gx, gy)
    GLON, GLAT = px_to_lonlat(GX, GY)

    lat_ref = float(np.mean([r["lat"] for r in rows]))
    m_per_deg_lat = 111132.95
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat_ref))

    sigma_heat_m = 165.0
    H_field = np.zeros_like(GX, dtype=np.float64)
    for r in rows:
        if r["daily_flow"] <= 0:
            continue
        dx_m = (GLON - r["lon"]) * m_per_deg_lon
        dy_m = (GLAT - r["lat"]) * m_per_deg_lat
        H_field += r["daily_flow"] * np.exp(-0.5 * (dx_m * dx_m + dy_m * dy_m) / (sigma_heat_m ** 2))

    vmax = float(np.percentile(H_field[H_field > 10], 99.6))
    vmax_round = math.ceil(vmax / 500.0) * 500.0

    DPI = 220
    fig = plt.figure(figsize=(MAP_W / DPI, MAP_H / DPI), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(base_raw, zorder=0)
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(MAP_H, 0)
    ax.set_axis_off()

    # Subtle NTU campus boundary
    ax.plot(poly_px, poly_py, color="#8c6d1f", lw=1.35, ls="--", alpha=0.68, zorder=2.5)

    # Continuous thermal heatmap + elevation isolines
    ax.imshow(
        H_field, extent=(0, MAP_W, MAP_H, 0), origin="upper",
        cmap=make_transparent_thermal_cmap(), vmin=0.0, vmax=vmax_round,
        interpolation="bicubic", zorder=2.0,
    )
    levels = [lv for lv in [600, 1400, 2400, 3600, 4800] if lv < vmax_round * 0.96]
    cs = ax.contour(GX, GY, H_field, levels=levels, colors="#6e160d", linewidths=0.65, alpha=0.42, zorder=2.8)
    ax.clabel(cs, fmt=lambda v: f"{int(v):,}", fontsize=6.5, inline=True, inline_spacing=3)

    # Concentric circles A: NTU Sports Center venue kernel
    sc_px, sc_py = to_px(SPORTS_CENTER_LON, SPORTS_CENTER_LAT)
    teal = "#00695c"
    for r_m, ls, lw, lbl in [
        (150, "-", 1.15, r"$150\,\mathrm{m}$"),
        (300, "--", 1.35, r"$300\,\mathrm{m}$"),
        (600, ":", 1.15, r"$600\,\mathrm{m}$"),
    ]:
        r_px = r_m / m_per_px
        ax.add_patch(Circle((sc_px, sc_py), r_px, facecolor="none", edgecolor=teal, lw=lw, ls=ls, alpha=0.90, zorder=5.0))
        ang = math.radians(-155)
        ax.text(
            sc_px + r_px * math.cos(ang) - 6, sc_py + r_px * math.sin(ang), lbl,
            fontsize=7.3, color=teal, ha="right", va="center", zorder=6.5, bbox=TIGHT_BBOX,
        )
    ax.scatter([sc_px], [sc_py], s=78, marker="*", color=teal, edgecolor="white", lw=0.8, zorder=7.2)
    ax.annotate(
        "臺大綜合體育館\n" + r"$K_{\mathrm{venue}}(d)=e^{-d/300}$",
        xy=(sc_px, sc_py), xytext=(sc_px - 220, sc_py - 295),
        fontsize=7.6, color="#004d40", ha="center",
        arrowprops=dict(arrowstyle="->", color=teal, lw=1.05, connectionstyle="arc3,rad=0.14"),
        zorder=8.0, bbox=LABEL_BBOX,
    )

    # Concentric circles B: MRT Tech Bldg L_geo Gaussian smoothing kernel
    tech = next(r for r in rows if r["name"].startswith("捷運科技大樓站"))
    navy = "#1a3c87"
    for r_m, ls, lw, lbl, ang_deg in [
        (160, "-", 1.10, r"$0.5\sigma$", 32),
        (320, "--", 1.35, r"$1.0\sigma$", 48),
        (640, ":", 1.10, r"$2.0\sigma$", 64),
    ]:
        r_px = r_m / m_per_px
        ax.add_patch(Circle((tech["px"], tech["py"]), r_px, facecolor="none", edgecolor=navy, lw=lw, ls=ls, alpha=0.86, zorder=5.0))
        ang = math.radians(ang_deg)
        ax.text(
            tech["px"] + r_px * math.cos(ang) + 8, tech["py"] + r_px * math.sin(ang), lbl,
            fontsize=7.2, color=navy, ha="left", va="center", zorder=6.5, bbox=TIGHT_BBOX,
        )
    ax.annotate(
        "捷運科技大樓站\n" + r"$W_{\mathrm{geo}}(d)=e^{-\frac{1}{2}(d/320)^2}$",
        xy=(tech["px"], tech["py"]), xytext=(2160, 125),
        fontsize=7.6, color="#102960", ha="center",
        arrowprops=dict(arrowstyle="->", color=navy, lw=1.0, connectionstyle="arc3,rad=0.12"),
        zorder=8.0, bbox=LABEL_BBOX,
    )

    # Plot 123 stations
    pxs = np.array([r["px"] for r in rows])
    pys = np.array([r["py"] for r in rows])
    flows = np.array([r["daily_flow"] for r in rows])
    sizes = 9.0 + 34.0 * np.sqrt(flows / max(float(flows.max()), 1.0))
    ax.scatter(pxs, pys, s=sizes, facecolor="white", edgecolor="#3a1212", lw=0.85, alpha=0.92, zorder=6.0)
    ax.scatter(pxs, pys, s=sizes * 0.34, facecolor="#b71c1c", edgecolor="none", alpha=0.95, zorder=6.2)

    # Minimal borderless haloed labels for key hubs
    hub_labels = [
        ("捷運公館站(2號出口)", "捷運公館站", (-175, 58)),
        ("臺大第一活動中心西南側", "第一活動中心", (70, -34)),
        ("臺大小福樓東側", "小福樓", (-98, -36)),
        ("臺大社科院西側", "社科院", (58, -20)),
        ("臺大男一舍前", "男一舍／長興宿舍", (52, 34)),
        ("臺灣科技大學後門", "臺科大後門", (-175, -52)),
    ]
    by_name = {r["name"]: r for r in rows}
    for st_name, lbl, (dx, dy) in hub_labels:
        r = by_name.get(st_name)
        if r is None:
            continue
        ax.annotate(
            lbl, xy=(r["px"], r["py"]), xytext=(r["px"] + dx, r["py"] + dy),
            fontsize=7.4, color="#260c0c",
            arrowprops=dict(arrowstyle="-", color="#7a1c1c", lw=0.75, alpha=0.75),
            zorder=7.5, bbox=LABEL_BBOX,
        )

    # Bottom-left sleek scientific inset (minimal spines, no bulky card)
    ax_in = fig.add_axes([0.042, 0.062, 0.215, 0.175], facecolor=(1.0, 1.0, 1.0, 0.80))
    d_m = np.linspace(0, 900, 200)
    ax_in.plot(d_m, np.exp(-0.5 * (d_m / 320.0) ** 2), color=navy, lw=1.6, label=r"$W_{\mathrm{geo}}(d)$")
    ax_in.plot(d_m, np.exp(-d_m / 300.0), color=teal, lw=1.45, ls="--", label=r"$K_{\mathrm{venue}}(d)$")
    ax_in.plot(d_m, np.exp(-0.5 * (d_m / 165.0) ** 2), color="#d84315", lw=1.35, ls=":", label=r"$\sigma=165\,\mathrm{m}$")
    ax_in.axvline(320, color=navy, ls=":", lw=0.75, alpha=0.65)
    ax_in.scatter([320], [math.exp(-0.5)], color=navy, s=16, zorder=5)
    ax_in.text(340, 0.62, r"$320\,\mathrm{m}$", fontsize=6.8, color=navy)
    ax_in.set_xlabel(r"$d\;(\mathrm{m})$", fontsize=7.2, labelpad=2)
    ax_in.set_ylabel(r"$W(d)$", fontsize=7.2, labelpad=2)
    ax_in.set_xlim(0, 900)
    ax_in.set_ylim(0, 1.05)
    ax_in.set_xticks([0, 300, 600, 900])
    ax_in.set_yticks([0.0, 0.5, 1.0])
    ax_in.tick_params(labelsize=6.6, length=2.5, width=0.6)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(alpha=0.22, lw=0.5)
    ax_in.legend(fontsize=6.6, loc="upper right", frameon=False, handlelength=1.8)

    # Bottom-right PARALLEL layout: 500 m scale bar directly above horizontal colorbar (NO white box!)
    draw_clean_scalebar(ax, MAP_W, MAP_H, m_per_px, x_right_frac=0.965, y_bottom_frac=0.125)
    ticks = np.linspace(0, vmax_round, 5)
    add_borderless_colorbar(
        fig, make_opaque_thermal_cmap(), mcolors.Normalize(0.0, vmax_round),
        ticks=ticks, ticklabels=[f"{int(v):,}" for v in ticks],
        title=r"$H(x)\;(\mathrm{trips/day})$",
        left=0.725, bottom=0.048, width=0.240, height=0.017,
    )

    out_png = MAP_DIR / "map8_spatial_kernel_heatmap.png"
    out_pdf = MAP_DIR / "map8_spatial_kernel_heatmap.pdf"
    fig.savefig(out_png, dpi=DPI, pad_inches=0.0)
    fig.savefig(out_pdf, dpi=DPI, pad_inches=0.0)
    plt.close(fig)
    print(f"Saved {out_png.name} & {out_pdf.name}")


# =============================================================================
# 2. MAP 9a & 9b: Independent Single-Panel Dual-Graph Laplacians (Fig 3.2 & 3.3)
# =============================================================================
def render_map9_split(rows: list[dict], meta) -> None:
    MAP_W, MAP_H, m_per_px, to_px, px_to_lonlat, _, _, _ = meta
    base_hi = Image.open(MAP_DIR / "basemap_ntu_campus_highlighted.png").convert("RGBA")

    lats = np.array([r["lat"] for r in rows])
    lons = np.array([r["lon"] for r in rows])
    pxs = np.array([r["px"] for r in rows])
    pys = np.array([r["py"] for r in rows])
    flows = np.array([r["daily_flow"] for r in rows])
    dmat = haversine_m(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
    W_geo = np.exp(-0.5 * (dmat / 320.0) ** 2)
    np.fill_diagonal(W_geo, 0.0)

    F = np.array([
        [r["svd_func_1"], r["svd_func_2"], r["svd_func_3"], r["tidal_index_2024"], r["log_wd_we_ratio_2024"]]
        for r in rows
    ], dtype=np.float64)
    sq_f = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=-1)
    W_func = np.exp(-0.5 * sq_f / (1.5 ** 2))
    np.fill_diagonal(W_func, 0.0)

    idx_a = next(i for i, r in enumerate(rows) if r["name"] == "辛亥新生路口東南側")
    idx_b = next(i for i, r in enumerate(rows) if r["name"] == "臺大凝態館南側")
    d_ab = dmat[idx_a, idx_b]
    wg_ab = W_geo[idx_a, idx_b]
    wf_ab = W_func[idx_a, idx_b]
    sz = 14.0 + 52.0 * np.sqrt(flows / max(float(flows.max()), 1.0))
    DPI = 220

    # --- 9a: Geographic Diffusion Graph L_geo ---
    fig = plt.figure(figsize=(MAP_W / DPI, MAP_H / DPI), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(base_hi, zorder=0)
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(MAP_H, 0)
    ax.set_axis_off()

    gx = np.linspace(0, MAP_W, 340)
    gy = np.linspace(0, MAP_H, 232)
    GX, GY = np.meshgrid(gx, gy)
    GLON, GLAT = px_to_lonlat(GX, GY)
    sc_px, sc_py = to_px(SPORTS_CENTER_LON, SPORTS_CENTER_LAT)
    k_sc = np.exp(-haversine_m(GLAT, GLON, SPORTS_CENTER_LAT, SPORTS_CENTER_LON) / 300.0)
    aura_cmap = mcolors.LinearSegmentedColormap.from_list(
        "sc_aura", [
            (0.0, (0.0, 0.55, 0.48, 0.0)), (0.25, (0.0, 0.55, 0.48, 0.13)),
            (0.65, (0.0, 0.48, 0.42, 0.30)), (1.0, (0.0, 0.35, 0.32, 0.48)),
        ]
    )
    ax.imshow(k_sc, extent=(0, MAP_W, MAP_H, 0), origin="upper", cmap=aura_cmap, vmin=0.08, vmax=1.0, zorder=1.8)
    for r_m, ls, lbl in [(300, "--", r"$300\,\mathrm{m}$"), (600, ":", r"$600\,\mathrm{m}$")]:
        r_px = r_m / m_per_px
        ax.add_patch(Circle((sc_px, sc_py), r_px, facecolor="none", edgecolor="#00695c", lw=1.15, ls=ls, alpha=0.82, zorder=2.5))
        ang = math.radians(-115)
        ax.text(sc_px + r_px * math.cos(ang), sc_py + r_px * math.sin(ang) - 6, lbl,
                fontsize=7.2, color="#00695c", ha="right", va="bottom", zorder=6.5, bbox=TIGHT_BBOX)

    segs_g, widths_g, cols_g = [], [], []
    N = len(rows)
    for i in range(N):
        for j in range(i + 1, N):
            w = W_geo[i, j]
            if w >= 0.55:
                segs_g.append([(pxs[i], pys[i]), (pxs[j], pys[j])])
                widths_g.append(0.45 + 1.65 * (w - 0.55) / 0.45)
                cols_g.append((0.02, 0.46, 0.42, 0.14 + 0.50 * (w - 0.55) / 0.45))
    ax.add_collection(LineCollection(segs_g, linewidths=widths_g, colors=cols_g, zorder=3.0))

    ax.scatter(pxs, pys, s=sz, facecolor="#ffffff", edgecolor="#005b4f", lw=0.9, zorder=5.0)
    ax.scatter(pxs, pys, s=sz * 0.34, facecolor="#00796b", edgecolor="none", zorder=5.2)
    ax.scatter([sc_px], [sc_py], s=95, marker="*", color="#004d40", edgecolor="white", lw=0.85, zorder=6.5)

    # Highlight 174 m pair (minimal haloed label, zero box)
    ax.plot([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], color="#c62828", lw=2.6, zorder=6.2)
    ax.scatter([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], s=72, facecolor="#ffeb3b", edgecolor="#b71c1c", lw=1.6, zorder=6.8)
    ax.annotate(
        "辛亥新生路口 — 凝態館南側\n" + rf"$d={d_ab:.0f}\,\mathrm{{m}},\; W_{{\mathrm{{geo}}}}={wg_ab:.2f}$",
        xy=((pxs[idx_a] + pxs[idx_b]) / 2, (pys[idx_a] + pys[idx_b]) / 2),
        xytext=(460, 315), fontsize=7.8, color="#7f1d1d", ha="center",
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.1, connectionstyle="arc3,rad=0.15"),
        zorder=8.5, bbox=LABEL_BBOX,
    )
    ax.annotate(
        "臺大綜合體育館", xy=(sc_px, sc_py), xytext=(sc_px + 225, sc_py - 215),
        fontsize=7.6, color="#004d40", ha="left",
        arrowprops=dict(arrowstyle="->", color="#00695c", lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=8.5, bbox=LABEL_BBOX,
    )
    draw_clean_scalebar(ax, MAP_W, MAP_H, m_per_px, x_right_frac=0.965, y_bottom_frac=0.055)

    for ext in ("png", "pdf"):
        fig.savefig(MAP_DIR / f"map9a_dual_graph_Lgeo.{ext}", dpi=DPI, pad_inches=0.0)
    plt.close(fig)
    print("Saved map9a_dual_graph_Lgeo.png & .pdf")

    # --- 9b: Functional Similarity Graph L_func ---
    fig = plt.figure(figsize=(MAP_W / DPI, MAP_H / DPI), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(base_hi, zorder=0)
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(MAP_H, 0)
    ax.set_axis_off()

    tid = np.array([r["tidal_index_2024"] for r in rows], dtype=np.float64)
    tid_norm = mcolors.TwoSlopeNorm(vmin=-1.8, vcenter=0.0, vmax=1.8)
    tid_cmap = plt.cm.RdBu_r

    hub_mask = (flows > 200) & (np.abs(tid) > 0.60)
    drawn = set()
    for i in np.flatnonzero(hub_mask):
        w_row = W_func[i].copy()
        w_row[~hub_mask] = 0.0
        w_row[tid * tid[i] <= 0] = 0.0
        for j in np.argsort(w_row)[::-1][:2]:
            w = w_row[j]
            if w < 0.60:
                continue
            key = (min(i, j), max(i, j))
            if key in drawn:
                continue
            drawn.add(key)
            col = "#c62828" if tid[i] > 0 else "#1565c0"
            rad = 0.16 if (i + j) % 2 == 0 else -0.16
            ax.add_patch(FancyArrowPatch(
                (pxs[i], pys[i]), (pxs[j], pys[j]),
                connectionstyle=f"arc3,rad={rad}", arrowstyle="-",
                color=col, linewidth=0.8 + 1.4 * (w - 0.60) / 0.40,
                alpha=0.28 + 0.42 * (w - 0.60) / 0.40, zorder=3.2,
            ))

    ax.scatter(pxs, pys, s=sz * 1.08, facecolor=tid_cmap(tid_norm(tid)), edgecolor="#222222", lw=0.75, zorder=5.5)

    # Disconnected 174 m pair (clean minimal haloed annotation)
    ax.plot([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], color="#333333", lw=1.2, ls=":", zorder=6.0)
    mid_x, mid_y = (pxs[idx_a] + pxs[idx_b]) / 2, (pys[idx_a] + pys[idx_b]) / 2
    ax.scatter([mid_x], [mid_y], s=92, marker="X", color="#111111", edgecolor="white", lw=0.75, zorder=7.2)
    ax.scatter(
        [pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], s=92,
        facecolor=[tid_cmap(tid_norm(tid[idx_a])), tid_cmap(tid_norm(tid[idx_b]))],
        edgecolor="#ffeb3b", lw=2.0, zorder=7.0,
    )
    ax.annotate(
        "辛亥新生路口" + rf" ($+0.87$) vs. 凝態館南側 ($-0.79$)" + "\n" + rf"$W_{{\mathrm{{func}}}}={wf_ab:.2f}\approx 0$",
        xy=(mid_x, mid_y), xytext=(490, 295),
        fontsize=7.6, color="#1a1a1a", ha="center",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.05, connectionstyle="arc3,rad=0.14"),
        zorder=8.5, bbox=LABEL_BBOX,
    )

    for prefix, lbl, col_b, (dx, dy) in [
        ("捷運公館站(2號出口)", "捷運公館站", "#9b1c1c", (-215, 65)),
        ("捷運科技大樓站", "捷運科技大樓站", "#9b1c1c", (-280, -45)),
        ("臺大第一活動中心西南側", "第一活動中心", "#0d47a1", (130, 95)),
    ]:
        m = next((r for r in rows if r["name"].startswith(prefix)), None)
        if m is not None:
            ax.annotate(
                lbl, xy=(m["px"], m["py"]), xytext=(m["px"] + dx, m["py"] + dy),
                fontsize=7.5, color=col_b,
                arrowprops=dict(arrowstyle="->", color=col_b, lw=0.9),
                zorder=8.0, bbox=LABEL_BBOX,
            )

    # Parallel bottom-right scale bar + horizontal colorbar (zero white box)
    draw_clean_scalebar(ax, MAP_W, MAP_H, m_per_px, x_right_frac=0.965, y_bottom_frac=0.125)
    add_borderless_colorbar(
        fig, tid_cmap, tid_norm,
        ticks=[-1.8, -0.9, 0.0, 0.9, 1.8],
        ticklabels=[r"$-1.8$", r"$-0.9$", r"$0.0$", r"$+0.9$", r"$+1.8$"],
        title=r"$\mathrm{Tidal\ Index}$",
        left=0.725, bottom=0.048, width=0.240, height=0.017,
    )

    for ext in ("png", "pdf"):
        fig.savefig(MAP_DIR / f"map9b_dual_graph_Lfunc.{ext}", dpi=DPI, pad_inches=0.0)
    plt.close(fig)
    print("Saved map9b_dual_graph_Lfunc.png & .pdf")


# =============================================================================
# 3. MAP 10a & 10b: Independent Single-Panel Bike Network Dijkstra & Reachability
# =============================================================================
def _tile_xy_to_lonlat(tx: int, ty: int, lx: float, ly: float, ext: float, z: int = 14):
    n = 2 ** z
    fx = tx + lx / ext
    fy = ty + (ext - ly) / ext
    lon = fx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * fy / n))))
    return lon, lat


def build_human_cyclist_graph_standalone(rows: list[dict], poly_coords):
    """Build exact V2 human-cyclist graph from local OSM PBF cache (zero pandas dependency)."""
    t0 = time.perf_counter()
    lats = np.array([r["lat"] for r in rows])
    lons = np.array([r["lon"] for r in rows])
    lat_ref, lon_ref = float(lats.mean()), float(lons.mean())
    m_per_deg_lat = 111132.95
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat_ref))

    def ll_to_xy_m(lon, lat):
        return (lon - lon_ref) * m_per_deg_lon, (lat - lat_ref) * m_per_deg_lat

    def xy_m_to_ll(x, y):
        return lon_ref + x / m_per_deg_lon, lat_ref + y / m_per_deg_lat

    lon_min, lon_max = float(lons.min()) - 0.006, float(lons.max()) + 0.006
    lat_min, lat_max = float(lats.min()) - 0.006, float(lats.max()) + 0.006

    campus_poly = Polygon([ll_to_xy_m(c[0], c[1]) for c in poly_coords]).buffer(0)
    campus_prep = prep(campus_poly)
    campus_inner = prep(campus_poly.buffer(-4.0))

    ALLOWED_CLASSES = {"primary", "secondary", "tertiary", "minor", "service", "track", "path"}
    BLOCKED_SUBCLASSES = {"steps", "platform", "corridor", "escalator", "elevator", "bridleway"}

    lines_m, arterial_lines_m, barrier_polys = [], [], []
    for pbf_path in sorted(OSM_CACHE_DIR.glob("osm_z14_*.pbf")):
        parts = pbf_path.stem.split("_")
        tx, ty = int(parts[2]), int(parts[3])
        dec = mvt.decode(pbf_path.read_bytes())

        for layer_name in ("building", "water"):
            lay = dec.get(layer_name, {})
            ext = float(lay.get("extent", 4096))
            for feat in lay.get("features", []):
                geom = feat["geometry"]
                gtype = geom["type"]
                polys_raw = [geom["coordinates"]] if gtype == "Polygon" else (
                    geom["coordinates"] if gtype == "MultiPolygon" else []
                )
                for rings in polys_raw:
                    if not rings or len(rings[0]) < 3:
                        continue
                    ext_ring, in_b = [], False
                    for lx, ly in rings[0]:
                        lon, lat = _tile_xy_to_lonlat(tx, ty, lx, ly, ext, z=14)
                        if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
                            in_b = True
                        ext_ring.append(ll_to_xy_m(lon, lat))
                    if in_b:
                        p = Polygon(ext_ring)
                        if not p.is_valid:
                            p = p.buffer(0)
                        if not p.is_empty and p.area > 15.0:
                            p_s = p.buffer(-1.5)
                            if not p_s.is_empty:
                                barrier_polys.append(p_s)

        tr = dec.get("transportation", {})
        ext = float(tr.get("extent", 4096))
        for feat in tr.get("features", []):
            props = feat.get("properties", {})
            cls, sub = props.get("class", ""), props.get("subclass", "")
            if cls not in ALLOWED_CLASSES or sub in BLOCKED_SUBCLASSES:
                continue
            if props.get("brunnel") == "tunnel" and cls in ("primary", "secondary"):
                continue
            geom = feat["geometry"]
            gtype = geom["type"]
            raw_lines = [geom["coordinates"]] if gtype == "LineString" else (
                geom["coordinates"] if gtype == "MultiLineString" else []
            )
            for coords in raw_lines:
                if len(coords) < 2:
                    continue
                pts_m, in_b = [], False
                for lx, ly in coords:
                    lon, lat = _tile_xy_to_lonlat(tx, ty, lx, ly, ext, z=14)
                    if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
                        in_b = True
                    xm, ym = ll_to_xy_m(lon, lat)
                    pts_m.append((round(xm * 2.0) / 2.0, round(ym * 2.0) / 2.0))
                if in_b and len(pts_m) >= 2:
                    ls = LineString(pts_m)
                    if ls.length > 0.5:
                        lines_m.append(ls)
                        if cls in ("primary", "secondary"):
                            arterial_lines_m.append(ls)

    barrier_tree = STRtree(barrier_polys)
    arterial_tree = STRtree(arterial_lines_m)

    def blocked(u, v) -> bool:
        return len(barrier_tree.query(LineString([u, v]), predicate="intersects")) > 0

    def crosses_art(u, v) -> bool:
        return len(arterial_tree.query(LineString([u, v]), predicate="intersects")) > 0

    merged = unary_union(lines_m)
    geoms = [merged] if isinstance(merged, LineString) else [g for g in merged.geoms if isinstance(g, LineString)]
    G = nx.Graph()
    for ls in geoms:
        n_sub = max(1, int(math.ceil(ls.length / 22.0)))
        pts = [ls.interpolate(k / n_sub, normalized=True) for k in range(n_sub + 1)]
        for pa, pb in zip(pts[:-1], pts[1:]):
            u, v = (round(pa.x), round(pa.y)), (round(pb.x), round(pb.y))
            if u == v:
                continue
            d = math.hypot(u[0] - v[0], u[1] - v[1])
            if not G.has_edge(u, v) or d < G[u][v]["weight"]:
                G.add_edge(u, v, weight=d)

    art_merged = unary_union(arterial_lines_m)
    art_geoms = [art_merged] if isinstance(art_merged, LineString) else [g for g in art_merged.geoms if isinstance(g, LineString)]
    art_deg: dict[tuple[int, int], int] = {}
    for ls in art_geoms:
        for c in (ls.coords[0], ls.coords[-1]):
            k = (round(c[0]), round(c[1]))
            art_deg[k] = art_deg.get(k, 0) + 1
    cw_hubs = np.array([n for n in art_deg if n in G and G.degree(n) >= 3], dtype=np.float64)
    cw_tree = cKDTree(cw_hubs) if len(cw_hubs) > 0 else None

    nodes = list(G.nodes())
    nodes_xy = np.array(nodes, dtype=np.float64)
    in_campus = np.array([campus_prep.contains(Point(x, y)) for x, y in nodes], dtype=bool)
    in_campus_strict = np.array([campus_inner.contains(Point(x, y)) for x, y in nodes], dtype=bool)
    tree = cKDTree(nodes_xy)
    for i, j in tree.query_pairs(r=34.0, output_type="ndarray"):
        u, v = nodes[i], nodes[j]
        if G.has_edge(u, v):
            continue
        d = math.hypot(u[0] - v[0], u[1] - v[1])
        if d < 1.0:
            continue
        if in_campus_strict[i] and in_campus_strict[j]:
            if d <= 34.0 and not blocked(u, v):
                G.add_edge(u, v, weight=d)
            continue
        if in_campus[i] != in_campus[j]:
            continue
        if d <= 16.0 and not blocked(u, v) and not crosses_art(u, v):
            G.add_edge(u, v, weight=d)
        elif cw_tree is not None and d <= 34.0:
            dcw, _ = cw_tree.query([0.5 * (u[0] + v[0]), 0.5 * (u[1] + v[1])])
            if dcw <= 28.0 and not blocked(u, v):
                G.add_edge(u, v, weight=d + 15.0)

    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    giant_nodes = list(comps[0])
    tree_g = cKDTree(np.array(giant_nodes, dtype=np.float64))
    for comp in comps[1:]:
        cn = list(comp)
        ds, idxs = tree_g.query(np.array(cn, dtype=np.float64))
        bi = int(np.argmin(ds))
        if ds[bi] <= 14.0 and not blocked(cn[bi], giant_nodes[idxs[bi]]):
            G.add_edge(cn[bi], giant_nodes[idxs[bi]], weight=float(ds[bi]))

    G_main = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    print(f"Built bike graph in {time.perf_counter()-t0:.2f}s: {G_main.number_of_nodes():,} nodes, {G_main.number_of_edges():,} edges")

    # Snap stations & Sports Center respecting campus perimeter wall
    gnodes = list(G_main.nodes())
    gxy = np.array(gnodes, dtype=np.float64)
    g_in = np.array([campus_prep.contains(Point(x, y)) for x, y in gnodes], dtype=bool)
    tree_in = cKDTree(gxy[g_in])
    tree_out = cKDTree(gxy[~g_in])
    nodes_in = [n for n, m in zip(gnodes, g_in) if m]
    nodes_out = [n for n, m in zip(gnodes, g_in) if not m]

    def snap(lon, lat):
        xm, ym = ll_to_xy_m(lon, lat)
        if campus_prep.contains(Point(xm, ym)):
            d, idx = tree_in.query([xm, ym])
            return nodes_in[int(idx)], float(d)
        d, idx = tree_out.query([xm, ym])
        return nodes_out[int(idx)], float(d)

    st_nodes = [snap(r["lon"], r["lat"])[0] for r in rows]
    sc_node = snap(SPORTS_CENTER_LON, SPORTS_CENTER_LAT)[0]
    return G_main, xy_m_to_ll, st_nodes, sc_node


def render_map10_split(rows: list[dict], meta) -> None:
    MAP_W, MAP_H, m_per_px, to_px, _, _, _, poly_coords = meta
    base_hi = Image.open(MAP_DIR / "basemap_ntu_campus_highlighted.png").convert("RGBA")
    npz = np.load(DERIVED_DIR / "station_human_bike_network_v2.npz", allow_pickle=True)
    d_eucl = npz["d_eucl"]
    d_net = npz["d_human"]

    G, xy_m_to_ll, st_nodes, sc_node = build_human_cyclist_graph_standalone(rows, poly_coords)
    pxs = np.array([r["px"] for r in rows])
    pys = np.array([r["py"] for r in rows])
    name_to_idx = {r["name"]: i for i, r in enumerate(rows)}
    DPI = 220

    # --- 10a: Dijkstra Shortest-Path Verification vs. Euclidean ---
    fig = plt.figure(figsize=(MAP_W / DPI, MAP_H / DPI), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(base_hi, zorder=0)
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(MAP_H, 0)
    ax.set_axis_off()

    net_segs = []
    for u, v in G.edges():
        x1, y1 = to_px(*xy_m_to_ll(u[0], u[1]))
        x2, y2 = to_px(*xy_m_to_ll(v[0], v[1]))
        if -50 <= x1 <= MAP_W + 50 and -50 <= y1 <= MAP_H + 50:
            net_segs.append([(x1, y1), (x2, y2)])
    ax.add_collection(LineCollection(net_segs, colors="#5482a9", linewidths=0.32, alpha=0.22, zorder=2.0))
    ax.scatter(pxs, pys, s=14, facecolor="white", edgecolor="#333333", lw=0.65, zorder=4.0)

    # Non-crossing callout geometry (zero intersecting leader lines!):
    #   - Green (博雅館 → 人文館, mid-left campus ~1070,930) -> upper-left (580, 740)
    #   - Blue  (公館 3 號 → 1 號, lower-left ~960,1300)     -> lower-left (480, 1340)
    #   - Red   (公館 3 號 → 大一女, lower-left ~1000,1270)  -> lower-center-right (1580, 1410)
    #   - Purple(博理館 → 黑森林, upper-right ~1770,810)     -> upper-right (1910, 440)
    diag_pairs = [
        ("捷運公館站(3號出口)", "捷運公館站(1號出口)", "#1565c0", (480, 1340), "公館 3 號 → 1 號", 0.10),
        ("臺大博雅館西側", "臺大人文館", "#2e7d32", (560, 650), "博雅館 → 人文館", -0.10),
        ("臺大博理館西側", "臺大黑森林西側", "#6a1b9a", (1900, 440), "博理館 → 黑森林", 0.08),
        ("捷運公館站(3號出口)", "臺大大一女餐廳廣場", "#c62828", (1580, 1410), "公館 3 號 → 大一女（校牆繞行）", -0.10),
    ]
    for na, nb, col, txt_pos, short_lbl, rad in diag_pairs:
        i, j = name_to_idx[na], name_to_idx[nb]
        de, dn = d_eucl[i, j], d_net[i, j]
        ax.plot([pxs[i], pxs[j]], [pys[i], pys[j]], color=col, ls="--", lw=1.25, alpha=0.68, zorder=5.0)
        path_nodes = nx.shortest_path(G, st_nodes[i], st_nodes[j], weight="weight")
        path_px = [to_px(*xy_m_to_ll(p[0], p[1])) for p in path_nodes]
        xs_p = [pxs[i]] + [p[0] for p in path_px] + [pxs[j]]
        ys_p = [pys[i]] + [p[1] for p in path_px] + [pys[j]]
        ax.plot(xs_p, ys_p, color="white", lw=4.4, alpha=0.88, zorder=6.0)
        ax.plot(xs_p, ys_p, color=col, lw=2.8, alpha=0.95, zorder=6.2)
        ax.scatter([pxs[i], pxs[j]], [pys[i], pys[j]], s=56, facecolor=col, edgecolor="white", lw=1.1, zorder=7.0)
        mx, my = xs_p[len(xs_p) // 2], ys_p[len(ys_p) // 2]
        ax.annotate(
            f"{short_lbl}\n" + rf"${de:.0f}\to {dn:.0f}\,\mathrm{{m}}\;({dn/de:.2f}\times)$",
            xy=(mx, my), xytext=txt_pos,
            fontsize=7.7, color=col, ha="center",
            arrowprops=dict(
                arrowstyle="->", color=col, lw=1.1,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=4, shrinkB=6,
            ),
            zorder=8.5, bbox=LABEL_BBOX,
        )

    draw_clean_scalebar(ax, MAP_W, MAP_H, m_per_px, x_right_frac=0.965, y_bottom_frac=0.055)
    for ext in ("png", "pdf"):
        fig.savefig(MAP_DIR / f"map10a_bike_network_dijkstra.{ext}", dpi=DPI, pad_inches=0.0)
    plt.close(fig)
    print("Saved map10a_bike_network_dijkstra.png & .pdf")

    # --- 10b: Sports Center Bike-Network Reachability Field & Cold-Start Stations ---
    fig = plt.figure(figsize=(MAP_W / DPI, MAP_H / DPI), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(base_hi, zorder=0)
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(MAP_H, 0)
    ax.set_axis_off()

    sc_dist_all = nx.single_source_dijkstra_path_length(G, sc_node, weight="weight")
    edge_segs, edge_vals = [], []
    for u, v in G.edges():
        if u in sc_dist_all and v in sc_dist_all:
            dm = 0.5 * (sc_dist_all[u] + sc_dist_all[v])
            if dm <= 1100.0:
                edge_segs.append([to_px(*xy_m_to_ll(u[0], u[1])), to_px(*xy_m_to_ll(v[0], v[1]))])
                edge_vals.append(math.exp(-dm / 350.0))

    iso_cmap = plt.cm.viridis_r
    iso_norm = mcolors.Normalize(0.05, 1.0)
    ax.add_collection(LineCollection(edge_segs, array=np.array(edge_vals), cmap=iso_cmap,
                                     norm=iso_norm, linewidths=1.1, alpha=0.72, zorder=3.0))
    sc_st_k = np.array([math.exp(-sc_dist_all.get(n, 5000.0) / 350.0) for n in st_nodes])
    ax.scatter(pxs, pys, s=34, c=sc_st_k, cmap=iso_cmap, norm=iso_norm, edgecolor="#111111", lw=0.65, zorder=5.5)

    sc_px, sc_py = to_px(SPORTS_CENTER_LON, SPORTS_CENTER_LAT)
    ax.scatter([sc_px], [sc_py], s=130, marker="*", color="#ffeb3b", edgecolor="#004d40", lw=1.1, zorder=7.0)
    ax.annotate(
        "臺大綜合體育館", xy=(sc_px, sc_py), xytext=(sc_px + 185, sc_py - 125),
        fontsize=7.6, color="#004d40", ha="left",
        arrowprops=dict(arrowstyle="->", color="#004d40", lw=0.95),
        zorder=8.5, bbox=LABEL_BBOX,
    )

    by_sid = {r["station_id"]: i for i, r in enumerate(rows)}
    for c_sid, c_lbl, (dx, dy) in [
        ("500119097", "臺大人文館 (2025)", (-310, 70)),
        ("500101265", "羅斯福路三段 283 巷 (2025)", (-380, -35)),
        ("500101266", "臺科大側門 (2025)", (-330, 50)),
    ]:
        ri = by_sid.get(c_sid)
        if ri is not None:
            ax.scatter([pxs[ri]], [pys[ri]], s=96, marker="D", facecolor="#e53935", edgecolor="white", lw=1.25, zorder=7.5)
            ax.annotate(
                c_lbl, xy=(pxs[ri], pys[ri]), xytext=(pxs[ri] + dx, pys[ri] + dy),
                fontsize=7.5, color="#b71c1c", ha="center",
                arrowprops=dict(arrowstyle="->", color="#e53935", lw=1.0),
                zorder=8.5, bbox=LABEL_BBOX,
            )

    draw_clean_scalebar(ax, MAP_W, MAP_H, m_per_px, x_right_frac=0.965, y_bottom_frac=0.125)
    add_borderless_colorbar(
        fig, iso_cmap, iso_norm,
        ticks=[0.2, 0.4, 0.6, 0.8, 1.0],
        ticklabels=[r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$", r"$1.0$"],
        title=r"$\exp(-d_{\mathrm{bike}}/350\,\mathrm{m})$",
        left=0.725, bottom=0.048, width=0.240, height=0.017,
    )

    for ext in ("png", "pdf"):
        fig.savefig(MAP_DIR / f"map10b_bike_network_reachability.{ext}", dpi=DPI, pad_inches=0.0)
    plt.close(fig)
    print("Saved map10b_bike_network_reachability.png & .pdf")


def main() -> None:
    chosen = setup_latex_style_font()
    print(f"Unified sans-serif font: {chosen} + STIXSans mathtext")
    rows, meta = load_projection_and_data()
    print(f"Loaded {len(rows)} stations, canvas={meta[0]}x{meta[1]}px, m/px={meta[2]:.4f}")
    render_map8_spatial_kernel_heatmap(rows, meta)
    render_map9_split(rows, meta)
    render_map10_split(rows, meta)
    print("All 5 publication-grade single-panel spatial maps rendered cleanly!")


if __name__ == "__main__":
    main()
