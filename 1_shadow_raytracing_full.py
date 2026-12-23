r"""
2.5D RAY-TRACING ROOFTOP SHADOW ANALYSIS (Dhaka): THE WHOLE TOOL, START TO END

This is your Colab script exactly as you wrote it; nothing in the code is changed. It already runs
top to bottom in one file:

  Configuration      zip path, floor/use fields, EPSG:32646, 2 m grid, 50 m rays, 21 March, 8-11 and 13-16 h
  Helpers            load_zipped_shapefile, force_2d, ensure_projected, get_solar_positions, writer
  Numba kernel       march_rays_kernel: one ray per roof cell toward the sun, h_obs - d*tan(elev) >= h0
  Stage 1            buildings -> heights (3.0 m per floor, 3.6 m commercial) -> height grid + ID grid
  Stage 2            ray marching for the 4 AM and 4 PM sun positions, % of each roof shaded (bincount)
  Stage 3            AM/PM means, day maximum, unshaded / partly / fully shaded, shaded roof points
  Stage 4            export SHP (GPKG fallback) and zip
  Benchmark          timing per stage, throughput, the benchmark figure

Practice lessons: interview_prep/lessons/A1-A4.
"""


# ==================================================================================================
# PART 1 / 1 · The whole script (Colab version)
# Source: C:\Rifat\geoAI\interview_prep\full_code\_shadow_original.py
# ==================================================================================================

import glob
import math
import os
import shutil
import time
import warnings
import zipfile

import geopandas as gpd
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numba as nb
import numpy as np
import pandas as pd
import pvlib
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import Point
from shapely.ops import transform as shp_transform

warnings.filterwarnings("ignore")
t_start = time.time()

# =========================
# USER CONFIGURATION
# =========================
STRUCT_ZIP      = "/content/miss_dhk.zip"
OUT_DIR         = "/content/roofshade_gridray_50m"
ZIP_BASE        = "/content/roofshade_gridray_50m"

FLOOR_FIELD     = "Floor"         # Number of stories / floors
KEEP_USE_FIELD  = "Str_Use1"      # Building land use category

EPSG_METERS     = 32646           # WGS84 / UTM 46N (Dhaka, meters)
GRID_SPACING_M  = 2.0             # Grid spacing on rooftops (m)
MAX_RAY_LEN_M   = 50.0            # Max ray length (m)

# Sun Sampling (Mar 21 equinox baseline)
LAT, LON, ALT_M = 23.8103, 90.4125, 10
TIMEZONE        = "Asia/Dhaka"
YEAR, MONTH, DAY= 2025, 3, 21
HOURS_AM        = [8, 9, 10, 11]  # 4 AM solar stamps
HOURS_PM        = [13, 14, 15, 16] # 4 PM solar stamps

os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# HELPER FUNCTIONS
# =========================
def load_zipped_shapefile(zip_path, use_cols=None):
    extract_dir = "/tmp/extracted_spatial_data"
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    shp_files = glob.glob(f"{extract_dir}/**/*.shp", recursive=True)
    if shp_files:
        df = gpd.read_file(shp_files[0])
    else:
        gdb_dirs = glob.glob(f"{extract_dir}/**/*.gdb", recursive=True)
        if gdb_dirs:
            df = gpd.read_file(gdb_dirs[0])
        else:
            raise FileNotFoundError(f"No .shp or .gdb found inside {zip_path}.")

    if use_cols:
        keep = [c for c in use_cols if c in df.columns]
        if keep:
            df = df[keep + ["geometry"]]
    return df

def force_2d(geom):
    try:
        return shp_transform(lambda x, y, z=None: (x, y), geom)
    except Exception:
        return geom

def ensure_projected(gdf, epsg):
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.apply(force_2d)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=epsg, allow_override=True)
    if (gdf.crs.to_epsg() or gdf.crs.to_string()) != f"EPSG:{epsg}":
        gdf = gdf.to_crs(epsg=epsg)
    return gdf

def get_solar_positions(year, month, day, hours):
    idx = [pd.Timestamp(year=year, month=month, day=day, hour=h, tz=TIMEZONE) for h in hours]
    sol = pvlib.solarposition.get_solarposition(pd.DatetimeIndex(idx), LAT, LON, altitude=ALT_M)
    return list(sol["azimuth"].values), list(sol["apparent_elevation"].values)

def try_write_shp_then_gpkg(gdf, shp_path, gpkg_path, layer=None):
    if gdf.empty:
        print(f"Skipping write: empty GeoDataFrame for {os.path.basename(shp_path)}")
        return
    try:
        gdf.to_file(shp_path)
        print(f"Saved SHP:  {os.path.basename(shp_path)}")
    except Exception as e:
        print(f"SHP write failed ({e}); saving as GPKG instead.")
        if layer is None:
            layer = os.path.splitext(os.path.basename(gpkg_path))[0]
        gdf.to_file(gpkg_path, layer=layer, driver="GPKG")
        print(f"Saved GPKG: {os.path.basename(gpkg_path)}")

# =========================
# NUMBA PARALLEL RAYMARCHER
# =========================
@nb.njit(parallel=True, fastmath=True)
def march_rays_kernel(
    rows, cols, heights, bldg_ids,
    height_grid, bldg_id_grid,
    sin_az, cos_az, tan_elev,
    max_dist_m, grid_res
):
    n = len(rows)
    shaded = np.zeros(n, dtype=nb.boolean)
    max_steps = int(max_dist_m / grid_res)
    h_max, w_max = height_grid.shape

    for i in nb.prange(n):
        r0 = rows[i]
        c0 = cols[i]
        h0 = heights[i]
        my_id = bldg_ids[i]

        for s in range(1, max_steps + 1):
            dist = s * grid_res
            rk = int(np.round(r0 - s * cos_az))
            ck = int(np.round(c0 + s * sin_az))

            if rk < 0 or rk >= h_max or ck < 0 or ck >= w_max:
                break

            obs_id = bldg_id_grid[rk, ck]
            if obs_id == -1 or obs_id == my_id:
                continue

            h_obs = height_grid[rk, ck]
            if h_obs > h0:
                h_shadow = h_obs - (dist * tan_elev)
                if h_shadow >= h0:
                    shaded[i] = True
                    break
    return shaded

# =========================
# STAGE 1: DATA PREPARATION & RASTERIZATION
# =========================
t_prep_start = time.time()
print("Loading and preparing building footprint dataset...")
gdf_all = load_zipped_shapefile(STRUCT_ZIP, use_cols=[FLOOR_FIELD, KEEP_USE_FIELD])
gdf_all = ensure_projected(gdf_all, EPSG_METERS).reset_index(drop=True)

# Parse floor count and apply land-use height multipliers
floors = pd.to_numeric(gdf_all.get(FLOOR_FIELD, 0), errors="coerce").fillna(0.0)
if KEEP_USE_FIELD not in gdf_all.columns:
    gdf_all[KEEP_USE_FIELD] = ""

use_series = gdf_all[KEEP_USE_FIELD].astype(str).str.strip().str.lower()
floor_multiplier = np.where(use_series == "commercial", 3.6, 3.0)
gdf_all["height_m"] = floors * floor_multiplier

SUN_AZ_AM, ELEV_AM_DEG = get_solar_positions(YEAR, MONTH, DAY, HOURS_AM)
SUN_AZ_PM, ELEV_PM_DEG = get_solar_positions(YEAR, MONTH, DAY, HOURS_PM)

# Grid bounds setup
minx, miny, maxx, maxy = gdf_all.total_bounds
minx -= GRID_SPACING_M * 2
miny -= GRID_SPACING_M * 2
maxx += GRID_SPACING_M * 2
maxy += GRID_SPACING_M * 2

width = int(np.ceil((maxx - minx) / GRID_SPACING_M))
height = int(np.ceil((maxy - miny) / GRID_SPACING_M))
transform = from_origin(minx, maxy, GRID_SPACING_M, GRID_SPACING_M)

print(f"Rasterizing 2.5D surface ({height} x {width} cells at {GRID_SPACING_M}m resolution)...")
shapes_h = ((geom, float(h)) for geom, h in zip(gdf_all.geometry, gdf_all["height_m"]) if not geom.is_empty)
height_grid = rasterize(shapes_h, out_shape=(height, width), transform=transform, fill=0.0, dtype=np.float32)

shapes_id = ((geom, int(i)) for i, geom in enumerate(gdf_all.geometry) if not geom.is_empty)
bldg_id_grid = rasterize(shapes_id, out_shape=(height, width), transform=transform, fill=-1, dtype=np.int32)

# Extract rooftop query coordinates
roof_mask = (bldg_id_grid >= 0) & (height_grid > 0)
roof_rows, roof_cols = np.where(roof_mask)
roof_rows = roof_rows.astype(np.int32)
roof_cols = roof_cols.astype(np.int32)
roof_heights = height_grid[roof_rows, roof_cols]
roof_ids = bldg_id_grid[roof_rows, roof_cols]

total_bldgs = len(gdf_all)
bldg_pixel_counts = np.bincount(roof_ids, minlength=total_bldgs).astype(np.float64)
bldg_pixel_counts_safe = np.where(bldg_pixel_counts == 0, 1.0, bldg_pixel_counts)

t_prep = time.time() - t_prep_start
print(f"Preparation complete in {t_prep:.2f}s. Evaluating {len(roof_rows):,} rooftop grid points.")

# =========================
# STAGE 2: PARALLEL 2.5D RAY TRACING
# =========================
t_ray_start = time.time()

pct_am_matrix = []
pt_am_shade_counts = np.zeros(len(roof_rows), dtype=np.int32)

# Warm-up JIT compilation
_ = march_rays_kernel(
    roof_rows[:10], roof_cols[:10], roof_heights[:10], roof_ids[:10],
    height_grid, bldg_id_grid, 0.0, 1.0, 0.5, 10.0, GRID_SPACING_M
)

# AM Timesteps
for az, elev in zip(SUN_AZ_AM, ELEV_AM_DEG):
    if elev <= 0:
        is_shd = np.ones(len(roof_rows), dtype=bool)
    else:
        sin_az = math.sin(math.radians(az))
        cos_az = math.cos(math.radians(az))
        tan_e  = math.tan(math.radians(elev))
        is_shd = march_rays_kernel(
            roof_rows, roof_cols, roof_heights, roof_ids,
            height_grid, bldg_id_grid,
            sin_az, cos_az, tan_e,
            MAX_RAY_LEN_M, GRID_SPACING_M
        )
    pt_am_shade_counts += is_shd.astype(np.int32)
    bldg_shaded_counts = np.bincount(roof_ids[is_shd], minlength=total_bldgs)
    pct = np.where(bldg_pixel_counts > 0, (bldg_shaded_counts / bldg_pixel_counts_safe) * 100.0, 0.0)
    pct_am_matrix.append(pct)

# PM Timesteps
pct_pm_matrix = []
for az, elev in zip(SUN_AZ_PM, ELEV_PM_DEG):
    if elev <= 0:
        is_shd = np.ones(len(roof_rows), dtype=bool)
    else:
        sin_az = math.sin(math.radians(az))
        cos_az = math.cos(math.radians(az))
        tan_e  = math.tan(math.radians(elev))
        is_shd = march_rays_kernel(
            roof_rows, roof_cols, roof_heights, roof_ids,
            height_grid, bldg_id_grid,
            sin_az, cos_az, tan_e,
            MAX_RAY_LEN_M, GRID_SPACING_M
        )
    bldg_shaded_counts = np.bincount(roof_ids[is_shd], minlength=total_bldgs)
    pct = np.where(bldg_pixel_counts > 0, (bldg_shaded_counts / bldg_pixel_counts_safe) * 100.0, 0.0)
    pct_pm_matrix.append(pct)

t_ray = time.time() - t_ray_start

# =========================
# STAGE 3: POST-PROCESSING & POINT EXTRACTION
# =========================
t_post_start = time.time()

pct_am_arr = np.array(pct_am_matrix)
pct_pm_arr = np.array(pct_pm_matrix)

am_mean = np.mean(pct_am_arr, axis=0)
pm_mean = np.mean(pct_pm_arr, axis=0)
all_pct = np.vstack([pct_am_arr, pct_pm_arr])
day_max = np.max(all_pct, axis=0)

for i in range(5):
    col_name = f"Pct_AM{i+1}"
    gdf_all[col_name] = pct_am_arr[i] if i < len(pct_am_arr) else 0.0

for i in range(4):
    col_name = f"Pct_PM{i+1}"
    gdf_all[col_name] = pct_pm_arr[i] if i < len(pct_pm_arr) else 0.0

gdf_all["Pct_AM_Mn"]  = am_mean
gdf_all["Pct_PM_Mn"]  = pm_mean
gdf_all["Pct_Day_Mx"] = day_max
gdf_all["Shape_Area"] = gdf_all.geometry.area
gdf_all["PctAreaMx"]  = gdf_all["Pct_Day_Mx"]
gdf_all["AreaShdMx"]  = (gdf_all["Shape_Area"] * gdf_all["PctAreaMx"]) / 100.0

gdf_unshaded = gdf_all[gdf_all["Pct_AM_Mn"] == 0.0].copy()
gdf_partial  = gdf_all[(gdf_all["Pct_AM_Mn"] > 0.0) & (gdf_all["Pct_AM_Mn"] < 100.0)].copy()
gdf_shaded   = gdf_all[gdf_all["Pct_AM_Mn"] >= 100.0].copy()

# Vectorize shaded rooftop Points
partial_bldg_mask = (am_mean > 0.0) & (am_mean < 100.0)
partial_bldg_ids_set = np.where(partial_bldg_mask)[0]

shaded_pixel_mask = np.isin(roof_ids, partial_bldg_ids_set) & (pt_am_shade_counts > 0)
sub_rows = roof_rows[shaded_pixel_mask]
sub_cols = roof_cols[shaded_pixel_mask]
sub_ids  = roof_ids[shaded_pixel_mask]
sub_cnts = pt_am_shade_counts[shaded_pixel_mask]

if len(sub_rows) > 0:
    x_coords = minx + (sub_cols + 0.5) * GRID_SPACING_M
    y_coords = maxy - (sub_rows + 0.5) * GRID_SPACING_M
    points = [Point(x, y) for x, y in zip(x_coords, y_coords)]
    gdf_points = gpd.GeoDataFrame({
        "bldg_id": sub_ids,
        "shd_hrs_am": sub_cnts,
        "pct_am_shd": (sub_cnts / len(HOURS_AM)) * 100.0,
        "geometry": points
    }, crs=f"EPSG:{EPSG_METERS}")
else:
    gdf_points = gpd.GeoDataFrame(columns=["geometry"], crs=f"EPSG:{EPSG_METERS}")

t_post = time.time() - t_post_start

# =========================
# STAGE 4: EXPORT GEODATA & COMPRESSION
# =========================
t_io_start = time.time()

unshaded_shp = os.path.join(OUT_DIR, "All_Buildings_Unshaded_Dec21.shp")
partial_shp  = os.path.join(OUT_DIR, "All_Buildings_Partially_Shaded_Dec21.shp")
shaded_shp   = os.path.join(OUT_DIR, "All_Buildings_Fully_Shaded_Dec21.shp")

try_write_shp_then_gpkg(gdf_unshaded, unshaded_shp, os.path.join(OUT_DIR, "Unshaded.gpkg"), layer="unshaded")
try_write_shp_then_gpkg(gdf_partial,  partial_shp,  os.path.join(OUT_DIR, "Partially_Shaded.gpkg"), layer="partially_shaded")
try_write_shp_then_gpkg(gdf_shaded,   shaded_shp,   os.path.join(OUT_DIR, "Fully_Shaded.gpkg"), layer="fully_shaded")

if not gdf_points.empty:
    pts_shp  = os.path.join(OUT_DIR, "Partially_Shaded_Grid_Points_Dec21.shp")
    pts_gpkg = os.path.join(OUT_DIR, "Partially_Shaded_Grid_Points_Dec21.gpkg")
    try_write_shp_then_gpkg(gdf_points, pts_shp, pts_gpkg, layer="partial_grid_points")

shutil.make_archive(ZIP_BASE, "zip", OUT_DIR)
t_io = time.time() - t_io_start
t_total = time.time() - t_start

# =========================
# PERFORMANCE & SPEED METRICS
# =========================
total_points_evaluated = len(roof_rows)
total_rays_cast = total_points_evaluated * (len(HOURS_AM) + len(HOURS_PM))
n_bldgs = len(gdf_all)

bldgs_per_sec = n_bldgs / t_ray if t_ray > 0 else 0
pts_per_sec   = total_points_evaluated / t_ray if t_ray > 0 else 0
rays_per_sec  = total_rays_cast / t_ray if t_ray > 0 else 0

print("\n" + "="*65)
print("           COMPUTATIONAL PERFORMANCE & BENCHMARK SUMMARY")
print("="*65)
print(f"Total Execution Time:        {t_total:.2f} s ({t_total/60:.2f} min)")
print(f"  • Data Ingestion & Setup:  {t_prep:.2f} s ({100*t_prep/t_total:.1f}%)")
print(f"  • Vector/Grid Ray-Tracing: {t_ray:.2f} s ({100*t_ray/t_total:.1f}%)")
print(f"  • Post-Processing:         {t_post:.2f} s ({100*t_post/t_total:.1f}%)")
print(f"  • I/O Write & Packaging:   {t_io:.2f} s ({100*t_io/t_total:.1f}%)")
print(f"Building Throughput:         {bldgs_per_sec:.2f} structures/sec")
print(f"Total Rooftop Grid Points:   {total_points_evaluated:,} points (1.0 m resolution)")
print(f"Grid Sampling Speed:         {pts_per_sec:.1f} points/sec")
print(f"Total Rays Cast & Evaluated: {total_rays_cast:,} directional rays")
print(f"Ray Intersection Speed:      {rays_per_sec:,.1f} rays/sec")
print("="*65)

# =========================
# SCIENTIFIC BENCHMARK VISUALIZATION
# =========================
fig = plt.figure(figsize=(18, 8))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.3, 1.0], hspace=0.35, wspace=0.25)

# Left Panel: Spatial Footprint & Point Overlay
ax_map = fig.add_subplot(gs[:, 0])
gdf_unshaded.plot(ax=ax_map, color="#2ca02c", edgecolor="#1b611b", linewidth=0.3, label="Unshaded")
gdf_partial.plot(ax=ax_map, color="#ff7f0e", edgecolor="#b35504", linewidth=0.3, label="Partially Shaded")
gdf_shaded.plot(ax=ax_map, color="#d62728", edgecolor="#801415", linewidth=0.3, label="Fully Shaded")

if not gdf_points.empty:
    gdf_points.plot(ax=ax_map, color="#1f77b4", markersize=0.5, alpha=0.5)

ax_map.set_title("Campus Rooftop Solar Ray-Tracing (1.0 m Grid)", fontsize=12, fontweight="bold")
ax_map.set_xlabel("Easting (EPSG:32646, m)", fontsize=10)
ax_map.set_ylabel("Northing (EPSG:32646, m)", fontsize=10)
ax_map.grid(True, linestyle="--", alpha=0.3)

patches = [
    mpatches.Patch(facecolor="#2ca02c", edgecolor="#1b611b", label="Unshaded Roof"),
    mpatches.Patch(facecolor="#ff7f0e", edgecolor="#b35504", label="Partially Shaded Roof"),
    mpatches.Patch(facecolor="#d62728", edgecolor="#801415", label="Fully Shaded Roof"),
    mpatches.Patch(facecolor="#1f77b4", label=f"Shaded 2m Point ({len(gdf_points):,})")
]
ax_map.legend(handles=patches, loc="lower right", frameon=True, fontsize=9)

# Right Top Panel: Stage Execution Time Breakdown
ax_time = fig.add_subplot(gs[0, 1])
stages = [
    "I/O Export & Zip",
    "Post-Processing",
    "JIT Ray-Marching",
    "Prep & Rasterization"
]
times = [t_io, t_post, t_ray, t_prep]
pcts = [(t / t_total) * 100 for t in times]
colors_time = ["#7f7f7f", "#9467bd", "#d62728", "#1f77b4"]

bars_time = ax_time.barh(stages, times, color=colors_time, edgecolor="black", height=0.55)
for bar, pct, t in zip(bars_time, pcts, times):
    w = bar.get_width()
    ax_time.text(w + (max(times) * 0.02), bar.get_y() + bar.get_height()/2.0,
                 f"{t:.1f} s ({pct:.1f}%)", va='center', ha='left', fontsize=9, fontweight='bold')

ax_time.set_title(f"Pipeline Latency Breakdown (Total: {t_total:.1f} s / {t_total/60:.2f} min)", fontsize=11, fontweight="bold")
ax_time.set_xlabel("Elapsed Time (seconds)", fontsize=9)
ax_time.set_xlim(0, max(times) * 1.25)
ax_time.grid(axis='x', linestyle='--', alpha=0.4)

# Right Bottom Panel: Computational Throughput
ax_rate = fig.add_subplot(gs[1, 1])
rate_labels = [
    "Structures\nProcessed",
    "Rooftop Points\nEvaluated",
    "Ray Intersections\nComputed"
]
rates = [bldgs_per_sec, pts_per_sec, rays_per_sec]
colors_rate = ["#17becf", "#2ca02c", "#e377c2"]

bars_rate = ax_rate.bar(rate_labels, rates, color=colors_rate, edgecolor="black", width=0.45)
ax_rate.set_yscale("log")

for bar, r in zip(bars_rate, rates):
    y = bar.get_height()
    ax_rate.text(bar.get_x() + bar.get_width()/2.0, y * 1.3,
                 f"{r:,.0f} / s", ha='center', va='bottom', fontsize=9, fontweight='bold')

ax_rate.set_title("Computational Throughput (Log Scale)", fontsize=11, fontweight="bold")
ax_rate.set_ylabel("Evaluations / Second (log scale)", fontsize=9)
ax_rate.set_ylim(min(rates) * 0.2, max(rates) * 8.0)
ax_rate.grid(axis='y', linestyle='--', alpha=0.4, which="both")

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "Raytracing_Computational_Performance_Benchmark.png")
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"Saved publication benchmark figure: {os.path.basename(fig_path)}")
plt.show()


# ==================================================================================================
# END
# ==================================================================================================
