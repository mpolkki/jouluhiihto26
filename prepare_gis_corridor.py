"""
Prepare real GIS corridor for Vuokatti Tapaninpaiva 2026 ski route:
  1. MML 2m LiDAR DEM (Q5232E.tif, N2000, EPSG:3067)
  2. Metsakeskus 1m LiDAR CHM (CHM_Q5232E_uusin.tif, CC BY 4.0)
  3. MML 2023 0.5m False-Color Infrared / Vaaravarikuva (CIR_Q5232E.jp2)

Crops the full bounding box + 150 m buffer around the GPX route, detects real
individual trees within 120 m of the ski route (keeping a clean 3.5 m groomed
ski-track corridor), and classifies every tree's species using CIR spectral
signatures (NIR, Red, Green -> NDVI, NIR brightness) + CHM crown sharpness.
"""

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

GPX_PATH = Path("activity_25508988541.gpx")
DEM_TIF = Path("gis_cache/DEM_Q5232E.tif")
CIR_JP2 = Path("gis_cache/CIR_Q5232E.jp2")
CHM_TIF = Path(r"C:\Users\Mika\Documents\golfilav3\tmp_assets\tenetti_hole1\CHM_Q5232E_uusin.tif")
OUT_JSON = Path("gis_cache/vuokatti_gis_data.json")
OUT_CIR_PREVIEW = Path("gis_cache/cir_species_preview.png")

# Q5232E standard ETRS-TM35FIN tile bounds: E=560000..566000, N=7110000..7116000
TILE_ORIGIN_E = 560000.0
TILE_ORIGIN_N = 7116000.0

ROUTE_BUFFER_M = 150.0      # DEM terrain covers full route bbox + 150 m
TREE_CORRIDOR_M = 115.0     # Real LiDAR trees within 115 m of ski route
TRACK_CLEARANCE_M = 3.2     # Keep groomed ski track clear of trees
MIN_TREE_HEIGHT_M = 3.5     # Minimum tree height from CHM


def wgs84_to_tm35fin(lat_deg: float, lon_deg: float):
    a = 6378137.0
    f = 1.0 / 298.257222101
    k0 = 0.9996
    lon0 = math.radians(27.0)
    e2 = 2 * f - f * f
    ep2 = e2 / (1 - e2)
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    s, c, t = math.sin(lat), math.cos(lat), math.tan(lat)
    N = a / math.sqrt(1 - e2 * s * s)
    T, C = t * t, ep2 * c * c
    A = c * (lon - lon0)
    M = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * lat
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * lat)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * lat)
        - (35 * e2**3 / 3072) * math.sin(6 * lat)
    )
    E = 500000.0 + k0 * N * (
        A
        + (1 - T + C) * A**3 / 6.0
        + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120.0
    )
    Nn = k0 * (
        M
        + N * t * (
            A**2 / 2.0
            + (5 - T + 9 * C + 4 * C**2) * A**4 / 24.0
            + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720.0
        )
    )
    return E, Nn


def load_route_tm35fin():
    tree = ET.parse(GPX_PATH)
    ns = {"gpx": "http://www.topografix.com/GPX/1/1"}
    pts = []
    for trkpt in tree.findall(".//gpx:trkpt", ns):
        lat = float(trkpt.attrib["lat"])
        lon = float(trkpt.attrib["lon"])
        ele = float(trkpt.find("gpx:ele", ns).text)
        e, n = wgs84_to_tm35fin(lat, lon)
        pts.append((e, n, ele))
    return pts


def crop_geotiff(path: Path, min_e, max_e, min_n, max_n):
    im = Image.open(path)
    scale = im.tag_v2.get(33550)
    tie = im.tag_v2.get(33922)
    orig_e = float(tie[3]) if tie else TILE_ORIGIN_E
    orig_n = float(tie[4]) if tie else TILE_ORIGIN_N
    px_e = float(scale[0]) if scale else 6000.0 / im.size[0]
    px_n = float(scale[1]) if scale else 6000.0 / im.size[1]
    print(f"Loaded {path.name}: size={im.size}, orig=({orig_e},{orig_n}), px=({px_e},{px_n})")

    c0 = int(round((min_e - orig_e) / px_e))
    c1 = int(round((max_e - orig_e) / px_e))
    r0 = int(round((orig_n - max_n) / px_n))
    r1 = int(round((orig_n - min_n) / px_n))
    arr = np.asarray(im.crop((c0, r0, c1, r1)), dtype=np.float32)
    return arr, orig_e + c0 * px_e, orig_n - r0 * px_n, px_e


def crop_cir_jp2(path: Path, min_e, max_e, min_n, max_n):
    cache_png = Path("gis_cache/cir_corridor_05m.png")
    px_e = 0.5
    px_n = 0.5
    c0 = int(round((min_e - TILE_ORIGIN_E) / px_e))
    c1 = int(round((max_e - TILE_ORIGIN_E) / px_e))
    r0 = int(round((TILE_ORIGIN_N - max_n) / px_n))
    r1 = int(round((TILE_ORIGIN_N - min_n) / px_n))
    if cache_png.exists():
        crop = Image.open(cache_png).convert("RGB")
        print(f"Loaded cached CIR crop: {cache_png} size={crop.size}")
    else:
        im = Image.open(path)
        print(f"Loaded {path.name}: size={im.size}, mode={im.mode}, px=({px_e:.3f},{px_n:.3f}) m")
        crop = im.crop((c0, r0, c1, r1)).convert("RGB")
        crop.save(cache_png)
    arr = np.asarray(crop, dtype=np.float32)
    return arr, TILE_ORIGIN_E + c0 * px_e, TILE_ORIGIN_N - r0 * px_n, px_e


def compute_dist_to_route_grid(e0, n1, w, h, px, route_en):
    """Fast 2D Euclidean distance (in meters) from each grid cell to nearest GPX segment point."""
    # Subsample route points every ~4m for fast vectorized distance computation
    sub = [route_en[0]]
    for p in route_en[1:]:
        if math.hypot(p[0] - sub[-1][0], p[1] - sub[-1][1]) >= 3.5:
            sub.append(p)
    sub = np.array(sub, dtype=np.float32)  # (M, 2)

    xs = e0 + (np.arange(w, dtype=np.float32) + 0.5) * px
    ys = n1 - (np.arange(h, dtype=np.float32) + 0.5) * px
    dist_grid = np.full((h, w), 1e9, dtype=np.float32)

    # Process row chunks to keep RAM tiny
    chunk = 64
    for r0 in range(0, h, chunk):
        r1 = min(h, r0 + chunk)
        gy = ys[r0:r1, None, None]  # (C, 1, 1)
        gx = xs[None, :, None]      # (1, W, 1)
        # Compute in batches of route points
        d2_min = np.full((r1 - r0, w), 1e12, dtype=np.float32)
        for k0 in range(0, len(sub), 120):
            pts = sub[k0 : k0 + 120]
            dx = gx - pts[None, None, :, 0]
            dy = gy - pts[None, None, :, 1]
            d2 = np.min(dx * dx + dy * dy, axis=2)
            d2_min = np.minimum(d2_min, d2)
        dist_grid[r0:r1] = np.sqrt(d2_min)
    return dist_grid


def detect_trees_from_chm(chm: np.ndarray, dist_grid: np.ndarray, e0: float, n1: float):
    """
    Detect individual tree crowns from 1m x 1m Metsakeskus LiDAR CHM using
    3x3 + 5x5 local maxima with height-adaptive minimum spacing.
    """
    h, w = chm.shape
    chm_clean = np.where((chm >= 0.0) & (chm < 50.0), chm, 0.0)

    # Local maximum in 3x3 neighborhood
    pad = np.pad(chm_clean, 1, mode="constant", constant_values=0.0)
    is_max = np.ones((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nbr = pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            # Strict on upper-left to break ties cleanly
            if dy < 0 or (dy == 0 and dx < 0):
                is_max &= chm_clean > nbr
            else:
                is_max &= chm_clean >= nbr

    mask = (
        is_max
        & (chm_clean >= MIN_TREE_HEIGHT_M)
        & (dist_grid <= TREE_CORRIDOR_M)
        & (dist_grid >= TRACK_CLEARANCE_M)
    )
    rows, cols = np.nonzero(mask)
    heights = chm_clean[rows, cols]

    # Sort tallest first for greedy non-maximum suppression (crown spacing)
    order = np.argsort(-heights)
    # Spatial hash grid (4m cells) for O(1) spacing check
    cell_sz = 4.0
    occupied = {}
    trees = []

    for idx in order:
        r = int(rows[idx])
        c = int(cols[idx])
        th = float(heights[idx])
        d_route = float(dist_grid[r, c])

        # Adaptive spacing: slightly tighter right near the trail (3.2m), slightly sparser further back (5.2m)
        # so the total tree count stays rich (~4000-5500 real trees) and super smooth at 60 FPS!
        if d_route < 35.0:
            min_sp = max(2.8, min(4.8, 2.2 + th * 0.11))
        elif d_route < 75.0:
            min_sp = max(4.0, min(6.2, 3.0 + th * 0.14))
        else:
            min_sp = max(5.2, min(7.8, 3.8 + th * 0.16))

        gx = int(c // cell_sz)
        gy = int(r // cell_sz)
        too_close = False
        rad_cells = int(math.ceil(min_sp / cell_sz))
        for ny in range(gy - rad_cells, gy + rad_cells + 1):
            for nx in range(gx - rad_cells, gx + rad_cells + 1):
                for (oc, orow) in occupied.get((nx, ny), ()):
                    if (c - oc) ** 2 + (r - orow) ** 2 < min_sp * min_sp:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                break
        if too_close:
            continue

        occupied.setdefault((gx, gy), []).append((c, r))

        # Estimate crown radius and crown sharpness (drop1) from 1m CHM
        r1_vals = []
        crown_px = 0
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                yy, xx = r + dy, c + dx
                if 0 <= yy < h and 0 <= xx < w:
                    v = float(chm_clean[yy, xx])
                    d2 = dx * dx + dy * dy
                    if 1 <= d2 <= 2:
                        r1_vals.append(v)
                    if v >= th * 0.55:
                        crown_px += 1
        drop1 = (th - float(np.mean(r1_vals))) / th if r1_vals else 0.18
        crown_r = max(1.4, min(4.5, math.sqrt(crown_px / math.pi)))

        e = e0 + c + 0.5
        n = n1 - r - 0.5
        trees.append({
            "e": e,
            "n": n,
            "h": round(th, 1),
            "cr": round(crown_r, 2),
            "drop1": round(drop1, 3),
            "d_route": round(d_route, 1),
        })

    return trees


def classify_trees_with_cir(trees, cir: np.ndarray, cir_e0: float, cir_n1: float, cir_px: float):
    """
    Classify Finnish forest species using MML 2023 False-Color Infrared (CIR) orthophoto:
      Band 0 = NIR (Near-Infrared)
      Band 1 = Red
      Band 2 = Green
    Combined with Metsakeskus 1m CHM crown sharpness (drop1) & tree height.
    """
    oh, ow, _ = cir.shape
    feats = []
    kept = []

    for t in trees:
        oc = int(round((t["e"] - cir_e0) / cir_px))
        orow = int(round((cir_n1 - t["n"]) / cir_px))
        rad = max(2, int(round(min(t["cr"], 2.8) / cir_px)))
        y0, y1 = max(0, orow - rad), min(oh, orow + rad + 1)
        x0, x1 = max(0, oc - rad), min(ow, oc + rad + 1)
        patch = cir[y0:y1, x0:x1].reshape(-1, 3)
        if len(patch) == 0:
            continue

        # Use sunlit upper 50% of crown pixels (by NIR+Red+Green brightness)
        lum = patch.mean(axis=1)
        lit = patch[lum >= np.percentile(lum, 50)]
        if len(lit) == 0:
            lit = patch

        nir = float(lit[:, 0].mean())
        red = float(lit[:, 1].mean())
        grn = float(lit[:, 2].mean())

        ndvi = (nir - red) / (nir + red + 1e-5)
        nir_vs_gb = nir - 0.5 * (red + grn)
        bright = (nir + red + grn) / 3.0

        # Filter out non-vegetation (buildings, ski tunnel roof, stadium, roads, snow mound)
        # In MML CIR, roofs/roads/snow are cyan/grey (ndvi < -0.02 and nir < red),
        # while conifers & deciduous trees are maroon/magenta/red (ndvi > 0.01).
        if ndvi < 0.01 or nir < 40.0 or (grn > nir + 35.0):
            continue

        kept.append(t)
        feats.append({
            "nir": nir,
            "red": red,
            "grn": grn,
            "ndvi": ndvi,
            "nir_vs_gb": nir_vs_gb,
            "bright": bright,
            "drop1": t["drop1"],
            "h": t["h"],
        })

    print(f"CIR vegetation filter: kept {len(kept)} / {len(trees)} CHM peaks (dropped {len(trees) - len(kept)} roofs/buildings/poles)")

    nirs = np.array([f["nir"] for f in feats])
    ndvis = np.array([f["ndvi"] for f in feats])
    drops = np.array([f["drop1"] for f in feats])
    brights = np.array([f["bright"] for f in feats])
    nvs = np.array([f["nir_vs_gb"] for f in feats])

    def pct(arr, v):
        return float(np.mean(arr <= v))

    counts = {}
    for t, f in zip(kept, feats):
        np_nir = pct(nirs, f["nir"])
        np_ndvi = pct(ndvis, f["ndvi"])
        np_nv = pct(nvs, f["nir_vs_gb"])
        np_drop = pct(drops, f["drop1"])
        np_br = pct(brights, f["bright"])
        h = f["h"]

        # In MML CIR imagery of Vuokatti boreal forest:
        #  - Deciduous (koivu/haapa/pihlaja): vivid bright red/pink (high NIR, high NDVI, high nir_vs_gb)
        #  - Spruce (kuusi): darkest maroon/purple (low NIR & brightness) + sharpest conical crown (high drop1)
        #  - Pine (manty): intermediate dusty rose/magenta + rounder/flatter crown (lower drop1)
        decid_score = 0.40 * np_nir + 0.35 * np_ndvi + 0.25 * np_nv
        spruce_score = 0.45 * (1.0 - np_nir) + 0.25 * (1.0 - np_br) + 0.30 * np_drop

        if (f["ndvi"] > 0.22 and f["nir"] > 135.0) or (decid_score > 0.80 and f["ndvi"] > 0.16):
            if h < 6.5:
                sp = "rowan"
            elif h > 16.5 and np_nir > 0.88:
                sp = "aspen"
            else:
                sp = "birch"
        elif spruce_score > 0.58 and np_nir < 0.56:
            sp = "spruce"
        else:
            if h < 5.2 and f["drop1"] > 0.25 and t["cr"] < 1.85:
                sp = "juniper"
            else:
                sp = "pine"

        t["sp"] = sp
        counts[sp] = counts.get(sp, 0) + 1

    print("Classified Vuokatti tree species (from MML 2023 CIR + Metsakeskus 1m CHM):")
    for sp, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {sp:8s}: {cnt:4d} ({100.0 * cnt / len(kept):4.1f}%)")
    return kept, counts


def main():
    route_en = load_route_tm35fin()
    es = [p[0] for p in route_en]
    ns = [p[1] for p in route_en]

    # Snap corridor bbox to 4 m grid (clean multiple of 2 m DEM)
    min_e = math.floor((min(es) - ROUTE_BUFFER_M) / 4.0) * 4.0
    max_e = math.ceil((max(es) + ROUTE_BUFFER_M) / 4.0) * 4.0
    min_n = math.floor((min(ns) - ROUTE_BUFFER_M) / 4.0) * 4.0
    max_n = math.ceil((max(ns) + ROUTE_BUFFER_M) / 4.0) * 4.0
    center_e = (min(es) + max(es)) / 2.0
    center_n = (min(ns) + max(ns)) / 2.0

    print(f"Corridor TM35FIN: E={min_e:.0f}..{max_e:.0f} ({max_e-min_e:.0f}m), N={min_n:.0f}..{max_n:.0f} ({max_n-min_n:.0f}m)")

    # 1. Crop MML 2m DEM
    dem_2m, dem_e0, dem_n1, dem_px = crop_geotiff(DEM_TIF, min_e, max_e, min_n, max_n)
    valid_dem = dem_2m[(dem_2m > 50) & (dem_2m < 600)]
    print(f"MML 2m DEM crop: {dem_2m.shape[1]}x{dem_2m.shape[0]} px, ele={valid_dem.min():.2f}..{valid_dem.max():.2f} m (N2000)")

    # Helper to sample exact MML 2m DEM at any (E, N)
    dh, dw = dem_2m.shape
    def sample_dem(e, n):
        c = (e - dem_e0) / dem_px - 0.5
        r = (dem_n1 - n) / dem_px - 0.5
        c0 = max(0, min(dw - 2, int(math.floor(c))))
        r0 = max(0, min(dh - 2, int(math.floor(r))))
        fc = max(0.0, min(1.0, c - c0))
        fr = max(0.0, min(1.0, r - r0))
        return float(
            dem_2m[r0, c0] * (1 - fc) * (1 - fr)
            + dem_2m[r0, c0 + 1] * fc * (1 - fr)
            + dem_2m[r0 + 1, c0] * (1 - fc) * fr
            + dem_2m[r0 + 1, c0 + 1] * fc * fr
        )

    # Downsample DEM to 4m grid for ultra-crisp, compact Three.js terrain mesh
    # (e.g. ~460 x 205 = ~94k vertices? Even better: 6m grid -> ~310 x 138 = 42k vertices = super fast & detailed!)
    step = 3  # 3 * 2m = 6m terrain grid (~306 x 136 = 41,616 vertices)
    dem_sub = dem_2m[::step, ::step]
    grid_h, grid_w = dem_sub.shape
    grid_px = dem_px * step
    print(f"Terrain 3D grid: {grid_w}x{grid_h} ({grid_px:.0f}m spacing, {grid_w*grid_h} vertices)")

    # Quantize DEM to 0.1 m integers relative to min_ele for tiny JSON embedding
    dem_min = float(np.floor(valid_dem.min()))
    dem_q = np.round((dem_sub - dem_min) * 10.0).astype(np.int32)

    # 2. Crop Metsakeskus 1m CHM
    chm_1m, chm_e0, chm_n1, chm_px = crop_geotiff(CHM_TIF, min_e, max_e, min_n, max_n)
    print(f"Metsakeskus 1m CHM crop: {chm_1m.shape[1]}x{chm_1m.shape[0]} px, max canopy={np.nanmax(chm_1m):.1f} m")

    # Compute distance to ski route on 1m CHM grid
    dist_grid = compute_dist_to_route_grid(chm_e0, chm_n1, chm_1m.shape[1], chm_1m.shape[0], chm_px, [(p[0], p[1]) for p in route_en])

    # Detect individual trees from CHM
    raw_trees = detect_trees_from_chm(chm_1m, dist_grid, chm_e0, chm_n1)
    print(f"Detected {len(raw_trees)} CHM tree peaks within {TREE_CORRIDOR_M:.0f}m of ski route")

    # 3. Crop MML 2023 0.5m CIR orthophoto & classify species
    cir_img, cir_e0, cir_n1, cir_px = crop_cir_jp2(CIR_JP2, min_e, max_e, min_n, max_n)
    trees, sp_counts = classify_trees_with_cir(raw_trees, cir_img, cir_e0, cir_n1, cir_px)

    # Also compute exact DEM elevation for every tree and convert to local (x=East, z=South) relative to center
    sp_code = {"pine": 0, "spruce": 1, "birch": 2, "aspen": 3, "rowan": 4, "juniper": 5}
    compact_trees = []
    for t in trees:
        x = round(t["e"] - center_e, 1)
        z = round(-(t["n"] - center_n), 1)  # North is -Z
        y_ground = round(sample_dem(t["e"], t["n"]), 2)
        compact_trees.append([x, z, y_ground, t["h"], t["cr"], sp_code[t["sp"]]])

    # Also compute exact DEM elevation at every GPX trackpoint so the ski route sits 100% flush on real MML 2m terrain!
    route_dem_eles = [round(sample_dem(e, n), 2) for (e, n, _) in route_en]
    route_local = [[round(e - center_e, 2), round(-(n - center_n), 2), de] for (e, n, _), de in zip(route_en, route_dem_eles)]

    # Save compact GIS data JSON
    out = {
        "centerE": round(center_e, 2),
        "centerN": round(center_n, 2),
        "dem": {
            "originX": round(dem_e0 - center_e, 2),
            "originZ": round(-(dem_n1 - center_n), 2),
            "pixelSize": grid_px,
            "width": grid_w,
            "height": grid_h,
            "baseEle": dem_min,
            "scale": 0.1,
            "minEle": round(float(valid_dem.min()), 2),
            "maxEle": round(float(valid_dem.max()), 2),
            "values": dem_q.flatten().tolist(),
        },
        "speciesLegend": ["pine", "spruce", "birch", "aspen", "rowan", "juniper"],
        "speciesCounts": sp_counts,
        "trees": compact_trees,
        "routeLocal": route_local,
    }
    OUT_JSON.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) with {len(compact_trees)} classified real trees!")


if __name__ == "__main__":
    main()
