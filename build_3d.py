import base64
import io
import json
import math
import datetime
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageOps

GPX_PATH = Path("activity_25508988541.gpx")
GIS_JSON = Path("gis_cache/vuokatti_gis_data.json")
BUILDINGS_JSON = Path("gis_cache/vuokatti_buildings.json")
ROADS_JSON = Path("gis_cache/vuokatti_roads.json")
SLOPES_JSON = Path("gis_cache/vuokatti_slopes.json")
TREE_ATLAS = Path("gis_cache/finnish_trees_atlas.png")
CIR_PREVIEW = Path("gis_cache/cir_crop_preview.jpg")
OSM_MAP_JPG = Path("gis_cache/vuokatti_osm_minimap.jpg")
OSM_MAP_META = Path("gis_cache/vuokatti_osm_minimap.json")
PHOTOS_DIR = Path("photos")
OUT_PATH = Path("vuokatti_tapaninpaiva_2026.html")


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def parse_gpx_with_gis(gpx_path: Path, gis: dict):
    tree = ET.parse(gpx_path)
    root = tree.getroot()
    ns = {
        "gpx": "http://www.topografix.com/GPX/1/1",
        "gpxtpx": "http://www.garmin.com/xmlschemas/TrackPointExtension/v1",
    }

    raw_pts = []
    for trkpt in root.findall(".//gpx:trkpt", ns):
        lat = float(trkpt.attrib["lat"])
        lon = float(trkpt.attrib["lon"])
        ele_el = trkpt.find("gpx:ele", ns)
        ele = float(ele_el.text) if ele_el is not None else 155.0
        t_el = trkpt.find("gpx:time", ns)
        t_dt = datetime.datetime.fromisoformat(t_el.text.replace("Z", "+00:00"))
        hr_el = trkpt.find(".//gpxtpx:hr", ns)
        hr = int(hr_el.text) if hr_el is not None else 120
        raw_pts.append({"lat": lat, "lon": lon, "ele": ele, "t": t_dt, "hr": hr})

    route_local = gis["routeLocal"]
    assert len(route_local) == len(raw_pts), "GPX and GIS route point counts must match"

    n = len(raw_pts)
    dem_eles = [p[2] for p in route_local]

    t0 = raw_pts[0]["t"]
    cum_dist = [0.0] * n
    cum_gain = [0.0] * n
    elapsed = [0.0] * n
    moving_time = 0.0

    sm_ele = [
        sum(dem_eles[max(0, i - 1) : min(n, i + 2)]) / len(dem_eles[max(0, i - 1) : min(n, i + 2)])
        for i in range(n)
    ]

    for i in range(1, n):
        d = haversine(raw_pts[i - 1]["lat"], raw_pts[i - 1]["lon"], raw_pts[i]["lat"], raw_pts[i]["lon"])
        dt = (raw_pts[i]["t"] - raw_pts[i - 1]["t"]).total_seconds()
        cum_dist[i] = cum_dist[i - 1] + d
        elapsed[i] = (raw_pts[i]["t"] - t0).total_seconds()
        de = sm_ele[i] - sm_ele[i - 1]
        cum_gain[i] = cum_gain[i - 1] + (de if de > 0 else 0.0)
        if dt > 0 and (d / dt) * 3.6 > 1.5:
            moving_time += dt

    speeds = []
    for i in range(n):
        j = i
        while j > 0 and elapsed[i] - elapsed[j] < 3.0:
            j -= 1
        k = i
        while k < n - 1 and elapsed[k] - elapsed[i] < 3.0:
            k += 1
        dt = elapsed[k] - elapsed[j]
        dd = cum_dist[k] - cum_dist[j]
        v = min(38.0, (dd / dt) * 3.6) if dt > 0.5 else 0.0
        speeds.append(round(v, 1))

    # Compute normalized (u, v) on Vuokatti OSM minimap for pixel-perfect live tracking
    osm_meta = json.loads(OSM_MAP_META.read_text(encoding="utf-8")) if OSM_MAP_META.exists() else None
    def latlon_to_osm_uv(lat_deg, lon_deg):
        if not osm_meta:
            return 0.5, 0.5
        z = osm_meta["zoom"]
        n2 = 2.0 ** z
        fx = (lon_deg + 180.0) / 360.0 * n2
        fy = (1.0 - math.asinh(math.tan(math.radians(lat_deg))) / math.pi) / 2.0 * n2
        u = (fx - osm_meta["fx0"]) / (osm_meta["fx1"] - osm_meta["fx0"])
        v = (fy - osm_meta["fy0"]) / (osm_meta["fy1"] - osm_meta["fy0"])
        return round(u, 4), round(v, 4)

    eet = datetime.timezone(datetime.timedelta(hours=2))
    points = []
    for i, p in enumerate(raw_pts):
        lx, lz, dele = route_local[i]
        ou, ov = latlon_to_osm_uv(p["lat"], p["lon"])
        points.append([
            lx,
            lz,
            dele,
            round(elapsed[i], 1),
            round(cum_dist[i], 1),
            p["hr"],
            speeds[i],
            round(cum_gain[i], 1),
            ou,
            ov,
        ])

    hi_idx = max(range(n), key=lambda i: dem_eles[i])
    lo_idx = min(range(n), key=lambda i: dem_eles[i])
    # Toughest spot: max HR + steep uphill climb
    hard_idx = max(
        range(10, n - 10),
        key=lambda i: (raw_pts[i]["hr"] - 100)
        + max(0.0, (dem_eles[i + 6] - dem_eles[i - 4]) / max(5.0, cum_dist[i + 6] - cum_dist[i - 4])) * 600.0,
    )
    hard_slope = (dem_eles[min(n - 1, hard_idx + 6)] - dem_eles[max(0, hard_idx - 4)]) / max(
        5.0, cum_dist[min(n - 1, hard_idx + 6)] - cum_dist[max(0, hard_idx - 4)]
    )
    hrs = [p["hr"] for p in raw_pts]

    meta = {
        "title": "Vuokatti – Tapaninpäivän Hiihto 2026",
        "subtitle": "Sotkamo • Perinteinen hiihto • 26.12.2026",
        "startTimeEET": raw_pts[0]["t"].astimezone(eet).strftime("%H:%M"),
        "endTimeEET": raw_pts[-1]["t"].astimezone(eet).strftime("%H:%M"),
        "startEpochMs": int(raw_pts[0]["t"].timestamp() * 1000),
        "distanceKm": round(cum_dist[-1] / 1000.0, 2),
        "elapsedSec": int(elapsed[-1]),
        "movingSec": int(moving_time),
        "eleMin": round(min(dem_eles), 1),
        "eleMax": round(max(dem_eles), 1),
        "eleGain": round(cum_gain[-1], 0),
        "hrMin": min(hrs),
        "hrAvg": round(sum(hrs) / len(hrs)),
        "hrMax": max(hrs),
        "speedMax": round(max(speeds), 1),
        "hiIdx": hi_idx,
        "loIdx": lo_idx,
        "hardIdx": hard_idx,
        "hardTimeSec": round(elapsed[hard_idx], 1),
        "hardHr": raw_pts[hard_idx]["hr"],
        "hardSlopePct": round(hard_slope * 100.0, 1),
        "hardDistKm": round(cum_dist[hard_idx] / 1000.0, 2),
        "treeCount": len(gis["trees"]),
        "speciesCounts": gis["speciesCounts"],
    }
    return meta, points, raw_pts


def process_trip_photos(photos_dir: Path, raw_pts: list, points: list):
    """Match all trip photos to exact GPX trackpoints by EXIF timestamp and encode thumb + full JPEG."""
    if not photos_dir.exists():
        return []
    eet = datetime.timezone(datetime.timedelta(hours=2))
    t0 = raw_pts[0]["t"]
    photos_out = []

    for idx, p in enumerate(sorted(photos_dir.glob("*.jpg"))):
        im = Image.open(p)
        exif = im.getexif()
        ifd = exif.get_ifd(34665)
        dt_str = ifd.get(36867) or exif.get(306)
        if dt_str:
            dt_local = datetime.datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S").replace(tzinfo=eet)
        else:
            dt_local = datetime.datetime.strptime(p.stem, "%Y%m%d_%H%M%S").replace(tzinfo=eet)

        # Find exact nearest GPX trackpoint by timestamp
        best_i = min(range(len(raw_pts)), key=lambda i: abs((raw_pts[i]["t"] - dt_local).total_seconds()))
        pt = points[best_i]  # [x, z, ele, elapsed_s, dist_m, hr, speed, gain]

        # Correct EXIF orientation
        im_up = ImageOps.exif_transpose(im).convert("RGB")

        # 1. Square center-cropped thumbnail (112x112)
        w, h = im_up.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        thumb = im_up.crop((left, top, left + side, top + side)).resize((112, 112), Image.Resampling.LANCZOS)
        tbuf = io.BytesIO()
        thumb.save(tbuf, format="JPEG", quality=80, optimize=True)
        thumb_uri = "data:image/jpeg;base64," + base64.b64encode(tbuf.getvalue()).decode("ascii")

        # 2. High-res viewer image (max 1100px longest side)
        full = im_up.copy()
        full.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
        fbuf = io.BytesIO()
        full.save(fbuf, format="JPEG", quality=82, optimize=True)
        full_uri = "data:image/jpeg;base64," + base64.b64encode(fbuf.getvalue()).decode("ascii")

        photos_out.append({
            "id": idx,
            "name": p.name,
            "timeStr": dt_local.strftime("%H:%M:%S"),
            "shortTime": dt_local.strftime("%H:%M"),
            "gpxIdx": best_i,
            "elapsedSec": pt[3],
            "x": pt[0],
            "z": pt[1],
            "ele": pt[2],
            "distKm": round(pt[4] / 1000.0, 2),
            "hr": pt[5],
            "speed": pt[6],
            "thumb": thumb_uri,
            "full": full_uri,
        })
        print(f"  Photo #{idx+1}: {p.name} @ {dt_local.strftime('%H:%M:%S')} -> {pt[4]/1000:.2f} km, {pt[2]:.1f} m, {pt[5]} bpm ({len(fbuf.getvalue())/1024:.0f} KB)")

    # Gently fan out closely clustered photos (within 25m of each other) in screen-space offset
    for i in range(len(photos_out)):
        cluster = [j for j in range(len(photos_out)) if math.hypot(photos_out[i]["x"] - photos_out[j]["x"], photos_out[i]["z"] - photos_out[j]["z"]) < 35.0]
        if len(cluster) > 1:
            pos_in_cluster = cluster.index(i)
            mid = (len(cluster) - 1) / 2.0
            photos_out[i]["fanX"] = round((pos_in_cluster - mid) * 56)
            photos_out[i]["fanY"] = -abs(pos_in_cluster - mid) * 10
        else:
            photos_out[i]["fanX"] = 0
            photos_out[i]["fanY"] = 0

    return photos_out


def encode_tree_atlas_webp(path: Path) -> str:
    im = Image.open(path).convert("RGBA")
    im = im.resize((1152, 576), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=86, method=5)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    print(f"Encoded tree atlas WebP: {len(buf.getvalue()) / 1024:.1f} KB")
    return "data:image/webp;base64," + b64


def encode_cir_jpeg(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    print(f"Encoded CIR overlay JPEG: {len(data) / 1024:.1f} KB")
    return "data:image/jpeg;base64," + b64


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Vuokatti 3D – Tapaninpäivän Hiihto 26.12.2026 (MML DEM + Metsäkeskus CHM + Kuvat)</title>
<style>
  :root {
    --bg: #0b1322;
    --panel: rgba(11, 20, 36, 0.78);
    --panel-border: rgba(165, 210, 255, 0.22);
    --text: #eef6ff;
    --muted: #9bb5d4;
    --accent: #38bdf8;
    --accent-2: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif;
    user-select: none;
  }
  #canvas-wrap { position: fixed; inset: 0; width: 100%; height: 100%; }
  canvas#gl { display: block; width: 100%; height: 100%; }

  .glass {
    background: var(--panel);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--panel-border);
    border-radius: 14px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38);
  }

  /* Header card (top-left) */
  #header {
    position: fixed; top: 16px; left: 16px; z-index: 20;
    padding: 13px 16px;
    max-width: 390px;
  }
  #header .eyebrow {
    font-size: 10.5px; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--accent); font-weight: 700; margin-bottom: 3px;
  }
  #header h1 {
    font-size: 18px; font-weight: 700; line-height: 1.2;
    background: linear-gradient(135deg, #ffffff 20%, #bae6fd 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  #header .sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  #header .gis-badge {
    margin-top: 7px; padding: 5px 8px; border-radius: 8px;
    background: rgba(56, 189, 248, 0.11);
    border: 1px solid rgba(56, 189, 248, 0.24);
    font-size: 10.5px; color: #cceaff; line-height: 1.35;
  }
  .summary-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
    margin-top: 10px; padding-top: 9px;
    border-top: 1px solid rgba(255,255,255,0.1);
  }
  .stat-mini .v { font-size: 13.5px; font-weight: 700; color: #fff; }
  .stat-mini .l { font-size: 9.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }

  /* Controls panel (top-right) */
  #controls {
    position: fixed; top: 16px; right: 16px; z-index: 20;
    padding: 12px 14px; width: 274px;
    display: flex; flex-direction: column; gap: 9px;
    transition: transform 0.25s ease, opacity 0.25s ease;
  }
  #controls.collapsed {
    transform: translateX(calc(100% + 24px));
    opacity: 0; pointer-events: none;
  }
  #toggle-controls {
    position: fixed; top: 16px; right: 16px; z-index: 25;
    width: 36px; height: 36px; border-radius: 10px;
    display: none; align-items: center; justify-content: center;
    cursor: pointer; color: var(--text); font-size: 16px;
  }
  .ctrl-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.1em;
    color: var(--muted); font-weight: 700;
  }
  .ctrl-head button {
    background: none; border: none; color: var(--muted); cursor: pointer; font-size: 14px;
    padding: 2px 6px; border-radius: 6px;
  }
  .ctrl-head button:hover { color: #fff; background: rgba(255,255,255,0.08); }

  .ctrl-group { display: flex; flex-direction: column; gap: 4px; }
  .ctrl-label { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  .btn-row { display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; }
  .btn-row.cols-3 { grid-template-columns: repeat(3, 1fr); }
  .btn {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    color: var(--text);
    padding: 5px 7px; border-radius: 8px;
    font-size: 11.5px; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
    text-align: center;
  }
  .btn:hover { background: rgba(56, 189, 248, 0.18); border-color: rgba(56, 189, 248, 0.5); }
  .btn.active {
    background: linear-gradient(135deg, rgba(56,189,248,0.34), rgba(14,165,233,0.22));
    border-color: var(--accent);
    color: #fff;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.25);
  }
  .btn.amber {
    background: linear-gradient(135deg, rgba(245,158,11,0.28), rgba(217,119,6,0.18));
    border-color: rgba(251,191,36,0.65);
    color: #fef3c7;
  }
  .btn.amber:hover { background: rgba(245,158,11,0.42); }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .legend-bar { height: 7px; border-radius: 4px; width: 100%; margin-top: 2px; }
  .legend-labels { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); }

  /* Bottom HUD */
  #hud {
    position: fixed; left: 16px; right: 16px; bottom: 16px; z-index: 20;
    padding: 11px 16px 10px 16px;
    display: flex; flex-direction: column; gap: 7px;
    max-width: 1120px; margin: 0 auto;
  }
  .hud-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .play-controls { display: flex; align-items: center; gap: 8px; }
  #play-btn {
    width: 36px; height: 36px; border-radius: 50%;
    border: 1px solid var(--accent);
    background: linear-gradient(135deg, #38bdf8, #0284c7);
    color: #031525; font-weight: 800; font-size: 15px;
    cursor: pointer; display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 14px rgba(56, 189, 248, 0.4);
  }
  .speed-pill {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    color: var(--text);
    padding: 5px 10px; border-radius: 20px; font-size: 12px; font-weight: 700;
    cursor: pointer;
  }
  .speed-pill:hover { border-color: var(--accent); }

  .telemetry { display: flex; flex-wrap: wrap; gap: 15px; align-items: baseline; }
  .tel-item { display: flex; flex-direction: column; min-width: 66px; }
  .tel-item .tv { font-size: 15.5px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .tel-item .tl { font-size: 9.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .tel-item.hr .tv { color: #fb7185; }
  .tel-item.spd .tv { color: #38bdf8; }
  .tel-item.ele .tv { color: #a7f3d0; }

  #chart-wrap {
    position: relative; width: 100%; height: 64px; cursor: pointer;
    border-radius: 8px; overflow: hidden;
    background: rgba(4, 10, 20, 0.45);
    border: 1px solid rgba(255,255,255,0.08);
  }
  #profile-canvas { width: 100%; height: 100%; display: block; }

  /* 3D projected labels & clickable photo thumbnails */
  #labels-layer { position: fixed; inset: 0; pointer-events: none; z-index: 12; overflow: hidden; }
  .pin-label {
    position: absolute; transform: translate(-50%, -100%);
    background: rgba(9, 18, 34, 0.84);
    border: 1px solid rgba(186, 230, 253, 0.35);
    color: #f0f9ff; padding: 4px 8px; border-radius: 8px;
    font-size: 11px; font-weight: 600; white-space: nowrap;
    box-shadow: 0 4px 12px rgba(0,0,0,0.35);
    backdrop-filter: blur(6px);
  }
  .pin-label span { color: var(--accent); font-weight: 700; }

  .photo-pin {
    position: absolute;
    transform: translate(-50%, -100%);
    pointer-events: auto;
    cursor: pointer;
    display: flex; flex-direction: column; align-items: center;
    opacity: 0.86;
    transition: transform 0.16s ease, opacity 0.16s ease, z-index 0.1s;
    z-index: 14;
  }
  .photo-pin:hover {
    transform: translate(-50%, -100%) scale(1.26);
    opacity: 1;
    z-index: 30;
  }
  .photo-pin-card {
    width: 36px; height: 36px;
    border-radius: 7px;
    border: 1.8px solid rgba(251, 191, 36, 0.85);
    background: #0b1322;
    overflow: hidden;
    box-shadow: 0 4px 12px rgba(0,0,0,0.45);
    position: relative;
  }
  .photo-pin-card img {
    width: 100%; height: 100%; object-fit: cover; display: block;
  }
  .photo-pin-time {
    margin-top: 2px;
    background: rgba(9, 18, 34, 0.88);
    border: 1px solid rgba(251, 191, 36, 0.55);
    color: #fde68a;
    font-size: 9.5px; font-weight: 700;
    padding: 1px 5px; border-radius: 6px;
    white-space: nowrap;
  }

  /* Lightbox Modal */
  #lightbox {
    position: fixed; inset: 0; z-index: 100;
    background: rgba(4, 9, 18, 0.88);
    backdrop-filter: blur(12px);
    display: none; align-items: center; justify-content: center;
    padding: 20px;
  }
  #lightbox.open { display: flex; }
  .lb-box {
    max-width: 960px; max-height: 92vh; width: 100%;
    display: flex; flex-direction: column; overflow: hidden;
    background: rgba(12, 22, 39, 0.96);
    border: 1px solid rgba(186, 230, 253, 0.25);
    border-radius: 16px;
    box-shadow: 0 24px 60px rgba(0,0,0,0.65);
  }
  .lb-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 16px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    gap: 10px;
  }
  .lb-title { font-size: 14px; font-weight: 700; color: #fff; }
  .lb-meta { font-size: 12px; color: var(--muted); }
  .lb-actions { display: flex; gap: 8px; align-items: center; }
  .lb-img-wrap {
    position: relative; flex: 1; min-height: 240px; max-height: 70vh;
    background: #050a14;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden;
  }
  .lb-img-wrap img {
    max-width: 100%; max-height: 70vh; object-fit: contain; display: block;
  }
  .lb-nav {
    position: absolute; top: 50%; transform: translateY(-50%);
    width: 42px; height: 42px; border-radius: 50%;
    background: rgba(11, 20, 36, 0.78);
    border: 1px solid rgba(255,255,255,0.25);
    color: #fff; font-size: 20px; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
  }
  .lb-nav:hover { background: rgba(56, 189, 248, 0.45); border-color: var(--accent); }
  #lb-prev { left: 14px; }
  #lb-next { right: 14px; }
  .lb-strip {
    display: flex; gap: 6px; padding: 10px 14px; overflow-x: auto;
    border-top: 1px solid rgba(255,255,255,0.08);
    justify-content: center;
  }
  .lb-strip img {
    width: 48px; height: 48px; object-fit: cover; border-radius: 7px;
    cursor: pointer; border: 2px solid transparent; opacity: 0.65;
    transition: all 0.15s;
  }
  .lb-strip img:hover { opacity: 1; }
  .lb-strip img.active { border-color: #fbbf24; opacity: 1; transform: scale(1.06); }

  #hint {
    position: fixed; bottom: 158px; left: 16px; z-index: 15;
    font-size: 11px; color: rgba(238, 246, 255, 0.9);
    background: rgba(11, 20, 36, 0.62);
    border: 1px solid rgba(165, 210, 255, 0.18);
    padding: 4px 10px; border-radius: 20px;
    backdrop-filter: blur(8px);
    pointer-events: none;
  }

  /* Auto-photo pause showcase card */
  #auto-photo-card {
    position: fixed; left: 50%; bottom: 162px; z-index: 60;
    transform: translate(-50%, 18px) scale(0.95);
    opacity: 0; pointer-events: none;
    width: min(440px, calc(100vw - 32px));
    background: rgba(10, 18, 34, 0.92);
    backdrop-filter: blur(16px);
    border: 1.5px solid rgba(251, 191, 36, 0.65);
    border-radius: 16px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.65), 0 0 24px rgba(251, 191, 36, 0.18);
    overflow: hidden;
    transition: opacity 0.25s ease, transform 0.25s ease;
  }
  #auto-photo-card.show {
    opacity: 1; pointer-events: auto;
    transform: translate(-50%, 0) scale(1);
  }
  .ap-img-box {
    width: 100%; max-height: 250px; background: #040914;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; position: relative;
  }
  .ap-img-box img { width: 100%; max-height: 250px; object-fit: contain; display: block; }
  .ap-badge {
    position: absolute; top: 10px; left: 10px;
    background: rgba(9, 18, 34, 0.85);
    border: 1px solid rgba(251, 191, 36, 0.6);
    color: #fde68a; font-size: 11px; font-weight: 700;
    padding: 3px 9px; border-radius: 20px;
  }
  .ap-body { padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .ap-info { font-size: 12px; color: var(--text); line-height: 1.35; }
  .ap-info small { color: var(--muted); display: block; font-size: 11px; }
  .ap-btns { display: flex; gap: 6px; flex-shrink: 0; }
  .ap-prog-track { height: 4px; background: rgba(255,255,255,0.1); width: 100%; }
  #ap-prog-bar { height: 100%; width: 100%; background: linear-gradient(90deg, #fbbf24, #38bdf8); transition: width 0.08s linear; }

  #audio-btn.active {
    background: linear-gradient(135deg, rgba(251,113,133,0.34), rgba(244,63,94,0.22));
    border-color: #fb7185; color: #ffe4e6;
    box-shadow: 0 0 12px rgba(251, 113, 133, 0.35);
  }
  .hr-pulse { display: inline-block; transition: transform 0.09s ease; }
  .hr-pulse.beat { transform: scale(1.32); }

  /* Iconic "HAVUJA, PERKELE!" shout banner */
  #havuja-banner {
    position: fixed; left: 50%; top: 18%; z-index: 70;
    transform: translate(-50%, -20px) scale(0.7);
    opacity: 0; pointer-events: none;
    background: linear-gradient(135deg, rgba(0, 56, 147, 0.94), rgba(15, 23, 42, 0.96));
    border: 2.5px solid #facc15;
    border-radius: 18px;
    padding: 14px 28px;
    text-align: center;
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.7), 0 0 32px rgba(250, 204, 21, 0.45);
    transition: opacity 0.22s ease, transform 0.26s cubic-bezier(0.22, 1.4, 0.36, 1);
  }
  #havuja-banner.show {
    opacity: 1;
    transform: translate(-50%, 0) scale(1);
  }
  #havuja-banner .shout {
    font-size: clamp(22px, 3.6vw, 38px);
    font-weight: 900;
    letter-spacing: 0.04em;
    color: #fef08a;
    text-shadow: 0 3px 14px rgba(0,0,0,0.85);
    text-transform: uppercase;
  }
  #havuja-banner .sub-shout {
    font-size: 12.5px; font-weight: 700; color: #bae6fd; margin-top: 4px;
  }

  /* Live Vuokatti OpenStreetMap Minimap */
  #minimap-box {
    position: fixed; left: 16px; bottom: 186px; z-index: 18;
    width: 244px;
    border-radius: 12px; overflow: hidden;
    background: rgba(11, 20, 36, 0.84);
    border: 1px solid rgba(165, 210, 255, 0.30);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.48);
    backdrop-filter: blur(10px);
    cursor: pointer;
    transition: width 0.2s ease, opacity 0.2s ease;
  }
  #minimap-box.hidden { display: none; }
  #minimap-canvas { width: 100%; height: auto; display: block; aspect-ratio: 560 / 239; }
  .mm-bar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 3px 8px; font-size: 9.5px; color: var(--muted);
    background: rgba(8, 15, 28, 0.90);
    border-top: 1px solid rgba(255,255,255,0.08);
  }
  .mm-bar b { color: #e0f2fe; }

  #offline-msg {
    display: none; position: fixed; inset: 0; z-index: 99;
    background: #0b1322; color: #fff; align-items: center; justify-content: center;
    padding: 24px; text-align: center;
  }

  @media (max-width: 820px), (max-height: 520px) {
    #minimap-box {
      left: 10px; top: 48px; bottom: auto;
      width: 136px;
      border-radius: 9px;
    }
    #minimap-box.expanded { width: min(290px, calc(100vw - 20px)); z-index: 35; }
    .mm-bar { padding: 2px 6px; font-size: 8.5px; }
    #header {
      top: 10px; left: 10px;
      padding: 7px 11px;
      max-width: calc(100% - 62px);
      border-radius: 12px;
    }
    #header .eyebrow, #header .sub, #header .gis-badge, #header .summary-grid { display: none; }
    #header h1 { font-size: 13.5px; line-height: 1.15; }

    #toggle-controls { top: 10px; right: 10px; width: 34px; height: 34px; font-size: 15px; }
    #controls {
      top: 10px; right: 10px; width: min(260px, calc(100vw - 20px));
      max-height: calc(100vh - 120px); overflow-y: auto;
      padding: 10px 12px; gap: 7px;
    }

    #hud {
      left: 8px; right: 8px; bottom: 8px;
      padding: 7px 10px 7px 10px;
      gap: 5px; border-radius: 12px;
    }
    .hud-top { gap: 6px; flex-wrap: nowrap; justify-content: space-between; }
    .play-controls { gap: 5px; flex-shrink: 0; }
    #play-btn { width: 32px; height: 32px; font-size: 13px; }
    .speed-pill { padding: 4px 7px; font-size: 11px; }
    #reset-btn, #audio-btn { display: none; }

    .telemetry { gap: 9px; flex-wrap: nowrap; overflow: hidden; }
    .tel-item { min-width: 0; }
    .tel-item .tv { font-size: 12.5px; white-space: nowrap; }
    .tel-item .tl { font-size: 8.5px; }
    .tel-item.hide-mobile { display: none; }

    #chart-wrap { height: 34px; }
    #hint { display: none; }

    .photo-pin-card { width: 34px; height: 34px; border-width: 2px; }
    .photo-pin-time { font-size: 8.5px; padding: 1px 4px; }
    .pin-label { font-size: 9.5px; padding: 2px 6px; }

    #auto-photo-card { bottom: 96px; width: min(320px, calc(100vw - 20px)); }
    .ap-img-box, .ap-img-box img { max-height: 165px; }
    .ap-body { padding: 7px 10px; }
    .ap-info { font-size: 11px; }

    #havuja-banner { top: 56px; padding: 9px 16px; max-width: calc(100vw - 24px); }
    #havuja-banner .shout { font-size: 19px; }
    #havuja-banner .sub-shout { font-size: 10.5px; }
  }
</style>
</head>
<body>

<div id="canvas-wrap"><canvas id="gl"></canvas></div>
<div id="labels-layer"></div>

<!-- Header -->
<div id="header" class="glass">
  <div class="eyebrow">❄️ VUOKATTI 3D • ETRS-TM35FIN Q5232E</div>
  <h1>Tapaninpäivän Hiihto 2026</h1>
  <div class="sub" id="sub-meta">Sotkamo • Perinteinen hiihto • 26.12.2026</div>
  <div class="gis-badge" id="gis-badge"></div>
  <div class="summary-grid">
    <div class="stat-mini"><div class="v" id="s-dist">–</div><div class="l">Matka</div></div>
    <div class="stat-mini"><div class="v" id="s-time">–</div><div class="l">Kesto</div></div>
    <div class="stat-mini"><div class="v" id="s-gain">–</div><div class="l">Nousu</div></div>
    <div class="stat-mini"><div class="v" id="s-hr">–</div><div class="l">Keskisyke</div></div>
  </div>
</div>

<button id="toggle-controls" class="glass" title="Näytä asetukset">⚙️</button>

<!-- Controls Panel -->
<div id="controls" class="glass">
  <div class="ctrl-head">
    <span>3D-näkymä &amp; aineistot</span>
    <button id="hide-controls" title="Piilota paneeli">✕</button>
  </div>

  <div class="ctrl-group">
    <div class="ctrl-label"><span>Kamera</span></div>
    <div class="btn-row">
      <button class="btn" data-cam="orbit">Vapaa 3D</button>
      <button class="btn active" data-cam="chase">Seuraa</button>
      <button class="btn" data-cam="overview">Kiertokuva</button>
      <button class="btn" data-cam="fpv">Hiihtäjän silmin</button>
    </div>
  </div>

  <div class="ctrl-group">
    <div class="ctrl-label"><span>Reitin väritys</span></div>
    <div class="btn-row cols-3">
      <button class="btn active" data-color="hr">Syke</button>
      <button class="btn" data-color="speed">Vauhti</button>
      <button class="btn" data-color="ele">Korkeus</button>
    </div>
    <div id="legend-bar" class="legend-bar"></div>
    <div class="legend-labels"><span id="leg-min">65 bpm</span><span id="leg-mid">120</span><span id="leg-max">162 bpm</span></div>
  </div>

  <div class="ctrl-group">
    <div class="ctrl-label"><span>Maastopinta &amp; tunnelma</span></div>
    <div class="btn-row">
      <button class="btn active" data-surface="snow">❄️ Talvilumi</button>
      <button class="btn" data-surface="cir">🛰️ Vääräväri</button>
      <button class="btn active" data-mood="day">☀️ Kaamospäivä</button>
      <button class="btn" data-mood="aurora">🌙 Yöhiihto</button>
    </div>
  </div>

  <div class="ctrl-group">
    <div class="ctrl-label">
      <span>Korkeuseron korostus</span>
      <span id="exag-val">1.5×</span>
    </div>
    <input type="range" id="exag-slider" min="1.0" max="3.5" step="0.1" value="1.5" />
  </div>

  <div class="ctrl-group">
    <div class="btn-row">
      <button class="btn active" id="btn-photos">📷 Kuvat (8)</button>
      <button class="btn amber" id="btn-gallery">🖼️ Galleria</button>
    </div>
    <div class="btn-row" style="margin-top:3px;">
      <button class="btn active" id="btn-autopause" title="Pysähdy hetkeksi jokaisen kuvan kohdalla">⏸️ Kuvatauko</button>
      <button class="btn" id="btn-audio-ctrl" title="Sydämen syke päälle/pois (F)">🔇 Syke (F)</button>
    </div>
    <div class="btn-row cols-3" style="margin-top:3px;">
      <button class="btn" id="btn-sfx-s" title="Sauvojen ääni (S)">🎿 Sauvat</button>
      <button class="btn amber" id="btn-sfx-h" title="Havuja, perkele! (H)">🔥 Havuja!</button>
      <button class="btn" id="btn-sfx-d" title="Raskas hengitys (D)">💨 Hengitys</button>
    </div>
    <div class="btn-row cols-3" style="margin-top:3px;">
      <button class="btn active" id="btn-trees">🌲 Puut</button>
      <button class="btn active" id="btn-map">🗺️ Kartta</button>
      <button class="btn active" id="btn-snow">❄️ Lumi</button>
    </div>
    <div class="btn-row" style="margin-top:3px;">
      <button class="btn active" id="btn-pins">📍 Pisteet</button>
      <button class="btn active" id="btn-herring-sfx">🎿 Haarakäyntiääni</button>
    </div>
  </div>
</div>

<!-- Live OpenStreetMap Vuokatti Minimap -->
<div id="minimap-box" title="Klikkaa suurentaaksesi / pienentääksesi karttaa">
  <canvas id="minimap-canvas" width="560" height="239"></canvas>
  <div class="mm-bar"><b>🗺️ Vuokatti</b><span>© OpenStreetMap</span></div>
</div>

<div id="hint">Näppäimet: <b>S</b> sauvat • <b>H</b> Havuja! • <b>D</b> raskas hengitys • <b>F</b> syke (on/off) • <b>Välilyönti</b> toisto</div>

<!-- Iconic "Havuja, perkele!" Shout Banner -->
<div id="havuja-banner">
  <div class="shout">🌲 HAVUJA, PERKELE!! 🔥</div>
  <div class="sub-shout" id="havuja-sub">Pahin nousu • 162 bpm • +12.4%</div>
</div>

<!-- Auto-Photo Pause Showcase Card -->
<div id="auto-photo-card">
  <div class="ap-img-box">
    <img id="ap-img" alt="Reitin kuva" />
    <div class="ap-badge" id="ap-badge">📷 Kuva 1 / 8 • 11:45</div>
  </div>
  <div class="ap-body">
    <div class="ap-info" id="ap-info">Matka 2.75 km<small>163.4 m • 139 bpm</small></div>
    <div class="ap-btns">
      <button class="btn" id="ap-open-lb" title="Avaa koko ruudulla">🔍</button>
      <button class="btn amber" id="ap-resume">Jatka ▶</button>
    </div>
  </div>
  <div class="ap-prog-track"><div id="ap-prog-bar"></div></div>
</div>

<!-- Bottom HUD -->
<div id="hud" class="glass">
  <div class="hud-top">
    <div class="play-controls">
      <button id="play-btn" title="Käynnistä / Tauko (Välilyönti)">▶</button>
      <button id="reset-btn" class="speed-pill" title="Alkuun">⏮</button>
      <button id="speed-btn" class="speed-pill" title="Toistonopeus">5×</button>
      <button id="audio-btn" class="speed-pill" title="Sydämen syke &amp; sauvojen äänet päälle/pois">🔇 Äänet</button>
    </div>
    <div class="telemetry">
      <div class="tel-item hide-mobile"><div class="tv" id="t-clock">11:20</div><div class="tl">Kello</div></div>
      <div class="tel-item"><div class="tv" id="t-dist">0.00 km</div><div class="tl">Matka</div></div>
      <div class="tel-item ele hide-mobile"><div class="tv" id="t-ele">155 m</div><div class="tl">Korkeus (N2000)</div></div>
      <div class="tel-item hr"><div class="tv"><span class="hr-pulse" id="hr-heart">❤️</span> <span id="t-hr">97 bpm</span></div><div class="tl">Syke</div></div>
      <div class="tel-item spd"><div class="tv" id="t-spd">0.0 km/h</div><div class="tl">Vauhti</div></div>
      <div class="tel-item hide-mobile"><div class="tv" id="t-gain">0 m</div><div class="tl">Nousu</div></div>
    </div>
  </div>
  <div id="chart-wrap" title="Klikkaa tai vedä siirtyäksesi reitillä (keltaiset pisteet = valokuvat)">
    <canvas id="profile-canvas"></canvas>
  </div>
</div>

<!-- Photo Lightbox Modal -->
<div id="lightbox">
  <div class="lb-box">
    <div class="lb-head">
      <div>
        <div class="lb-title" id="lb-title">Kuva 1 / 8</div>
        <div class="lb-meta" id="lb-meta">Klo 11:45 • 2.40 km • 158 m • 128 bpm</div>
      </div>
      <div class="lb-actions">
        <button class="btn amber" id="lb-jump">📍 Siirry tähän kohtaan</button>
        <button class="btn" id="lb-close">✕ Sulje</button>
      </div>
    </div>
    <div class="lb-img-wrap">
      <button class="lb-nav" id="lb-prev" title="Edellinen (←)">‹</button>
      <img id="lb-img" alt="Hiihtoreissun kuva" />
      <button class="lb-nav" id="lb-next" title="Seuraava (→)">›</button>
    </div>
    <div class="lb-strip" id="lb-strip"></div>
  </div>
</div>

<div id="offline-msg">
  <div>
    <h2>Three.js-kirjastoa ei voitu ladata</h2>
    <p style="margin-top:8px;color:#9bb5d4;">Tämä 3D-esitys lataa Three.js-moottorin verkosta (cdn.jsdelivr.net). Tarkista internetyhteys ja lataa sivu uudelleen.</p>
  </div>
</div>

<!-- Embedded Real GIS Data + Tree Atlas + CIR Overlay + Trip Photos -->
<script>
window.TRACK_META = __TRACK_META__;
window.TRACK_POINTS = __TRACK_POINTS__;
window.DEM_DATA = __DEM_DATA__;
window.TREE_DATA = __TREE_DATA__;
window.BUILDING_DATA = __BUILDING_DATA__;
window.ROAD_DATA = __ROAD_DATA__;
window.SLOPES_DATA = __SLOPES_DATA__;
window.PHOTO_DATA = __PHOTO_DATA__;
window.TREE_ATLAS_URI = "__TREE_ATLAS_URI__";
window.CIR_TEX_URI = "__CIR_TEX_URI__";
window.OSM_MAP_URI = "__OSM_MAP_URI__";
</script>

<!-- Three.js (UMD for 100% file:// compatibility) -->
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>

<script>
(function() {
  if (typeof THREE === 'undefined') {
    document.getElementById('offline-msg').style.display = 'flex';
    return;
  }

  const META = window.TRACK_META;
  const PTS = window.TRACK_POINTS;
  const DEM = window.DEM_DATA;
  const TREES = window.TREE_DATA;
  const BUILDINGS = window.BUILDING_DATA || [];
  const ROADS = window.ROAD_DATA || [];
  const SLOPES = window.SLOPES_DATA || null;
  const PHOTOS = window.PHOTO_DATA || [];
  const N = PTS.length;
  const TOTAL_TIME = PTS[N - 1][3];
  const BASE_ELE = DEM.minEle;

  // Populate header
  document.getElementById('sub-meta').textContent =
    `Sotkamo • Perinteinen hiihto • 26.12.2026 klo ${META.startTimeEET}–${META.endTimeEET}`;
  const sp = META.speciesCounts;
  const decidPct = Math.round(((sp.birch || 0) + (sp.aspen || 0) + (sp.rowan || 0)) * 100 / META.treeCount);
  const pinePct = Math.round((sp.pine || 0) * 100 / META.treeCount);
  const sprucePct = Math.round((sp.spruce || 0) * 100 / META.treeCount);
  document.getElementById('gis-badge').innerHTML =
    `📡 <b>MML 2 m DEM + Metsäkeskus 1 m CHM + MML 2023 CIR</b><br>` +
    `🌲 ${META.treeCount.toLocaleString('fi-FI')} puuta (mänty ${pinePct}%, kuusi ${sprucePct}%, lehtipuu ${decidPct}%) • 📷 ${PHOTOS.length} kuvaa`;

  document.getElementById('s-dist').textContent = META.distanceKm.toFixed(2) + ' km';
  const h = Math.floor(META.elapsedSec / 3600);
  const m = Math.floor((META.elapsedSec % 3600) / 60);
  document.getElementById('s-time').textContent = `${h} h ${String(m).padStart(2,'0')} min`;
  document.getElementById('s-gain').textContent = `+${Math.round(META.eleGain)} m`;
  document.getElementById('s-hr').textContent = `${META.hrAvg} bpm`;
  document.getElementById('btn-photos').textContent = `📷 Kuvat (${PHOTOS.length})`;

  // State
  let verticalExag = 1.5;
  let colorMode = 'hr';
  let cameraMode = 'chase';
  let mood = 'day';
  let surfaceMode = 'snow';
  let isPlaying = true;
  let showTrees = true;
  let showSnow = true;
  let showPins = true;
  let showPhotos = true;
  const speedSteps = [1, 3, 5, 10, 25, 60, 120];
  let speedStepIdx = 2; // default 5x (scenic pace!)
  let playTime = 0;

  function eleToY(ele) {
    return (ele - BASE_ELE) * verticalExag;
  }

  function rampColor(t, mode) {
    t = Math.max(0, Math.min(1, t));
    const c = new THREE.Color();
    if (mode === 'hr') {
      if (t < 0.35) c.lerpColors(new THREE.Color(0x38bdf8), new THREE.Color(0x34d399), t / 0.35);
      else if (t < 0.7) c.lerpColors(new THREE.Color(0x34d399), new THREE.Color(0xfbbf24), (t - 0.35) / 0.35);
      else c.lerpColors(new THREE.Color(0xfbbf24), new THREE.Color(0xf43f5e), (t - 0.7) / 0.3);
    } else if (mode === 'speed') {
      if (t < 0.4) c.lerpColors(new THREE.Color(0x3b82f6), new THREE.Color(0x22d3ee), t / 0.4);
      else if (t < 0.75) c.lerpColors(new THREE.Color(0x22d3ee), new THREE.Color(0xfacc15), (t - 0.4) / 0.35);
      else c.lerpColors(new THREE.Color(0xfacc15), new THREE.Color(0xe879f9), (t - 0.75) / 0.25);
    } else {
      if (t < 0.5) c.lerpColors(new THREE.Color(0x0ea5e9), new THREE.Color(0x6ee7b7), t / 0.5);
      else c.lerpColors(new THREE.Color(0x6ee7b7), new THREE.Color(0xfde68a), (t - 0.5) / 0.5);
    }
    return c;
  }

  function updateLegend() {
    const bar = document.getElementById('legend-bar');
    const lmin = document.getElementById('leg-min');
    const lmid = document.getElementById('leg-mid');
    const lmax = document.getElementById('leg-max');
    if (colorMode === 'hr') {
      bar.style.background = 'linear-gradient(90deg, #38bdf8, #34d399, #fbbf24, #f43f5e)';
      lmin.textContent = META.hrMin + ' bpm';
      lmid.textContent = META.hrAvg + ' ka';
      lmax.textContent = META.hrMax + ' bpm';
    } else if (colorMode === 'speed') {
      bar.style.background = 'linear-gradient(90deg, #3b82f6, #22d3ee, #facc15, #e879f9)';
      lmin.textContent = '0 km/h';
      lmid.textContent = '14 km/h';
      lmax.textContent = Math.round(META.speedMax) + ' km/h';
    } else {
      bar.style.background = 'linear-gradient(90deg, #0ea5e9, #6ee7b7, #fde68a)';
      lmin.textContent = Math.round(META.eleMin) + ' m';
      lmid.textContent = Math.round((META.eleMin + META.eleMax) / 2) + ' m';
      lmax.textContent = Math.round(META.eleMax) + ' m';
    }
  }
  updateLegend();

  // =========================================================
  // THREE.JS SCENE SETUP
  // =========================================================
  const canvas = document.getElementById('gl');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0xcbdcf0, 0.00038);

  const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 1.5, 6500);
  camera.position.set(360, 290, 560);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI * 0.488;
  controls.minDistance = 20;
  controls.maxDistance = 2400;
  controls.target.set(0, 22, 0);
  controls.enabled = false; // Starts in 'chase' (Seuraa) mode so 3D landscape glides with the skier immediately!

  // Sky Dome
  const skyGeo = new THREE.SphereGeometry(4200, 32, 24);
  const skyUniforms = {
    topColor: { value: new THREE.Color(0x1b3b6f) },
    midColor: { value: new THREE.Color(0x6d98c4) },
    horizonColor: { value: new THREE.Color(0xf6cba8) },
    sunDir: { value: new THREE.Vector3(-0.2, 0.09, 0.97).normalize() },
    sunColor: { value: new THREE.Color(0xffd2a1) },
    sunGlow: { value: 1.0 }
  };
  const skyMat = new THREE.ShaderMaterial({
    uniforms: skyUniforms, side: THREE.BackSide, depthWrite: false,
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 topColor; uniform vec3 midColor; uniform vec3 horizonColor;
      uniform vec3 sunDir; uniform vec3 sunColor; uniform float sunGlow;
      varying vec3 vWorldPos;
      void main() {
        vec3 dir = normalize(vWorldPos);
        float h = clamp(dir.y, 0.0, 1.0);
        vec3 col = mix(horizonColor, midColor, smoothstep(0.0, 0.22, h));
        col = mix(col, topColor, smoothstep(0.18, 0.72, h));
        float sunAmt = max(dot(dir, sunDir), 0.0);
        col += sunColor * pow(sunAmt, 24.0) * 0.55 * sunGlow;
        col += sunColor * pow(sunAmt, 260.0) * 1.1 * sunGlow;
        gl_FragColor = vec4(col, 1.0);
      }
    `
  });
  scene.add(new THREE.Mesh(skyGeo, skyMat));

  // Aurora Borealis curtain
  const auroraUniforms = { time: { value: 0 }, opacity: { value: 0.0 } };
  const auroraMat = new THREE.ShaderMaterial({
    uniforms: auroraUniforms, transparent: true, depthWrite: false,
    side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    vertexShader: `
      uniform float time; varying vec2 vUv;
      void main() {
        vUv = uv;
        vec3 p = position;
        p.z += sin(p.x * 0.0025 + time * 0.6) * 120.0 + cos(p.x * 0.005 - time * 0.35) * 60.0;
        p.y += sin(p.x * 0.003 + time * 0.4) * 35.0;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: `
      uniform float time; uniform float opacity; varying vec2 vUv;
      void main() {
        float wave = 0.5 + 0.5 * sin(vUv.x * 26.0 + time * 1.1) * cos(vUv.x * 11.0 - time * 0.7);
        float vert = smoothstep(0.0, 0.25, vUv.y) * (1.0 - smoothstep(0.35, 1.0, vUv.y));
        float edge = smoothstep(0.0, 0.12, vUv.x) * (1.0 - smoothstep(0.88, 1.0, vUv.x));
        vec3 col = mix(vec3(0.08, 0.95, 0.62), vec3(0.42, 0.28, 0.95), vUv.y * 0.85);
        gl_FragColor = vec4(col, vert * edge * (0.35 + 0.65 * wave) * opacity);
      }
    `
  });
  for (let i = 0; i < 2; i++) {
    const aMesh = new THREE.Mesh(new THREE.PlaneGeometry(3400, 620, 80, 12), auroraMat);
    aMesh.position.set(i === 0 ? -150 : 220, 650 + i * 110, -1450 - i * 320);
    aMesh.rotation.y = i === 0 ? 0.14 : -0.18;
    scene.add(aMesh);
  }

  // Lights
  const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x3b5984, 0.92);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight(0xffdfb8, 1.32);
  sunLight.position.set(-280, 320, 950);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.width = 2048;
  sunLight.shadow.mapSize.height = 2048;
  sunLight.shadow.camera.near = 100;
  sunLight.shadow.camera.far = 2800;
  sunLight.shadow.camera.left = -1100;
  sunLight.shadow.camera.right = 1100;
  sunLight.shadow.camera.top = 750;
  sunLight.shadow.camera.bottom = -750;
  sunLight.shadow.bias = -0.0005;
  scene.add(sunLight);

  const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.38);
  rimLight.position.set(500, 220, -900);
  scene.add(rimLight);

  // =========================================================
  // REAL MML 2m DEM TERRAIN MESH
  // =========================================================
  const gw = DEM.width, gh = DEM.height, px = DEM.pixelSize;
  const terrainW = (gw - 1) * px;
  const terrainD = (gh - 1) * px;
  const terrainGeo = new THREE.PlaneGeometry(terrainW, terrainD, gw - 1, gh - 1);
  terrainGeo.rotateX(-Math.PI / 2);

  const centerOffsetX = DEM.originX + terrainW / 2;
  const centerOffsetZ = DEM.originZ + terrainD / 2;
  terrainGeo.translate(centerOffsetX, 0, centerOffsetZ);

  const posAttr = terrainGeo.attributes.position;
  const vCount = posAttr.count;
  const terrainBaseEles = new Float32Array(vCount);
  const snowColors = new Float32Array(vCount * 3);

  for (let i = 0; i < vCount; i++) {
    terrainBaseEles[i] = DEM.baseEle + DEM.values[i] * DEM.scale;
    posAttr.setY(i, eleToY(terrainBaseEles[i]));
  }
  terrainGeo.setAttribute('color', new THREE.BufferAttribute(snowColors, 3));

  // Authentic multi-directional Nordic snow DEM hillshading (sculpts every ridge, gully, and slope!)
  function computeTerrainHillshade() {
    const colAttr = terrainGeo.attributes.color;
    // Primary low winter sun (SW-S) + subtle fill (NW) for crisp 3D relief
    const s1x = -0.52, s1y = 0.42, s1z = 0.74;
    const s2x = -0.68, s2y = 0.56, s2z = -0.47;
    const shadowCol = new THREE.Color(0x5f82ad); // cool arctic blue valley/north-slope shadow
    const midCol    = new THREE.Color(0xdbeafe); // crisp neutral snow
    const sunCol    = new THREE.Color(0xfffcf5); // warm sunlit winter snow
    const tmp       = new THREE.Color();

    for (let r = 0; r < gh; r++) {
      const rUp = Math.max(0, r - 1), rDn = Math.min(gh - 1, r + 1);
      for (let c = 0; c < gw; c++) {
        const cLt = Math.max(0, c - 1), cRt = Math.min(gw - 1, c + 1);
        const i = r * gw + c;
        const ele = terrainBaseEles[i];

        // Local DEM surface normal (boosted slightly so subtle Vuokatti terrain shapes pop clearly!)
        const zScale = Math.max(1.8, verticalExag * 1.45);
        const dzdx = (terrainBaseEles[r * gw + cRt] - terrainBaseEles[r * gw + cLt]) * zScale / ((cRt - cLt) * px);
        const dzdz = (terrainBaseEles[rDn * gw + c] - terrainBaseEles[rUp * gw + c]) * zScale / ((rDn - rUp) * px);
        const invLen = 1.0 / Math.sqrt(dzdx * dzdx + 1.0 + dzdz * dzdz);
        const nx = -dzdx * invLen, ny = invLen, nz = -dzdz * invLen;

        const d1 = Math.max(0, nx * s1x + ny * s1y + nz * s1z);
        const d2 = Math.max(0, nx * s2x + ny * s2y + nz * s2z);
        const shade = Math.max(0, Math.min(1, d1 * 0.78 + d2 * 0.28));

        // Hypsometric snow tint + strong hillshade contrast
        const hNorm = Math.max(0, Math.min(1, (ele - DEM.minEle) / Math.max(1, DEM.maxEle - DEM.minEle)));
        if (shade < 0.52) {
          tmp.lerpColors(shadowCol, midCol, shade / 0.52);
        } else {
          tmp.lerpColors(midCol, sunCol, (shade - 0.52) / 0.48);
        }
        // Subtle elevation brightness boost on hilltops
        tmp.multiplyScalar(0.92 + hNorm * 0.10);

        // Crisp topographic contour lines (5m major, 2.5m minor)
        const mod5 = Math.abs(((ele % 5.0) + 5.0) % 5.0);
        const mod25 = Math.abs(((ele % 2.5) + 2.5) % 2.5);
        if (mod5 < 0.16) tmp.multiplyScalar(0.84);
        else if (mod25 < 0.11) tmp.multiplyScalar(0.93);

        colAttr.setXYZ(i, tmp.r, tmp.g, tmp.b);
      }
    }
    colAttr.needsUpdate = true;
    terrainGeo.computeVertexNormals();
  }
  computeTerrainHillshade();

  const snowTerrainMat = new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.84, metalness: 0.03
  });

  const texLoader = new THREE.TextureLoader();
  const cirTexture = texLoader.load(window.CIR_TEX_URI);
  cirTexture.encoding = THREE.sRGBEncoding;
  cirTexture.anisotropy = 8;
  const cirTerrainMat = new THREE.MeshStandardMaterial({
    map: cirTexture, roughness: 0.88, metalness: 0.02
  });

  const terrainMesh = new THREE.Mesh(terrainGeo, snowTerrainMat);
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  const basePlane = new THREE.Mesh(
    new THREE.PlaneGeometry(terrainW, terrainD),
    new THREE.MeshBasicMaterial({ color: 0x0b1628, side: THREE.DoubleSide })
  );
  basePlane.rotation.x = Math.PI / 2;
  basePlane.position.set(centerOffsetX, -22, centerOffsetZ);
  scene.add(basePlane);

  // =========================================================
  // VUOKATINVAARA (329 m) & 23 ALPINE SKI SLOPES + 9 SKI LIFTS
  // =========================================================
  const slopesGroup = new THREE.Group();
  scene.add(slopesGroup);
  let vaaraGeo = null, vaaraBaseEles = null, vaaraW = 0, vaaraH = 0, vaaraPx = 16;
  const pisteMeshes = [];
  const liftGroup = new THREE.Group();
  slopesGroup.add(liftGroup);

  function computeVaaraHillshade() {
    if (!vaaraGeo) return;
    const colAttr = vaaraGeo.attributes.color;
    const s1x = -0.52, s1y = 0.42, s1z = 0.74;
    const s2x = -0.68, s2y = 0.56, s2z = -0.47;
    const shadowCol = new THREE.Color(0x52759f);
    const midCol    = new THREE.Color(0xd2e6fb);
    const sunCol    = new THREE.Color(0xfffdf7);
    const tmp       = new THREE.Color();
    for (let r = 0; r < vaaraH; r++) {
      const rUp = Math.max(0, r - 1), rDn = Math.min(vaaraH - 1, r + 1);
      for (let c = 0; c < vaaraW; c++) {
        const cLt = Math.max(0, c - 1), cRt = Math.min(vaaraW - 1, c + 1);
        const i = r * vaaraW + c;
        const ele = vaaraBaseEles[i];
        const zScale = Math.max(1.5, verticalExag * 1.25);
        const dzdx = (vaaraBaseEles[r * vaaraW + cRt] - vaaraBaseEles[r * vaaraW + cLt]) * zScale / ((cRt - cLt) * vaaraPx);
        const dzdz = (vaaraBaseEles[rDn * vaaraW + c] - vaaraBaseEles[rUp * vaaraW + c]) * zScale / ((rDn - rUp) * vaaraPx);
        const invL = 1.0 / Math.sqrt(dzdx * dzdx + 1.0 + dzdz * dzdz);
        const nx = -dzdx * invL, ny = invL, nz = -dzdz * invL;
        const shade = Math.max(0, Math.min(1, Math.max(0, nx * s1x + ny * s1y + nz * s1z) * 0.78 + Math.max(0, nx * s2x + ny * s2y + nz * s2z) * 0.28));
        if (shade < 0.52) tmp.lerpColors(shadowCol, midCol, shade / 0.52);
        else tmp.lerpColors(midCol, sunCol, (shade - 0.52) / 0.48);
        // Subtle darker forested tint on lower Vuokatinvaara flanks, bright snowy summit!
        const hNorm = Math.max(0, Math.min(1, (ele - 140) / 190));
        tmp.multiplyScalar(0.84 + hNorm * 0.18);
        const mod10 = Math.abs(((ele % 10.0) + 10.0) % 10.0);
        if (mod10 < 0.35) tmp.multiplyScalar(0.88);
        colAttr.setXYZ(i, tmp.r, tmp.g, tmp.b);
      }
    }
    colAttr.needsUpdate = true;
    vaaraGeo.computeVertexNormals();
  }

  function buildVuokattiSlopes() {
    if (!SLOPES || !SLOPES.dem) return;
    const bd = SLOPES.dem;
    vaaraW = bd.width; vaaraH = bd.height; vaaraPx = bd.pixelSize;
    const vw = (vaaraW - 1) * vaaraPx, vd = (vaaraH - 1) * vaaraPx;
    vaaraGeo = new THREE.PlaneGeometry(vw, vd, vaaraW - 1, vaaraH - 1);
    vaaraGeo.rotateX(-Math.PI / 2);
    vaaraGeo.translate(bd.originX + vw / 2, 0, bd.originZ + vd / 2);

    const vp = vaaraGeo.attributes.position;
    vaaraBaseEles = new Float32Array(vp.count);
    const vCols = new Float32Array(vp.count * 3);
    for (let i = 0; i < vp.count; i++) {
      vaaraBaseEles[i] = bd.baseEle + bd.values[i] * bd.scale;
      // Sit 1.4m below the high-res 6m corridor DEM so they blend with zero z-fighting
      vp.setY(i, eleToY(vaaraBaseEles[i]) - 1.4);
    }
    vaaraGeo.setAttribute('color', new THREE.BufferAttribute(vCols, 3));
    computeVaaraHillshade();

    const vaaraMat = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.88, metalness: 0.02
    });
    const vaaraMesh = new THREE.Mesh(vaaraGeo, vaaraMat);
    vaaraMesh.receiveShadow = true;
    slopesGroup.add(vaaraMesh);

    rebuildPistesAndLifts();
  }

  function rebuildPistesAndLifts() {
    while (pisteMeshes.length > 0) {
      const m = pisteMeshes.pop();
      if (m.geometry) m.geometry.dispose();
      if (m.material) m.material.dispose();
      slopesGroup.remove(m);
    }
    while (liftGroup.children.length > 0) {
      const ch = liftGroup.children[0];
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
      liftGroup.remove(ch);
    }
    if (!SLOPES) return;

    const diffColors = {
      novice: 0x22c55e,
      easy: 0x38bdf8,
      intermediate: 0xef4444,
      advanced: 0x1e293b,
      freeride: 0xf59e0b
    };

    // 1. Render all 23 Vuokatinrinteet alpine ski pistes (bright groomed wide snowy runs + difficulty edge!)
    const pos = [], col = [], idx = [];
    let vOff = 0;
    const cSnow = new THREE.Color(0xf8fbff);
    const cEdge = new THREE.Color();

    for (let p = 0; p < SLOPES.pistes.length; p++) {
      const piste = SLOPES.pistes[p];
      const pts = piste.pts;
      if (!pts || pts.length < 2) continue;
      const hw = 16.0; // ~32 m wide alpine ski slope!
      const offsets = [-hw, -hw * 0.72, 0, hw * 0.72, hw];
      const W = offsets.length;
      cEdge.setHex(diffColors[piste.diff] || 0x38bdf8);
      let prevRx = 1, prevRz = 0;

      for (let i = 0; i < pts.length; i++) {
        const i0 = Math.max(0, i - 1), i1 = Math.min(pts.length - 1, i + 1);
        const tx = pts[i1][0] - pts[i0][0], tz = pts[i1][1] - pts[i0][1];
        const len = Math.hypot(tx, tz);
        if (len > 0.1) { prevRx = -tz / len; prevRz = tx / len; }
        const cx = pts[i][0], cz = pts[i][1], cy = eleToY(pts[i][2]) + 0.4;
        for (let k = 0; k < W; k++) {
          pos.push(cx + prevRx * offsets[k], cy, cz + prevRz * offsets[k]);
          const cc = (k === 0 || k === W - 1) ? cEdge : cSnow;
          col.push(cc.r, cc.g, cc.b);
        }
        if (i < pts.length - 1) {
          for (let k = 0; k < W - 1; k++) {
            const a = vOff + i * W + k, b = a + 1, c = a + W, d = c + 1;
            idx.push(a, b, c, b, d, c);
          }
        }
      }
      vOff += pts.length * W;
    }

    if (pos.length > 0) {
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      pGeo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
      pGeo.setIndex(idx);
      pGeo.computeVertexNormals();
      const pMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.65,
        metalness: 0.04,
        side: THREE.DoubleSide,
        emissive: new THREE.Color(0xffe8b6), // Iconic floodlit Vuokatinrinteet glow at night!
        emissiveIntensity: mood === 'aurora' ? 0.58 : 0.05
      });
      const pMesh = new THREE.Mesh(pGeo, pMat);
      slopesGroup.add(pMesh);
      pisteMeshes.push(pMesh);
    }

    // 2. Render all 9 Vuokatinrinteet ski lifts (cables + steel lift towers!)
    const cableMat = new THREE.LineBasicMaterial({ color: 0x1e293b });
    const towerMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.7, metalness: 0.4 });
    const towerGeo = new THREE.CylinderGeometry(0.35, 0.55, 11, 6);
    towerGeo.translate(0, 5.5, 0);

    for (let l = 0; l < SLOPES.lifts.length; l++) {
      const pts = SLOPES.lifts[l].pts;
      if (!pts || pts.length < 2) continue;
      const linePts = [];
      for (let i = 0; i < pts.length; i++) {
        const y = eleToY(pts[i][2]);
        linePts.push(new THREE.Vector3(pts[i][0], y + 10.5, pts[i][1]));
        // Place lift tower at endpoints and spaced along lift
        if (i === 0 || i === pts.length - 1 || i % 2 === 0) {
          const tw = new THREE.Mesh(towerGeo, towerMat);
          tw.position.set(pts[i][0], y - 0.5, pts[i][1]);
          liftGroup.add(tw);
        }
      }
      const cGeo = new THREE.BufferGeometry().setFromPoints(linePts);
      liftGroup.add(new THREE.Line(cGeo, cableMat));
    }
  }
  buildVuokattiSlopes();

  // =========================================================
  // PÖLLYVAARA / VUOKATTI RADIO & TV MASTS (WITH BLINKING AVIATION LIGHTS!)
  // =========================================================
  const mastGroup = new THREE.Group();
  scene.add(mastGroup);
  const mastDefs = [
    // Digita Oy Vuokatin radio- ja TV-masto (326.2 m tall! Real OSM coords relative to route center)
    { x: -2081.2, z: 1891.0, ele: 285.0, height: 326.0, radius: 2.2, guyed: true, label: '📡 Vuokatin TV-masto (326 m)' },
    // Iso-Pölly summit linkkimasto (326 m peak!)
    { x: -1362.7, z: 1742.4, ele: 326.0, height: 62.0,  radius: 1.3, guyed: false, label: '📡 Iso-Pöllyn linkkimasto' },
  ];
  const mastMeshes = [];
  const mastBeacons = [];

  const matMastRed   = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.5, metalness: 0.35 });
  const matMastWhite = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.45, metalness: 0.25 });
  const matGuyWire   = new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.45 });

  mastDefs.forEach(md => {
    const g = new THREE.Group();
    const segs = md.guyed ? 12 : 6;
    const segH = md.height / segs;
    for (let s = 0; s < segs; s++) {
      const rBot = md.radius * (1 - (s / segs) * 0.45);
      const rTop = md.radius * (1 - ((s + 1) / segs) * 0.45);
      const segGeo = new THREE.CylinderGeometry(rTop, rBot, segH, 6);
      segGeo.translate(0, s * segH + segH * 0.5, 0);
      g.add(new THREE.Mesh(segGeo, (s % 2 === 0) ? matMastRed : matMastWhite));
    }

    // Guy wires ("harusvaijerit") on the 326 m TV mast
    if (md.guyed) {
      const wireLevels = [0.35, 0.65, 0.90];
      for (const lv of wireLevels) {
        for (let a = 0; a < 3; a++) {
          const ang = (a * 120 + 30) * Math.PI / 180;
          const anchorR = md.height * 0.38 * lv;
          const wg = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(0, md.height * lv, 0),
            new THREE.Vector3(Math.cos(ang) * anchorR, 0, Math.sin(ang) * anchorR)
          ]);
          g.add(new THREE.Line(wg, matGuyWire));
        }
      }
    }

    // Aviation warning lights ("lentoestevalot"): always visible red in daytime, bright flashing + glow at night!
    const beaconLevels = md.guyed ? [0.38, 0.68, 0.92, 1.0] : [0.6, 1.0];
    beaconLevels.forEach(lv => {
      const bMat = new THREE.MeshBasicMaterial({ color: 0xff1e1e });
      const bMesh = new THREE.Mesh(new THREE.SphereGeometry(md.guyed ? 4.4 : 2.6, 10, 10), bMat);
      bMesh.position.y = md.height * lv + 1.5;
      g.add(bMesh);

      // Soft glowing red halo around each aviation beacon
      const hMat = new THREE.MeshBasicMaterial({
        color: 0xff3333, transparent: true, opacity: 0.32,
        blending: THREE.AdditiveBlending, depthWrite: false
      });
      const hMesh = new THREE.Mesh(new THREE.SphereGeometry(md.guyed ? 12.0 : 6.5, 10, 10), hMat);
      hMesh.position.y = md.height * lv + 1.5;
      g.add(hMesh);
      mastBeacons.push({ mesh: bMesh, mat: bMat, halo: hMesh, haloMat: hMat, phase: lv * 2.8, isTop: lv === 1.0 });
    });

    // Rotating volumetric aviation light beam ("pyörivä valokeila") at the top of the 326m TV mast at night!
    if (md.guyed) {
      const beamRig = new THREE.Group();
      beamRig.position.y = md.height + 2.0;
      const beamLen = 420;
      const coneGeo = new THREE.ConeGeometry(46, beamLen, 16, 1, true);
      coneGeo.translate(0, -beamLen / 2, 0);
      coneGeo.rotateX(Math.PI / 2); // point horizontally along +Z

      const beamMat = new THREE.MeshBasicMaterial({
        color: 0xff4433,
        transparent: true,
        opacity: 0.0, // visible & sweeping in Night / Yöhiihto mode!
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      });
      // Dual opposite sweeping beams (180° apart) like a real rotating aviation beacon!
      const b1 = new THREE.Mesh(coneGeo, beamMat);
      b1.rotation.x = -0.06;
      const b2 = new THREE.Mesh(coneGeo, beamMat);
      b2.rotation.y = Math.PI;
      b2.rotation.x = -0.06;
      beamRig.add(b1, b2);
      g.add(beamRig);
      mastBeacons.push({ isBeam: true, rig: beamRig, mat: beamMat });
    }

    g.position.set(md.x, eleToY(md.ele) - 1.5, md.z);
    mastGroup.add(g);
    mastMeshes.push({ g, ele: md.ele });
  });

  function updateMasts() {
    for (let i = 0; i < mastMeshes.length; i++) {
      mastMeshes[i].g.position.y = eleToY(mastMeshes[i].ele) - 1.5;
    }
  }

  // =========================================================
  // REAL METSÄKESKUS 1m CHM + CIR-CLASSIFIED TREES (golfilav3 atlas)
  // =========================================================
  const treeAtlasTex = texLoader.load(window.TREE_ATLAS_URI);
  treeAtlasTex.encoding = THREE.sRGBEncoding;
  treeAtlasTex.anisotropy = 4;

  const ATLAS_COLS = 6, ATLAS_ROWS = 3;
  // Single vertical quad (x in [-0.5, 0.5], y in [0, 1]) rotated to face camera around Y-axis on GPU!
  function createBillboardTreeGeometry(cellIdx) {
    const col = cellIdx % ATLAS_COLS;
    const row = Math.floor(cellIdx / ATLAS_COLS);
    const padU = 0.004, padV = 0.004;
    const u0 = col / ATLAS_COLS + padU, u1 = (col + 1) / ATLAS_COLS - padU;
    const vTop = 1.0 - row / ATLAS_ROWS - padV, vBot = 1.0 - (row + 1) / ATLAS_ROWS + padV;

    const positions = [-0.5, 0, 0,  0.5, 0, 0,  0.5, 1, 0,  -0.5, 1, 0];
    const uvs = [u0, vBot,  u1, vBot,  u1, vTop,  u0, vTop];
    const indices = [0, 1, 2,  0, 2, 3];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    return geo;
  }

  const treeBillboardUniforms = {
    map: { value: treeAtlasTex },
    lightTint: { value: new THREE.Color(1.02, 1.02, 1.05) },
    fogColor: { value: new THREE.Color(0xcbdcf0) },
    fogDensity: { value: 0.00038 }
  };

  const treeBillboardMat = new THREE.ShaderMaterial({
    uniforms: treeBillboardUniforms,
    side: THREE.DoubleSide,
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vFogDepth;
      void main() {
        vUv = uv;
        #ifdef USE_INSTANCING_COLOR
          vColor = instanceColor;
        #else
          vColor = vec3(1.0);
        #endif
        vec3 treePos = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
        float treeW = length(vec3(instanceMatrix[0][0], instanceMatrix[0][1], instanceMatrix[0][2]));
        float treeH = length(vec3(instanceMatrix[1][0], instanceMatrix[1][1], instanceMatrix[1][2]));
        // Cylindrical Y-axis billboarding: always faces camera horizontally!
        vec3 camRight = normalize(vec3(viewMatrix[0][0], 0.0, viewMatrix[2][0]));
        vec3 worldPos = treePos + camRight * (position.x * treeW) + vec3(0.0, position.y * treeH, 0.0);
        vec4 mvPos = viewMatrix * vec4(worldPos, 1.0);
        vFogDepth = -mvPos.z;
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: `
      uniform sampler2D map;
      uniform vec3 lightTint;
      uniform vec3 fogColor;
      uniform float fogDensity;
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vFogDepth;
      void main() {
        vec4 tex = texture2D(map, vUv);
        if (tex.a < 0.42) discard;
        vec3 col = tex.rgb * vColor * lightTint;
        float fogFactor = 1.0 - exp(-fogDensity * fogDensity * vFogDepth * vFogDepth);
        col = mix(col, fogColor, clamp(fogFactor, 0.0, 1.0));
        gl_FragColor = vec4(col, 1.0);
      }
    `
  });

  const buckets = Array.from({ length: 11 }, () => []);
  for (let i = 0; i < TREES.length; i++) {
    const t = TREES[i], h = t[3], spCode = t[5];
    let cell = 0;
    if (spCode === 0) cell = h > 16.5 ? 5 : (h < 9.5 ? 6 : 0);
    else if (spCode === 1) cell = h > 16.0 ? 7 : (h < 9.0 ? 8 : 1);
    else if (spCode === 2) cell = (i % 3 === 0) ? 9 : 2;
    else if (spCode === 3) cell = 3;
    else if (spCode === 4) cell = 10;
    else cell = 4;
    buckets[cell].push(t);
  }

  const treeGroup = new THREE.Group();
  scene.add(treeGroup);
  const treeInstMeshes = [];
  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();
  const cellWidthRatio = { 0: 0.72, 5: 0.70, 6: 0.78, 1: 0.56, 7: 0.52, 8: 0.62, 2: 0.76, 9: 0.80, 3: 0.72, 10: 0.82, 4: 0.70 };

  for (let cellIdx = 0; cellIdx < buckets.length; cellIdx++) {
    const list = buckets[cellIdx];
    if (list.length === 0) continue;
    const geo = createBillboardTreeGeometry(cellIdx);
    const inst = new THREE.InstancedMesh(geo, treeBillboardMat, list.length);
    inst.frustumCulled = false;
    for (let i = 0; i < list.length; i++) {
      const shade = 0.86 + ((i * 73) % 24) * 0.01;
      tmpColor.setRGB(shade * 0.95, shade * 0.98, Math.min(1.0, shade * 1.04));
      inst.setColorAt(i, tmpColor);
    }
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    treeGroup.add(inst);
    treeInstMeshes.push({ cellIdx, list, inst });
  }

  function updateTreeTransforms() {
    for (let b = 0; b < treeInstMeshes.length; b++) {
      const { cellIdx, list, inst } = treeInstMeshes[b];
      const wRatio = cellWidthRatio[cellIdx] || 0.72;
      for (let i = 0; i < list.length; i++) {
        const t = list[i], h = t[3], w = Math.max(h * wRatio, t[4] * 2.1);
        dummy.position.set(t[0], eleToY(t[2]) - 0.4, t[1]);
        dummy.rotation.set(0, ((i * 1.6180339) % 1) * Math.PI * 2, 0);
        dummy.scale.set(w, h, w);
        dummy.updateMatrix();
        inst.setMatrixAt(i, dummy.matrix);
      }
      inst.instanceMatrix.needsUpdate = true;
    }
  }
  updateTreeTransforms();

  // =========================================================
  // REAL VUOKATTI 3D BUILDINGS (122 OSM + MML DEM + LiDAR CHM)
  // =========================================================
  function createFacadeTexture(lit) {
    const c = document.createElement('canvas');
    c.width = 256; c.height = 256;
    const ctx = c.getContext('2d');
    ctx.fillStyle = lit ? '#334155' : '#cbd5e1';
    ctx.fillRect(0, 0, 256, 256);
    // Subtle Nordic cladding lines
    ctx.fillStyle = lit ? 'rgba(255,255,255,0.03)' : 'rgba(15,23,42,0.06)';
    for (let y = 0; y < 256; y += 16) ctx.fillRect(0, y, 256, 2);
    // Windows grid
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 4; col++) {
        const wx = 14 + col * 62;
        const wy = 18 + row * 60;
        const isWarm = ((row * 7 + col * 13) % 5) !== 0;
        if (lit && isWarm) {
          ctx.fillStyle = '#fde68a';
          ctx.fillRect(wx, wy, 36, 32);
          ctx.fillStyle = 'rgba(251, 191, 36, 0.35)';
          ctx.fillRect(wx - 3, wy - 3, 42, 38);
        } else {
          ctx.fillStyle = lit ? '#1e293b' : '#475569';
          ctx.fillRect(wx, wy, 36, 32);
        }
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 2;
        ctx.strokeRect(wx, wy, 36, 32);
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(0.08, 0.08);
    tex.encoding = THREE.sRGBEncoding;
    return tex;
  }

  const facadeTexDay = createFacadeTexture(false);
  const facadeTexNight = createFacadeTexture(true);

  const bldgWallMat = new THREE.MeshStandardMaterial({
    map: facadeTexDay,
    emissiveMap: facadeTexNight,
    emissive: new THREE.Color(0xffcc66),
    emissiveIntensity: 0.0,
    roughness: 0.85,
    metalness: 0.05
  });
  const bldgRoofMat = new THREE.MeshStandardMaterial({
    color: 0xf1f7ff, // Snow-covered Nordic winter roofs!
    roughness: 0.82,
    metalness: 0.02
  });

  const buildingsGroup = new THREE.Group();
  scene.add(buildingsGroup);
  const buildingMeshes = [];

  function buildBuildings() {
    for (let i = 0; i < BUILDINGS.length; i++) {
      const b = BUILDINGS[i];
      if (!b.poly || b.poly.length < 3) continue;
      const shape = new THREE.Shape();
      // Shape XY maps to world (x, -z) when rotated -PI/2 around X
      shape.moveTo(b.poly[0][0], -b.poly[0][1]);
      for (let k = 1; k < b.poly.length; k++) {
        shape.lineTo(b.poly[k][0], -b.poly[k][1]);
      }
      shape.closePath();

      const extrudeGeo = new THREE.ExtrudeGeometry(shape, {
        depth: b.h,
        bevelEnabled: false
      });
      extrudeGeo.rotateX(-Math.PI / 2);
      // Material index 0 = top/bottom caps (snow roof), 1 = side walls (windows)
      const mesh = new THREE.Mesh(extrudeGeo, [bldgRoofMat, bldgWallMat]);
      mesh.position.y = eleToY(b.y) - 1.2;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      buildingsGroup.add(mesh);
      buildingMeshes.push({ mesh, baseEle: b.y });
    }
  }
  buildBuildings();

  function updateBuildingPositions() {
    for (let i = 0; i < buildingMeshes.length; i++) {
      buildingMeshes[i].mesh.position.y = eleToY(buildingMeshes[i].baseEle) - 1.2;
    }
  }

  // =========================================================
  // REAL VUOKATTI PLOWED WINTER ROADS (103 OSM segments on DEM)
  // =========================================================
  const roadsGroup = new THREE.Group();
  scene.add(roadsGroup);

  function buildRoads() {
    while (roadsGroup.children.length > 0) {
      const ch = roadsGroup.children[0];
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
      roadsGroup.remove(ch);
    }

    const pos = [];
    const col = [];
    const idx = [];
    let vOff = 0;

    const cAsphalt = new THREE.Color(0x475569); // plowed frosty winter road
    const cCenter  = new THREE.Color(0x64748b); // light packed snow center
    const cBank    = new THREE.Color(0xe2eefc); // snowbank edge ("aurausvalli")

    for (let r = 0; r < ROADS.length; r++) {
      const rd = ROADS[r];
      const pts = rd.pts;
      if (!pts || pts.length < 2) continue;
      const hw = rd.w * 0.5;
      const offsets = [-hw - 0.9, -hw, 0, hw, hw + 0.9];
      const lifts   = [ 0.08,     0.15, 0.17, 0.15, 0.08];
      const W = offsets.length;
      let prevRx = 1, prevRz = 0;

      for (let i = 0; i < pts.length; i++) {
        const i0 = Math.max(0, i - 1), i1 = Math.min(pts.length - 1, i + 1);
        const tx = pts[i1][0] - pts[i0][0], tz = pts[i1][1] - pts[i0][1];
        const len = Math.hypot(tx, tz);
        let rx = prevRx, rz = prevRz;
        if (len > 0.05) { rx = -tz / len; rz = tx / len; prevRx = rx; prevRz = rz; }
        const cx = pts[i][0], cz = pts[i][1], cy = eleToY(pts[i][2]);

        for (let k = 0; k < W; k++) {
          pos.push(cx + rx * offsets[k], cy + lifts[k], cz + rz * offsets[k]);
          const cc = (k === 0 || k === W - 1) ? cBank : (k === 2 ? cCenter : cAsphalt);
          col.push(cc.r, cc.g, cc.b);
        }
        if (i < pts.length - 1) {
          for (let k = 0; k < W - 1; k++) {
            const a = vOff + i * W + k, b = a + 1, c = a + W, d = c + 1;
            idx.push(a, b, c, b, d, c);
          }
        }
      }
      vOff += pts.length * W;
    }

    if (pos.length === 0) return;
    const roadGeo = new THREE.BufferGeometry();
    roadGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    roadGeo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    roadGeo.setIndex(idx);
    roadGeo.computeVertexNormals();

    const roadMat = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.88, metalness: 0.05,
      side: THREE.DoubleSide,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2
    });
    const roadMesh = new THREE.Mesh(roadGeo, roadMat);
    roadMesh.receiveShadow = true;
    roadsGroup.add(roadMesh);
  }
  buildRoads();

  // =========================================================
  // HIGH-CONTRAST CLASSIC SKI TRACK + ADJACENT UPHILL HERRINGBONE LANE
  // =========================================================
  function createSkiTrackTexture(withAdjacentHerringbone) {
    const c = document.createElement('canvas');
    c.width = 512; c.height = 512;
    const ctx = c.getContext('2d');

    // Bright groomed snow deck with crisp corduroy machine ribbing ("tampparikoneen vakosametti")
    ctx.fillStyle = '#f5faff';
    ctx.fillRect(0, 0, 512, 512);

    for (let x = 18; x < 494; x += 10) {
      ctx.fillStyle = (x % 20 === 0) ? 'rgba(95, 145, 198, 0.22)' : 'rgba(255, 255, 255, 0.55)';
      ctx.fillRect(x, 0, 3, 512);
    }

    // Crisp snowbank shadow borders on outer edges so the trail stands out cleanly from above!
    const gradL = ctx.createLinearGradient(0, 0, 30, 0);
    gradL.addColorStop(0, 'rgba(30, 72, 122, 0.72)');
    gradL.addColorStop(1, 'rgba(245, 250, 255, 0)');
    ctx.fillStyle = gradL; ctx.fillRect(0, 0, 30, 512);

    const gradR = ctx.createLinearGradient(482, 0, 512, 0);
    gradR.addColorStop(0, 'rgba(245, 250, 255, 0)');
    gradR.addColorStop(1, 'rgba(30, 72, 122, 0.72)');
    ctx.fillStyle = gradR; ctx.fillRect(482, 0, 30, 512);

    // Helper: draw ONE cohesive, unmistakable classic ski track pair ("perinteisen latu")
    // Realistic narrow ski-to-ski spacing (sep = 22px -> ~32cm in world space!) so it reads as ONE track!
    const drawClassicPair = (centerX) => {
      const sep = 22;
      for (const gx of [centerX - sep, centerX + sep]) {
        // Dark crisp outer shadow edge
        ctx.fillStyle = 'rgba(20, 56, 102, 0.72)';
        ctx.fillRect(gx - 12, 0, 24, 512);
        // Sculpted deep icy-blue groove
        const g = ctx.createLinearGradient(gx - 9, 0, gx + 9, 0);
        g.addColorStop(0, '#184472');
        g.addColorStop(0.5, '#4c88c4');
        g.addColorStop(1, '#143860');
        ctx.fillStyle = g;
        ctx.fillRect(gx - 9, 0, 18, 512);
        // Crisp specular ice sheen inside groove
        ctx.fillStyle = 'rgba(232, 246, 255, 0.65)';
        ctx.fillRect(gx - 2, 0, 4, 512);
      }
      // Bright white raised snow ridge between the two skis
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(centerX - 10, 0, 20, 512);

      // Rhythmic pole-basket holes on both sides of the classic track
      for (let y = 32; y < 512; y += 92) {
        for (const px of [centerX - 58, centerX + 58]) {
          if (px < 24 || px > 488) continue;
          ctx.beginPath();
          ctx.arc(px, y + (px > centerX ? 46 : 0), 6.5, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(36, 74, 120, 0.55)';
          ctx.fill();
          ctx.beginPath();
          ctx.arc(px, y + (px > centerX ? 46 : 0), 3.0, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(18, 42, 74, 0.85)';
          ctx.fill();
        }
      }
    };

    // Always draw ONE continuous classic ski track at the EXACT same x-position (x = 340)
    // so there is NEVER any sideways jump between flat and uphill!
    drawClassicPair(340);

    if (withAdjacentHerringbone) {
      // UPHILL: Herringbone ("haarakäyntiura") neatly beside the classic track on the left half (x = 46..245)
      ctx.fillStyle = 'rgba(196, 220, 245, 0.36)';
      ctx.fillRect(46, 0, 198, 512);

      const drawHerringSki = (heelX, heelY, angle) => {
        ctx.save();
        ctx.translate(heelX, heelY);
        ctx.rotate(angle);
        ctx.beginPath();
        ctx.moveTo(-7, 0);
        ctx.lineTo(-7, -92);
        ctx.lineTo(0, -110);
        ctx.lineTo(7, -92);
        ctx.lineTo(7, 0);
        ctx.closePath();
        ctx.fillStyle = 'rgba(22, 60, 108, 0.84)';
        ctx.fill();
        ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
        ctx.fillRect(angle < 0 ? 7 : -12, -92, 5, 92);
        ctx.restore();
      };

      const stepY = 74;
      for (let y = 24; y < 620; y += stepY) {
        drawHerringSki(128, y, -0.46);
        drawHerringSki(164, y - stepY * 0.5, 0.46);
        for (const [px, py] of [[58, y - 30], [232, y - stepY * 0.5 - 30]]) {
          ctx.beginPath();
          ctx.arc(px, py, 7, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(28, 64, 110, 0.62)';
          ctx.fill();
        }
      }
    }

    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = 8;
    tex.encoding = THREE.sRGBEncoding;
    return tex;
  }

  const classicTrackTex = createSkiTrackTexture(false);
  const herringTrackTex = createSkiTrackTexture(true);

  const routeGroup = new THREE.Group();
  scene.add(routeGroup);
  let routeLineFull = null;
  let routeHerringMesh = null;

  function pointColorAt(i) {
    const p = PTS[i];
    if (colorMode === 'hr') return rampColor((p[5] - META.hrMin) / Math.max(1, META.hrMax - META.hrMin), 'hr');
    if (colorMode === 'speed') return rampColor(p[6] / Math.max(1, META.speedMax * 0.9), 'speed');
    return rampColor((p[2] - META.eleMin) / Math.max(1, META.eleMax - META.eleMin), 'ele');
  }

  function buildRouteMeshes() {
    while (routeGroup.children.length > 0) {
      const ch = routeGroup.children[0];
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
      routeGroup.remove(ch);
    }

    // Build ONE continuous 3.9m wide groomed ski trail (single classic ski track + adjacent herringbone on uphills)
    const halfW = 1.95;
    const classicData = { pos: [], uv: [], col: [], idx: [], v: 0 };
    const herringData = { pos: [], uv: [], col: [], idx: [], v: 0 };

    const cWhite = new THREE.Color(0xffffff);
    const tmpC = new THREE.Color();

    // Precompute right vector & local slope at every point
    const rights = [];
    const slopes = [];
    let prevRx = 1, prevRz = 0;
    for (let i = 0; i < N; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(N - 1, i + 1);
      const tx = PTS[i1][0] - PTS[i0][0], tz = PTS[i1][1] - PTS[i0][1];
      const len = Math.hypot(tx, tz);
      if (len > 0.05) { prevRx = -tz / len; prevRz = tx / len; }
      rights.push([prevRx, prevRz]);

      const s0 = Math.max(0, i - 3), s1 = Math.min(N - 1, i + 4);
      const dd = Math.max(3.0, PTS[s1][4] - PTS[s0][4]);
      slopes.push((PTS[s1][2] - PTS[s0][2]) / dd);
    }

    function pushSegment(target, i, vScale) {
      const p0 = PTS[i], p1 = PTS[i + 1];
      const r0 = rights[i], r1 = rights[i + 1];
      const y0 = eleToY(p0[2]) + 0.58;
      const y1 = eleToY(p1[2]) + 0.58;
      const v0 = p0[4] / vScale;
      const v1 = p1[4] / vScale;

      const mc0 = pointColorAt(i), mc1 = pointColorAt(i + 1);
      // Subtle tint on outer edges, pure crisp snow in middle
      const b = target.v;
      // Left-0, Right-0, Left-1, Right-1
      target.pos.push(
        p0[0] - r0[0] * halfW, y0, p0[1] - r0[1] * halfW,
        p0[0] + r0[0] * halfW, y0, p0[1] + r0[1] * halfW,
        p1[0] - r1[0] * halfW, y1, p1[1] - r1[1] * halfW,
        p1[0] + r1[0] * halfW, y1, p1[1] + r1[1] * halfW
      );
      target.uv.push(0, v0, 1, v0, 0, v1, 1, v1);

      tmpC.copy(cWhite).lerp(mc0, 0.20);
      target.col.push(tmpC.r, tmpC.g, tmpC.b, tmpC.r, tmpC.g, tmpC.b);
      tmpC.copy(cWhite).lerp(mc1, 0.20);
      target.col.push(tmpC.r, tmpC.g, tmpC.b, tmpC.r, tmpC.g, tmpC.b);

      // Upward-facing (+Y) triangle winding so tracks are 100% visible from above & chase cam!
      target.idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
      target.v += 4;
    }

    for (let i = 0; i < N - 1; i++) {
      // Uphill (> +4.0% grade) gets classic ski tracks + adjacent herringbone ("haarakäyntiura") right beside it!
      const isSteepUp = slopes[i] > 0.040;
      if (isSteepUp) pushSegment(herringData, i, 5.4);
      else pushSegment(classicData, i, 6.2);
    }

    function makeTrackMesh(d, tex) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(d.pos, 3));
      g.setAttribute('uv', new THREE.Float32BufferAttribute(d.uv, 2));
      g.setAttribute('color', new THREE.Float32BufferAttribute(d.col, 3));
      g.setIndex(d.idx);
      g.computeVertexNormals();
      const m = new THREE.MeshStandardMaterial({
        map: tex,
        vertexColors: true,
        roughness: 0.72,
        metalness: 0.04,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: -4,
        polygonOffsetUnits: -4,
        emissive: new THREE.Color(0x0b1f38),
        emissiveIntensity: mood === 'aurora' ? 0.35 : 0.08
      });
      const mesh = new THREE.Mesh(g, m);
      mesh.receiveShadow = true;
      return mesh;
    }

    routeLineFull = makeTrackMesh(classicData, classicTrackTex);
    routeGroup.add(routeLineFull);
    if (herringData.v > 0) {
      routeHerringMesh = makeTrackMesh(herringData, herringTrackTex);
      routeGroup.add(routeHerringMesh);
    }

    // Authentic Finnish ski-trail detail: spruce needles ("havuja") & forest twigs scattered in the snow
    // at every photo stopping spot and on the "Havuja, perkele!" climb!
    const debrisSpots = PHOTOS.map(ph => ({ x: ph.x, z: ph.z, ele: ph.ele }));
    const hp = PTS[META.hardIdx];
    debrisSpots.push({ x: hp[0], z: hp[1], ele: hp[2] });

    const needleGeo = new THREE.BoxGeometry(0.14, 0.04, 0.72);
    const needleMat = new THREE.MeshStandardMaterial({ roughness: 0.92, metalness: 0.0 });
    const needlesPerSpot = 28;
    const totalNeedles = debrisSpots.length * needlesPerSpot;
    const needleInst = new THREE.InstancedMesh(needleGeo, needleMat, totalNeedles);
    const nCol = new THREE.Color();
    let ni = 0;
    for (let s = 0; s < debrisSpots.length; s++) {
      const sp = debrisSpots[s];
      const baseY = eleToY(sp.ele) + 0.62;
      for (let k = 0; k < needlesPerSpot; k++) {
        const ang = ((s * 97 + k * 41) % 360) * Math.PI / 180;
        const rad = 0.6 + ((s * 31 + k * 19) % 42) * 0.14;
        dummy.position.set(sp.x + Math.cos(ang) * rad, baseY, sp.z + Math.sin(ang) * rad);
        dummy.rotation.set(0, ((k * 1.7 + s) % Math.PI), 0);
        const sc = 0.7 + ((k * 13) % 10) * 0.11;
        dummy.scale.set(sc, 1, sc);
        dummy.updateMatrix();
        needleInst.setMatrixAt(ni, dummy.matrix);
        // Mix of dark spruce-needle green and bark/twig brown
        if (k % 3 === 0) nCol.setHex(0x4a3520); // pine bark / twig
        else if (k % 3 === 1) nCol.setHex(0x1f4d2e); // fresh spruce needle ("havu")
        else nCol.setHex(0x2d3f22); // dry needle debris
        needleInst.setColorAt(ni, nCol);
        ni++;
      }
    }
    needleInst.instanceMatrix.needsUpdate = true;
    if (needleInst.instanceColor) needleInst.instanceColor.needsUpdate = true;
    routeGroup.add(needleInst);
  }
  buildRouteMeshes();

  // =========================================================
  // KILOMETER SIGNS (1 km .. 8 km) ALONG THE SKI TRAIL
  // =========================================================
  const kmSignGroup = new THREE.Group();
  scene.add(kmSignGroup);
  const kmSignItems = [];

  function createKmSignTex(kmNum) {
    const c = document.createElement('canvas');
    c.width = 256; c.height = 128;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#003580';
    ctx.fillRect(0, 0, 256, 128);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 10;
    ctx.strokeRect(8, 8, 240, 112);
    ctx.fillStyle = '#ffffff';
    ctx.font = '900 62px Segoe UI, Arial, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(kmNum + ' km', 128, 68);
    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    return tex;
  }

  const kmPostMat = new THREE.MeshStandardMaterial({ color: 0x5c4033, roughness: 0.9 });
  for (let km = 1; km <= 8; km++) {
    const targetM = km * 1000;
    let bestI = 0;
    for (let i = 1; i < N; i++) {
      if (PTS[i][4] >= targetM) { bestI = i; break; }
    }
    if (bestI === 0) continue;
    const p = PTS[bestI];
    const pPrev = PTS[Math.max(0, bestI - 2)], pNext = PTS[Math.min(N - 1, bestI + 2)];
    const tx = pNext[0] - pPrev[0], tz = pNext[1] - pPrev[1];
    const len = Math.hypot(tx, tz) || 1;
    const rx = -tz / len, rz = tx / len;
    const heading = Math.atan2(tx, tz);

    const g = new THREE.Group();
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.10, 2.6, 6), kmPostMat);
    post.position.y = 1.3;
    g.add(post);

    const signMat = new THREE.MeshStandardMaterial({ map: createKmSignTex(km), roughness: 0.45 });
    const board = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.78, 0.08), [kmPostMat, kmPostMat, kmPostMat, kmPostMat, signMat, signMat]);
    board.position.y = 2.45;
    g.add(board);

    // Place 2.6 m to the right of the track, angled slightly toward oncoming skier
    const sx = p[0] + rx * 2.6, sz = p[1] + rz * 2.6;
    g.position.set(sx, eleToY(p[2]) + 0.1, sz);
    g.rotation.y = heading + Math.PI - 0.25;
    kmSignGroup.add(g);
    kmSignItems.push({ g, ele: p[2] });
  }

  function updateKmSigns() {
    for (let i = 0; i < kmSignItems.length; i++) {
      kmSignItems[i].g.position.y = eleToY(kmSignItems[i].ele) + 0.1;
    }
  }

  // =========================================================
  // CHEERING FINNISH CROWD WITH FLAGS ("HURRAAVA YLEISÖ")
  // =========================================================
  const crowdGroup = new THREE.Group();
  scene.add(crowdGroup);
  const spectators = [];

  function createFinlandFlagTex() {
    const c = document.createElement('canvas');
    c.width = 128; c.height = 80;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, 128, 80);
    ctx.fillStyle = '#003580';
    ctx.fillRect(0, 29, 128, 22);
    ctx.fillRect(36, 0, 22, 80);
    const tex = new THREE.CanvasTexture(c);
    tex.encoding = THREE.sRGBEncoding;
    return tex;
  }
  const finFlagMat = new THREE.MeshStandardMaterial({ map: createFinlandFlagTex(), side: THREE.DoubleSide, roughness: 0.6 });
  const jacketColors = [0x003893, 0xdc2626, 0xeab308, 0x0d9488, 0xea580c, 0x7c3aed, 0x16a34a, 0x0284c7];
  const specPantsMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 });
  const specSkinMat  = new THREE.MeshStandardMaterial({ color: 0xf1c29b, roughness: 0.65 });
  const specHatMat   = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.7 });
  const flagStickMat = new THREE.MeshStandardMaterial({ color: 0xd6d3d1, roughness: 0.7 });

  // Crowd clusters: Start/Finish, "Havuja, perkele!" steep wall, summit, and scenic spots along the route
  const crowdZones = [
    { idx: 6,           count: 10, spread: 18 }, // Start / Finish stadium
    { idx: META.hardIdx, count: 18, spread: 24 }, // "Havuja, perkele!" brutal climb!
    { idx: META.hiIdx,   count: 10, spread: 20 }, // Highest summit (179 m)
    { idx: Math.floor(N * 0.22), count: 7, spread: 16 },
    { idx: Math.floor(N * 0.45), count: 7, spread: 16 },
    { idx: Math.floor(N * 0.72), count: 8, spread: 18 },
    { idx: N - 14,       count: 8, spread: 16 }, // Finish approach
  ];

  let specSeed = 1999;
  function sRand() { specSeed = (specSeed * 1664525 + 1013904223) % 4294967296; return specSeed / 4294967296; }

  const legGeoS = new THREE.BoxGeometry(0.42, 0.82, 0.26);
  const bodyGeoS = new THREE.BoxGeometry(0.48, 0.68, 0.30);
  const headGeoS = new THREE.SphereGeometry(0.18, 10, 10);
  const hatGeoS  = new THREE.SphereGeometry(0.185, 10, 8, 0, Math.PI * 2, 0, Math.PI * 0.55);
  const armGeoS  = new THREE.CylinderGeometry(0.06, 0.055, 0.62, 6);
  armGeoS.translate(0, 0.28, 0);
  const flagPoleGeoS = new THREE.CylinderGeometry(0.02, 0.02, 1.35, 5);
  flagPoleGeoS.translate(0, 0.65, 0);
  const flagClothGeoS = new THREE.PlaneGeometry(0.85, 0.52);
  flagClothGeoS.translate(0.43, 1.05, 0);

  crowdZones.forEach(zone => {
    for (let k = 0; k < zone.count; k++) {
      const pIdx = Math.max(2, Math.min(N - 3, zone.idx + Math.round((sRand() - 0.5) * zone.spread)));
      const p = PTS[pIdx];
      const p0 = PTS[pIdx - 2], p1 = PTS[pIdx + 2];
      const tx = p1[0] - p0[0], tz = p1[1] - p0[1];
      const len = Math.hypot(tx, tz) || 1;
      const rx = -tz / len, rz = tx / len;
      const side = (k % 2 === 0) ? 1 : -1;
      const distOut = 2.8 + sRand() * 2.2;
      const sx = p[0] + rx * side * distOut;
      const sz = p[1] + rz * side * distOut;

      const sg = new THREE.Group();
      const jMat = new THREE.MeshStandardMaterial({ color: jacketColors[(k + zone.idx) % jacketColors.length], roughness: 0.72 });

      const legs = new THREE.Mesh(legGeoS, specPantsMat); legs.position.y = 0.41; sg.add(legs);
      const body = new THREE.Mesh(bodyGeoS, jMat); body.position.y = 1.15; sg.add(body);
      const head = new THREE.Mesh(headGeoS, specSkinMat); head.position.y = 1.68; sg.add(head);
      const hat  = new THREE.Mesh(hatGeoS, (k % 3 === 0) ? specHatMat : jMat); hat.position.y = 1.74; sg.add(hat);

      const armL = new THREE.Mesh(armGeoS, jMat); armL.position.set(-0.30, 1.38, 0); sg.add(armL);
      const armR = new THREE.Mesh(armGeoS, jMat); armR.position.set( 0.30, 1.38, 0); sg.add(armR);

      // Give ~40% of spectators a waving Finnish flag!
      let flag = null;
      if (k % 5 === 0 || k % 5 === 2) {
        const fg = new THREE.Group();
        fg.position.set(0, 0.52, 0);
        fg.add(new THREE.Mesh(flagPoleGeoS, flagStickMat));
        fg.add(new THREE.Mesh(flagClothGeoS, finFlagMat));
        armR.add(fg);
        flag = fg;
      }

      const scale = 0.95 + sRand() * 0.25;
      sg.scale.setScalar(scale);
      sg.position.set(sx, eleToY(p[2]) + 0.15, sz);
      // Face toward the ski track!
      sg.rotation.y = Math.atan2(p[0] - sx, p[1] - sz);
      crowdGroup.add(sg);

      spectators.push({
        g: sg, armL, armR, flag,
        x: sx, z: sz, ele: p[2],
        phase: sRand() * Math.PI * 2,
        speed: 5.5 + sRand() * 3.5
      });
    }
  });

  function updateCrowdPositions() {
    for (let i = 0; i < spectators.length; i++) {
      spectators[i].g.position.y = eleToY(spectators[i].ele) + 0.15;
    }
  }

  // =========================================================
  // FULL ILLUMINATED SKI TRAIL ("VALAISTU LATU") FOR NIGHT SKIING
  // =========================================================
  const lampSites = []; // {x, z, ele, angle, tx, tz}
  let lastLampDist = -100;
  for (let i = 4; i < N - 4; i++) {
    if (PTS[i][4] - lastLampDist < 52.0) continue;
    const x = PTS[i][0], z = PTS[i][1], ele = PTS[i][2];
    // Avoid placing duplicate poles when the route loops back over the same trail
    let tooClose = false;
    for (let k = 0; k < lampSites.length; k++) {
      const dx = lampSites[k].x - x, dz = lampSites[k].z - z;
      if (dx * dx + dz * dz < 34 * 34) { tooClose = true; break; }
    }
    if (tooClose) continue;
    lastLampDist = PTS[i][4];

    const tx = PTS[i + 2][0] - PTS[i - 2][0];
    const tz = PTS[i + 2][1] - PTS[i - 2][1];
    const len = Math.hypot(tx, tz) || 1;
    // Place pole 3.4 m to the right of the track, arm reaching back over the track
    const rx = -tz / len, rz = tx / len;
    const px = x + rx * 3.4, pz = z + rz * 3.4;
    const armAngle = Math.atan2(-rx, -rz);
    lampSites.push({ x: px, z: pz, trackX: x, trackZ: z, ele, armAngle });
  }

  // Instanced 7.0 m tall ski-trail light poles, angled arms, glowing LED lamp heads, and warm snow light-pool discs
  const poleGeo = new THREE.CylinderGeometry(0.16, 0.22, 7.0, 6);
  poleGeo.translate(0, 3.5, 0);
  const armGeo = new THREE.CylinderGeometry(0.08, 0.1, 2.1, 5);
  armGeo.rotateX(Math.PI / 2 - 0.26);
  armGeo.translate(0, 6.92, 0.92);
  const headGeo = new THREE.BoxGeometry(0.55, 0.22, 0.95);
  headGeo.translate(0, 7.15, 1.88);

  const poleMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.85 });
  const lampHeadMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0, emissive: 0xffd580, emissiveIntensity: 0.15, roughness: 0.3
  });

  const poleInst = new THREE.InstancedMesh(poleGeo, poleMat, lampSites.length);
  const armInst  = new THREE.InstancedMesh(armGeo, poleMat, lampSites.length);
  const headInst = new THREE.InstancedMesh(headGeo, lampHeadMat, lampSites.length);
  scene.add(poleInst, armInst, headInst);

  // Soft golden radial light pool texture projected onto snow under every trail lamp at night!
  function createLightPoolTexture() {
    const c = document.createElement('canvas');
    c.width = 128; c.height = 128;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 64);
    g.addColorStop(0.0, 'rgba(255, 224, 150, 0.72)');
    g.addColorStop(0.45, 'rgba(255, 200, 110, 0.28)');
    g.addColorStop(1.0, 'rgba(255, 180, 90, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 128, 128);
    return new THREE.CanvasTexture(c);
  }
  const poolGeo = new THREE.PlaneGeometry(24, 24);
  poolGeo.rotateX(-Math.PI / 2);
  const poolMat = new THREE.MeshBasicMaterial({
    map: createLightPoolTexture(),
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    opacity: 0.0 // lit up in Night / Yöhiihto mode!
  });
  const poolInst = new THREE.InstancedMesh(poolGeo, poolMat, lampSites.length);
  scene.add(poolInst);

  function updateTrailLamps() {
    for (let i = 0; i < lampSites.length; i++) {
      const L = lampSites[i];
      const y = eleToY(L.ele);
      dummy.position.set(L.x, y, L.z);
      dummy.rotation.set(0, L.armAngle, 0);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      poleInst.setMatrixAt(i, dummy.matrix);
      armInst.setMatrixAt(i, dummy.matrix);
      headInst.setMatrixAt(i, dummy.matrix);

      dummy.position.set(L.trackX, y + 0.45, L.trackZ);
      dummy.rotation.set(0, 0, 0);
      dummy.updateMatrix();
      poolInst.setMatrixAt(i, dummy.matrix);
    }
    poleInst.instanceMatrix.needsUpdate = true;
    armInst.instanceMatrix.needsUpdate = true;
    headInst.instanceMatrix.needsUpdate = true;
    poolInst.instanceMatrix.needsUpdate = true;
  }
  updateTrailLamps();

  // 4 dynamic real-time PointLights that leapfrog to the 4 closest trail lamps around Mika Myllylä at night!
  const activeLampLights = [];
  for (let i = 0; i < 4; i++) {
    const pl = new THREE.PointLight(0xffd27d, 0.0, 95, 1.5);
    scene.add(pl);
    activeLampLights.push(pl);
  }

  function updateDynamicNightLights() {
    if (mood !== 'aurora') return;
    // Find 4 nearest trail lamps to skier
    const scored = [];
    for (let i = 0; i < lampSites.length; i++) {
      const dx = lampSites[i].trackX - curSample.x;
      const dz = lampSites[i].trackZ - curSample.z;
      scored.push({ d2: dx * dx + dz * dz, L: lampSites[i] });
    }
    scored.sort((a, b) => a.d2 - b.d2);
    for (let k = 0; k < activeLampLights.length && k < scored.length; k++) {
      const L = scored[k].L;
      activeLampLights[k].position.set(L.trackX, eleToY(L.ele) + 7.0, L.trackZ);
      activeLampLights[k].intensity = 2.4;
    }
  }

  // =========================================================
  // 3D SKIER AVATAR — MIKA MYLLYLÄ LEGENDARY FINLAND SUIT
  // =========================================================
  const skierGroup = new THREE.Group();

  // Glowing ground ring colored by live HR/speed/elevation
  const skierRing = new THREE.Mesh(
    new THREE.RingGeometry(1.7, 2.5, 28),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.72 })
  );
  skierRing.rotation.x = -Math.PI / 2;
  skierRing.position.y = 0.15;
  skierGroup.add(skierRing);

  const skierLight = new THREE.PointLight(0x7dd3fc, 0.85, 130);
  skierLight.position.set(0, 5, 0);
  skierGroup.add(skierLight);

  // Articulated 3D skier rig (~1.8m human proportions, 1.15x = ~2.05m realistic scale vs 7m light poles & 20m trees!)
  const avatar = new THREE.Group();
  avatar.scale.setScalar(1.15);
  skierGroup.add(avatar);

  // Classic 1998/1999 Finland National Team racing suit materials
  const matFinBlue = new THREE.MeshStandardMaterial({ color: 0x003893, roughness: 0.55 });
  const matFinNavy = new THREE.MeshStandardMaterial({ color: 0x002159, roughness: 0.65 });
  const matWhite   = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.45 });
  const matBibGold = new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.45, emissive: 0x713f12, emissiveIntensity: 0.15 });
  const matSkin    = new THREE.MeshStandardMaterial({ color: 0xf1c29b, roughness: 0.6 });
  const matDark    = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.5 });
  const matSki     = new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.3, metalness: 0.25 });
  const matPole    = new THREE.MeshStandardMaterial({ color: 0x1f2937, roughness: 0.35, metalness: 0.5 });

  // Pelvis / Hips root
  const hips = new THREE.Group();
  hips.position.y = 0.92;
  avatar.add(hips);

  // Torso (leans forward dynamically on climbs & tucks on downhills)
  const torsoPivot = new THREE.Group();
  hips.add(torsoPivot);

  const torsoMesh = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.58, 0.24), matFinBlue);
  torsoMesh.position.y = 0.30;
  torsoMesh.castShadow = true;
  torsoPivot.add(torsoMesh);

  // Crisp white Finnish chest/shoulder stripe
  const stripeMesh = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.11, 0.255), matWhite);
  stripeMesh.position.y = 0.48;
  torsoPivot.add(stripeMesh);

  // Iconic golden-yellow race bib (#1 style) on front & back
  const bibMesh = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.30, 0.265), matBibGold);
  bibMesh.position.y = 0.28;
  torsoPivot.add(bibMesh);

  // Blue stripe across bib
  const bibBar = new THREE.Mesh(new THREE.BoxGeometry(0.20, 0.05, 0.272), matFinBlue);
  bibBar.position.y = 0.34;
  torsoPivot.add(bibBar);

  // Head + Racing Sunglasses + Iconic Finland Blue/White Knit Beanie (Pipo) + Pom-Pom!
  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.72, 0.02);
  torsoPivot.add(headGroup);

  const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.145, 14, 14), matSkin);
  headGroup.add(headMesh);

  const shades = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.055, 0.07), matDark);
  shades.position.set(0, 0.02, 0.125);
  headGroup.add(shades);

  // White beanie cuff
  const beanieCuff = new THREE.Mesh(new THREE.CylinderGeometry(0.152, 0.154, 0.075, 14), matWhite);
  beanieCuff.position.y = 0.085;
  headGroup.add(beanieCuff);

  // Finland-blue beanie crown
  const beanieTop = new THREE.Mesh(new THREE.SphereGeometry(0.148, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.58), matFinBlue);
  beanieTop.position.y = 0.10;
  headGroup.add(beanieTop);

  // Classic knit pom-pom on top!
  const pomPom = new THREE.Mesh(new THREE.SphereGeometry(0.052, 10, 10), matWhite);
  pomPom.position.set(0, 0.255, -0.02);
  headGroup.add(pomPom);

  // Helper to build articulated Arm + Ski Pole
  function makeArm(side) {
    const shoulder = new THREE.Group();
    shoulder.position.set(side * 0.265, 0.54, 0);
    torsoPivot.add(shoulder);

    const upperArm = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.05, 0.34, 8), matFinBlue);
    upperArm.position.y = -0.17;
    shoulder.add(upperArm);

    const sleeveStripe = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.056, 0.07, 8), matWhite);
    sleeveStripe.position.y = -0.08;
    shoulder.add(sleeveStripe);

    const elbow = new THREE.Group();
    elbow.position.y = -0.34;
    shoulder.add(elbow);

    const foreArm = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.042, 0.30, 8), matWhite);
    foreArm.position.y = -0.15;
    elbow.add(foreArm);

    const glove = new THREE.Mesh(new THREE.SphereGeometry(0.055, 8, 8), matDark);
    glove.position.y = -0.31;
    elbow.add(glove);

    // Carbon racing ski pole + snow basket
    const polePivot = new THREE.Group();
    polePivot.position.set(0, -0.31, 0);
    elbow.add(polePivot);

    const poleShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.01, 1.38, 6), matPole);
    poleShaft.position.y = -0.62;
    polePivot.add(poleShaft);

    const basket = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.018, 10), matBibGold);
    basket.position.y = -1.24;
    polePivot.add(basket);

    return { shoulder, elbow, polePivot };
  }
  const leftArm = makeArm(-1);
  const rightArm = makeArm(1);

  // Helper to build articulated Leg + Classic Cross-Country Ski
  function makeLeg(side) {
    const hip = new THREE.Group();
    hip.position.set(side * 0.115, 0, 0);
    hips.add(hip);

    const thigh = new THREE.Mesh(new THREE.CylinderGeometry(0.082, 0.068, 0.44, 8), matFinNavy);
    thigh.position.y = -0.22;
    hip.add(thigh);

    const knee = new THREE.Group();
    knee.position.y = -0.44;
    hip.add(knee);

    const shin = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.052, 0.44, 8), matFinBlue);
    shin.position.y = -0.22;
    knee.add(shin);

    const ankle = new THREE.Group();
    ankle.position.y = -0.44;
    knee.add(ankle);

    const boot = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.10, 0.26), matDark);
    boot.position.set(0, -0.02, 0.05);
    ankle.add(boot);

    // Long classic racing ski + upturned tip!
    const ski = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.025, 2.05), matSki);
    ski.position.set(0, -0.075, 0.12);
    ankle.add(ski);

    const skiTip = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.025, 0.24), matWhite);
    skiTip.position.set(0, -0.02, 1.22);
    skiTip.rotation.x = -0.55;
    ankle.add(skiTip);

    return { hip, knee, ankle };
  }
  const leftLeg = makeLeg(-1);
  const rightLeg = makeLeg(1);

  scene.add(skierGroup);

  // =========================================================
  // FEMALE SKIER FOLLOWING EFFORTLESSLY (FINLAND WOMEN'S NATIONAL TEAM SUIT)
  // =========================================================
  const fSkierGroup = new THREE.Group();
  const fAvatar = new THREE.Group();
  fAvatar.scale.setScalar(1.06); // sleek athletic female proportions (~1.85m)
  fSkierGroup.add(fAvatar);

  const matFWhite   = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.42 });
  const matFIceBlue = new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.48 });
  const matFNavy    = new THREE.MeshStandardMaterial({ color: 0x002d72, roughness: 0.58 });
  const matFPink    = new THREE.MeshStandardMaterial({ color: 0xf43f5e, roughness: 0.45 }); // women's team accent
  const matFHair    = new THREE.MeshStandardMaterial({ color: 0x261a14, roughness: 0.72 }); // short dark hair
  const matFSki     = new THREE.MeshStandardMaterial({ color: 0xf43f5e, roughness: 0.30, metalness: 0.2 });

  const fHips = new THREE.Group();
  fHips.position.y = 0.90;
  fAvatar.add(fHips);

  const fTorso = new THREE.Group();
  fHips.add(fTorso);

  // Sleek white & Finland-blue women's national team top with diagonal ice-blue/coral team bands
  const fTorsoMesh = new THREE.Mesh(new THREE.BoxGeometry(0.35, 0.54, 0.21), matFWhite);
  fTorsoMesh.position.y = 0.28;
  fTorso.add(fTorsoMesh);

  const fStripeBlue = new THREE.Mesh(new THREE.BoxGeometry(0.37, 0.14, 0.225), matFIceBlue);
  fStripeBlue.position.y = 0.38;
  fTorso.add(fStripeBlue);

  const fStripeAccent = new THREE.Mesh(new THREE.BoxGeometry(0.37, 0.055, 0.228), matFPink);
  fStripeAccent.position.y = 0.26;
  fTorso.add(fStripeAccent);

  // Head + white/blue Finland racing headband + flowing Nordic ponytail!
  const fHead = new THREE.Group();
  fHead.position.set(0, 0.68, 0.02);
  fTorso.add(fHead);
  fHead.add(new THREE.Mesh(new THREE.SphereGeometry(0.132, 14, 14), matSkin));

  const fShades = new THREE.Mesh(new THREE.BoxGeometry(0.20, 0.05, 0.065), matFPink);
  fShades.position.set(0, 0.02, 0.115);
  fHead.add(fShades);

  const fBand = new THREE.Mesh(new THREE.CylinderGeometry(0.139, 0.141, 0.065, 14), matFWhite);
  fBand.position.y = 0.062;
  fHead.add(fBand);

  // Neat short dark hair (crown + short back/sides under headband)
  const fHairTop = new THREE.Mesh(new THREE.SphereGeometry(0.138, 12, 10, 0, Math.PI * 2, 0, Math.PI * 0.56), matFHair);
  fHairTop.position.y = 0.072;
  fHead.add(fHairTop);

  const fShortHairBack = new THREE.Mesh(new THREE.SphereGeometry(0.137, 12, 10, Math.PI * 0.65, Math.PI * 1.7, Math.PI * 0.35, Math.PI * 0.48), matFHair);
  fShortHairBack.position.set(0, 0.01, -0.015);
  fHead.add(fShortHairBack);

  function makeFemaleArm(side) {
    const sh = new THREE.Group();
    sh.position.set(side * 0.22, 0.50, 0);
    fTorso.add(sh);
    const ua = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.042, 0.32, 8), matFWhite);
    ua.position.y = -0.16; sh.add(ua);
    const el = new THREE.Group(); el.position.y = -0.32; sh.add(el);
    const fa = new THREE.Mesh(new THREE.CylinderGeometry(0.040, 0.036, 0.28, 8), matFIceBlue);
    fa.position.y = -0.14; el.add(fa);
    const gl = new THREE.Mesh(new THREE.SphereGeometry(0.046, 8, 8), matFWhite);
    gl.position.y = -0.29; el.add(gl);
    const pp = new THREE.Group(); pp.position.y = -0.29; el.add(pp);
    const ps = new THREE.Mesh(new THREE.CylinderGeometry(0.010, 0.009, 1.32, 6), matFWhite);
    ps.position.y = -0.58; pp.add(ps);
    const bk = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.016, 8), matFPink);
    bk.position.y = -1.18; pp.add(bk);
    return { shoulder: sh, elbow: el, polePivot: pp };
  }
  const fLeftArm = makeFemaleArm(-1);
  const fRightArm = makeFemaleArm(1);

  function makeFemaleLeg(side) {
    const hip = new THREE.Group(); hip.position.set(side * 0.095, 0, 0); fHips.add(hip);
    const th = new THREE.Mesh(new THREE.CylinderGeometry(0.072, 0.058, 0.42, 8), matFNavy);
    th.position.y = -0.21; hip.add(th);
    const kn = new THREE.Group(); kn.position.y = -0.42; hip.add(kn);
    const sh = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.044, 0.42, 8), matFNavy);
    sh.position.y = -0.21; kn.add(sh);
    const an = new THREE.Group(); an.position.y = -0.42; kn.add(an);
    const bt = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.09, 0.24), matFWhite);
    bt.position.set(0, -0.02, 0.04); an.add(bt);
    const sk = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.022, 1.92), matFSki);
    sk.position.set(0, -0.07, 0.10); an.add(sk);
    const tp = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.022, 0.22), matFWhite);
    tp.position.set(0, -0.018, 1.13); tp.rotation.x = -0.55; an.add(tp);
    return { hip, knee: kn, ankle: an };
  }
  const fLeftLeg = makeFemaleLeg(-1);
  const fRightLeg = makeFemaleLeg(1);

  scene.add(fSkierGroup);

  const labelsLayer = document.getElementById('labels-layer');

  // Landmark pins
  const landmarks = [
    { idx: 0, label: '🏁 Lähtö / Maali', sub: `${Math.round(PTS[0][2])} m`, color: 0x38bdf8 },
    { idx: META.hardIdx, label: '🔥 Havuja, perkele!', sub: `${META.hardHr} bpm • +${META.hardSlopePct}%`, color: 0xf43f5e },
    { idx: META.hiIdx, label: '⛰️ Korkein kohta', sub: `${META.eleMax} m`, color: 0xfbbf24 },
    { idx: META.loIdx, label: '❄️ Alin kohta', sub: `${META.eleMin} m`, color: 0x6ee7b7 }
  ];
  const pinMeshes = [];
  landmarks.forEach(lm => {
    const g = new THREE.Group();
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 24, 8), new THREE.MeshBasicMaterial({ color: lm.color }));
    pole.position.y = 12;
    const head = new THREE.Mesh(new THREE.SphereGeometry(2.4, 14, 14), new THREE.MeshStandardMaterial({ color: lm.color, emissive: lm.color, emissiveIntensity: 0.55 }));
    head.position.y = 25;
    g.add(pole, head);
    scene.add(g);

    const el = document.createElement('div');
    el.className = 'pin-label';
    el.innerHTML = `${lm.label} <span>${lm.sub}</span>`;
    labelsLayer.appendChild(el);
    pinMeshes.push({ lm, group: g, el });
  });

  // Subtle, unobtrusive photo pins (slender 7m pole + small glowing amber marker)
  const photoPins = [];
  PHOTOS.forEach((ph, idx) => {
    const g = new THREE.Group();
    const pole = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.14, 6.8, 6),
      new THREE.MeshBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.65 })
    );
    pole.position.y = 3.4;
    const beacon = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.85, 0),
      new THREE.MeshStandardMaterial({ color: 0xfde68a, emissive: 0xf59e0b, emissiveIntensity: 0.75 })
    );
    beacon.position.y = 7.2;
    g.add(pole, beacon);
    scene.add(g);

    const el = document.createElement('div');
    el.className = 'photo-pin';
    el.title = `Avaa kuva klo ${ph.timeStr} (${ph.distKm} km, ${ph.ele.toFixed(1)} m)`;
    el.innerHTML = `<div class="photo-pin-card"><img src="${ph.thumb}" alt="Kuva ${idx+1}" /></div><div class="photo-pin-time">📷 ${ph.shortTime}</div>`;
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      openLightbox(idx);
    });
    labelsLayer.appendChild(el);
    photoPins.push({ ph, group: g, beacon, el });
  });

  function updatePinPositions() {
    pinMeshes.forEach(pm => {
      const p = PTS[pm.lm.idx];
      pm.group.position.set(p[0], eleToY(p[2]) + 1.2, p[1]);
      pm.group.visible = showPins;
      pm.el.style.display = showPins ? 'block' : 'none';
    });
    photoPins.forEach(pp => {
      pp.group.position.set(pp.ph.x, eleToY(pp.ph.ele) + 1.2, pp.ph.z);
      pp.group.visible = showPhotos;
      pp.el.style.display = showPhotos ? 'flex' : 'none';
    });
  }
  updatePinPositions();

  // =========================================================
  // LIGHTBOX PHOTO GALLERY
  // =========================================================
  const lbEl = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbTitle = document.getElementById('lb-title');
  const lbMeta = document.getElementById('lb-meta');
  const lbStrip = document.getElementById('lb-strip');
  let activePhotoIdx = 0;

  PHOTOS.forEach((ph, i) => {
    const ti = document.createElement('img');
    ti.src = ph.thumb;
    ti.title = `Klo ${ph.timeStr} (${ph.distKm} km)`;
    ti.addEventListener('click', () => showLightboxPhoto(i));
    lbStrip.appendChild(ti);
  });

  function showLightboxPhoto(idx) {
    if (!PHOTOS.length) return;
    activePhotoIdx = (idx + PHOTOS.length) % PHOTOS.length;
    const ph = PHOTOS[activePhotoIdx];
    lbImg.src = ph.full;
    lbTitle.textContent = `Kuva ${activePhotoIdx + 1} / ${PHOTOS.length} • Klo ${ph.timeStr}`;
    lbMeta.textContent = `Matka ${ph.distKm.toFixed(2)} km • Korkeus ${ph.ele.toFixed(1)} m (N2000) • Syke ${ph.hr} bpm • Vauhti ${ph.speed.toFixed(1)} km/h`;
    Array.from(lbStrip.children).forEach((el, k) => el.classList.toggle('active', k === activePhotoIdx));
  }

  function openLightbox(idx) {
    if (!PHOTOS.length) return;
    isPlaying = false;
    syncPlayBtn();
    showLightboxPhoto(idx);
    lbEl.classList.add('open');
  }
  function closeLightbox() {
    lbEl.classList.remove('open');
  }

  document.getElementById('lb-close').addEventListener('click', closeLightbox);
  document.getElementById('lb-prev').addEventListener('click', () => showLightboxPhoto(activePhotoIdx - 1));
  document.getElementById('lb-next').addEventListener('click', () => showLightboxPhoto(activePhotoIdx + 1));
  lbEl.addEventListener('click', e => { if (e.target === lbEl) closeLightbox(); });

  document.getElementById('lb-jump').addEventListener('click', () => {
    const ph = PHOTOS[activePhotoIdx];
    playTime = ph.elapsedSec;
    updateTelemetryAndSkier();
    // Switch to Orbit and focus right on the photo location
    cameraMode = 'orbit';
    controls.enabled = true;
    document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === 'orbit'));
    const ty = eleToY(ph.ele) + 8;
    controls.target.set(ph.x, ty, ph.z);
    camera.position.set(ph.x + 85, ty + 55, ph.z + 105);
    controls.update();
    closeLightbox();
  });

  document.getElementById('btn-gallery').addEventListener('click', () => openLightbox(0));

  // =========================================================
  // FALLING SNOW PARTICLES
  // =========================================================
  const SNOW_COUNT = 1600;
  const snowGeo = new THREE.BufferGeometry();
  const snowPos = new Float32Array(SNOW_COUNT * 3);
  const snowVel = new Float32Array(SNOW_COUNT);
  for (let i = 0; i < SNOW_COUNT; i++) {
    snowPos[i * 3] = (Math.random() - 0.5) * 2000;
    snowPos[i * 3 + 1] = Math.random() * 440 + 8;
    snowPos[i * 3 + 2] = (Math.random() - 0.5) * 1100;
    snowVel[i] = 12 + Math.random() * 18;
  }
  snowGeo.setAttribute('position', new THREE.BufferAttribute(snowPos, 3));
  function createSnowflakeTex() {
    const c = document.createElement('canvas');
    c.width = 32; c.height = 32;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(16, 16, 1, 16, 16, 15);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.5, 'rgba(240,248,255,0.75)');
    g.addColorStop(1, 'rgba(240,248,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 32, 32);
    return new THREE.CanvasTexture(c);
  }
  const snowPoints = new THREE.Points(snowGeo, new THREE.PointsMaterial({
    color: 0xffffff, map: createSnowflakeTex(), size: 3.6, transparent: true, opacity: 0.82, depthWrite: false
  }));
  scene.add(snowPoints);

  // =========================================================
  // MOOD & SURFACE SWITCHERS
  // =========================================================
  function applyMood(newMood) {
    mood = newMood;
    if (mood === 'day') {
      skyUniforms.topColor.value.setHex(0x1b3b6f);
      skyUniforms.midColor.value.setHex(0x6d98c4);
      skyUniforms.horizonColor.value.setHex(0xf6cba8);
      skyUniforms.sunGlow.value = 1.0;
      scene.fog.color.setHex(0xcbdcf0); scene.fog.density = 0.00038;
      hemiLight.color.setHex(0xdbeafe); hemiLight.groundColor.setHex(0x3b5984); hemiLight.intensity = 0.92;
      sunLight.color.setHex(0xffdfb8); sunLight.intensity = 1.32;
      rimLight.intensity = 0.38; skierLight.intensity = 0.7;
      auroraUniforms.opacity.value = 0.0; renderer.toneMappingExposure = 1.06;
      bldgWallMat.map = facadeTexDay; bldgWallMat.emissiveIntensity = 0.0; bldgWallMat.needsUpdate = true;
      lampHeadMat.emissiveIntensity = 0.15;
      poolMat.opacity = 0.0;
      activeLampLights.forEach(pl => pl.intensity = 0.0);
      treeBillboardUniforms.lightTint.value.setRGB(1.02, 1.02, 1.05);
      treeBillboardUniforms.fogColor.value.setHex(0xcbdcf0);
      treeBillboardUniforms.fogDensity.value = 0.00038;
    } else {
      skyUniforms.topColor.value.setHex(0x030814);
      skyUniforms.midColor.value.setHex(0x0b1c36);
      skyUniforms.horizonColor.value.setHex(0x132b4a);
      skyUniforms.sunGlow.value = 0.0;
      scene.fog.color.setHex(0x0a1628); scene.fog.density = 0.00046;
      hemiLight.color.setHex(0x4b77b5); hemiLight.groundColor.setHex(0x0a1426); hemiLight.intensity = 0.45;
      sunLight.color.setHex(0x68b5ff); sunLight.intensity = 0.36;
      rimLight.intensity = 0.42; skierLight.intensity = 2.6;
      auroraUniforms.opacity.value = 0.92; renderer.toneMappingExposure = 1.18;
      bldgWallMat.map = facadeTexNight; bldgWallMat.emissiveIntensity = 1.15; bldgWallMat.needsUpdate = true;
      lampHeadMat.emissiveIntensity = 2.8;
      poolMat.opacity = 0.85;
      treeBillboardUniforms.lightTint.value.setRGB(0.42, 0.48, 0.62);
      treeBillboardUniforms.fogColor.value.setHex(0x0a1628);
      treeBillboardUniforms.fogDensity.value = 0.00046;
      updateDynamicNightLights();
    }
    if (routeLineFull) routeLineFull.material.emissiveIntensity = mood === 'aurora' ? 0.35 : 0.06;
    if (routeHerringMesh) routeHerringMesh.material.emissiveIntensity = mood === 'aurora' ? 0.38 : 0.06;
    pisteMeshes.forEach(m => m.material.emissiveIntensity = mood === 'aurora' ? 0.58 : 0.05);
  }

  // =========================================================
  // TRACK INTERPOLATION & 2D PROFILE CHART (WITH PHOTO DOTS)
  // =========================================================
  function sampleAtTime(t) {
    t = Math.max(0, Math.min(TOTAL_TIME, t));
    let lo = 0, hi = N - 1;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (PTS[mid][3] <= t) lo = mid; else hi = mid;
    }
    const p0 = PTS[lo], p1 = PTS[hi];
    const dt = p1[3] - p0[3], f = dt > 0 ? (t - p0[3]) / dt : 0;
    const x = p0[0] + (p1[0] - p0[0]) * f;
    const z = p0[1] + (p1[1] - p0[1]) * f;
    const ele = p0[2] + (p1[2] - p0[2]) * f;
    const dist = p0[4] + (p1[4] - p0[4]) * f;
    const hr = p0[5] + (p1[5] - p0[5]) * f;
    const spd = p0[6] + (p1[6] - p0[6]) * f;
    const gain = p0[7] + (p1[7] - p0[7]) * f;
    const aheadIdx = Math.min(N - 1, lo + 8);
    const backIdx = Math.max(0, lo - 4);
    const dx = PTS[aheadIdx][0] - x, dz = PTS[aheadIdx][1] - z;
    const heading = (dx * dx + dz * dz > 1) ? Math.atan2(dx, dz) : 0;
    const dDist = Math.max(1.0, PTS[aheadIdx][4] - PTS[backIdx][4]);
    const slope = (PTS[aheadIdx][2] - PTS[backIdx][2]) / dDist;
    const mapU = p0[8] + (p1[8] - p0[8]) * f;
    const mapV = p0[9] + (p1[9] - p0[9]) * f;
    return { x, z, y: eleToY(ele), ele, dist, hr, spd, gain, heading, slope, mapU, mapV, idx: lo };
  }

  const profCanvas = document.getElementById('profile-canvas');
  const profCtx = profCanvas.getContext('2d');

  function drawProfile(curFrac) {
    const rect = profCanvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (profCanvas.width !== Math.floor(rect.width * dpr) || profCanvas.height !== Math.floor(rect.height * dpr)) {
      profCanvas.width = Math.floor(rect.width * dpr);
      profCanvas.height = Math.floor(rect.height * dpr);
    }
    const w = profCanvas.width, h = profCanvas.height;
    profCtx.clearRect(0, 0, w, h);
    const padY = 8 * dpr, innerH = h - padY * 2;

    const grad = profCtx.createLinearGradient(0, padY, 0, h);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.42)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.04)');

    profCtx.beginPath();
    profCtx.moveTo(0, h);
    for (let i = 0; i < N; i += 2) {
      const px2 = (PTS[i][3] / TOTAL_TIME) * w;
      const py2 = h - padY - ((PTS[i][2] - META.eleMin) / Math.max(1, META.eleMax - META.eleMin)) * innerH;
      profCtx.lineTo(px2, py2);
    }
    profCtx.lineTo(w, h);
    profCtx.closePath();
    profCtx.fillStyle = grad;
    profCtx.fill();

    profCtx.beginPath();
    for (let i = 0; i < N; i += 2) {
      const px2 = (PTS[i][3] / TOTAL_TIME) * w;
      const py2 = h - padY - ((PTS[i][2] - META.eleMin) / Math.max(1, META.eleMax - META.eleMin)) * innerH;
      if (i === 0) profCtx.moveTo(px2, py2); else profCtx.lineTo(px2, py2);
    }
    profCtx.strokeStyle = '#7dd3fc';
    profCtx.lineWidth = 1.6 * dpr;
    profCtx.stroke();

    profCtx.beginPath();
    for (let i = 0; i < N; i += 3) {
      const px2 = (PTS[i][3] / TOTAL_TIME) * w;
      const py2 = h - padY - ((PTS[i][5] - META.hrMin) / Math.max(1, META.hrMax - META.hrMin)) * innerH * 0.85;
      if (i === 0) profCtx.moveTo(px2, py2); else profCtx.lineTo(px2, py2);
    }
    profCtx.strokeStyle = 'rgba(251, 113, 133, 0.72)';
    profCtx.lineWidth = 1.2 * dpr;
    profCtx.stroke();

    // Amber photo markers on elevation profile
    for (let i = 0; i < PHOTOS.length; i++) {
      const ph = PHOTOS[i];
      const px2 = (ph.elapsedSec / TOTAL_TIME) * w;
      const py2 = h - padY - ((ph.ele - META.eleMin) / Math.max(1, META.eleMax - META.eleMin)) * innerH;
      profCtx.beginPath();
      profCtx.arc(px2, py2, 4.2 * dpr, 0, Math.PI * 2);
      profCtx.fillStyle = '#fbbf24';
      profCtx.fill();
      profCtx.strokeStyle = '#0b1322';
      profCtx.lineWidth = 1.4 * dpr;
      profCtx.stroke();
    }

    const cx = curFrac * w;
    profCtx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    profCtx.fillRect(0, 0, cx, h);
    profCtx.beginPath();
    profCtx.moveTo(cx, 0); profCtx.lineTo(cx, h);
    profCtx.strokeStyle = '#ffffff'; profCtx.lineWidth = 2 * dpr; profCtx.stroke();
  }

  let scrubbing = false;
  function scrubFromEvent(e) {
    const rect = profCanvas.parentElement.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    playTime = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)) * TOTAL_TIME;
    endPhotoPause();
    // Mark photos strictly before new playTime as already passed so scrubbing forward works cleanly
    shownPhotoIds.clear();
    for (let i = 0; i < PHOTOS.length; i++) {
      if (PHOTOS[i].elapsedSec < playTime - 2) shownPhotoIds.add(i);
    }
    havujaTriggered = (playTime > META.hardTimeSec + 2);
    updateTelemetryAndSkier();
  }
  const chartWrap = document.getElementById('chart-wrap');
  chartWrap.addEventListener('mousedown', e => { scrubbing = true; scrubFromEvent(e); });
  window.addEventListener('mousemove', e => { if (scrubbing) scrubFromEvent(e); });
  window.addEventListener('mouseup', () => { scrubbing = false; });
  chartWrap.addEventListener('touchstart', e => { scrubbing = true; scrubFromEvent(e); }, { passive: true });
  window.addEventListener('touchmove', e => { if (scrubbing) scrubFromEvent(e); }, { passive: true });
  window.addEventListener('touchend', () => { scrubbing = false; });

  function sampleAtDist(distM) {
    const maxD = PTS[N - 1][4];
    distM = Math.max(0, Math.min(maxD, distM));
    let lo = 0, hi = N - 1;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (PTS[mid][4] <= distM) lo = mid; else hi = mid;
    }
    const p0 = PTS[lo], p1 = PTS[hi];
    const dd = p1[4] - p0[4];
    const f = dd > 0.01 ? (distM - p0[4]) / dd : 0;
    const x = p0[0] + (p1[0] - p0[0]) * f;
    const z = p0[1] + (p1[1] - p0[1]) * f;
    const ele = p0[2] + (p1[2] - p0[2]) * f;
    const aheadIdx = Math.min(N - 1, lo + 8);
    const backIdx = Math.max(0, lo - 4);
    const dx = PTS[aheadIdx][0] - x, dz = PTS[aheadIdx][1] - z;
    const heading = (dx * dx + dz * dz > 1) ? Math.atan2(dx, dz) : smoothHeading;
    const sd = Math.max(1.0, PTS[aheadIdx][4] - PTS[backIdx][4]);
    const slope = (PTS[aheadIdx][2] - PTS[backIdx][2]) / sd;
    return { x, z, y: eleToY(ele), heading, slope };
  }

  let curSample = sampleAtTime(0);
  let smoothHeading = curSample.heading;
  let fSmoothHeading = curSample.heading;
  let fStridePhase = 0;
  let fRelOffsetM = -4.5; // negative = behind Mika, positive = ahead of Mika (overtakes uphill!)
  const fTargetPos = new THREE.Vector3();
  let fPosInited = false;
  // Position camera immediately behind the skier at the start line
  camera.position.set(
    curSample.x - Math.sin(smoothHeading) * 28,
    curSample.y + 11,
    curSample.z - Math.cos(smoothHeading) * 28
  );
  controls.target.set(
    curSample.x + Math.sin(smoothHeading) * 18,
    curSample.y + 3.5,
    curSample.z + Math.cos(smoothHeading) * 18
  );
  camera.lookAt(controls.target);

  function formatClock(sec) {
    const d = new Date(META.startEpochMs + sec * 1000);
    const utc = d.getTime() + d.getTimezoneOffset() * 60000;
    const eet = new Date(utc + 2 * 3600000);
    return String(eet.getHours()).padStart(2, '0') + ':' + String(eet.getMinutes()).padStart(2, '0');
  }

  function updateTelemetryAndSkier() {
    curSample = sampleAtTime(playTime);
    // Sit skis flush inside the groomed classic ski tracks!
    skierGroup.position.set(curSample.x, curSample.y + 0.55, curSample.z);

    let diff = curSample.heading - smoothHeading;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    smoothHeading += diff * 0.14;
    skierGroup.rotation.y = smoothHeading;

    // Pitch skis slightly with hill slope
    avatar.rotation.x = Math.max(-0.28, Math.min(0.28, -curSample.slope * 1.4));
    // Hide avatars in FPV mode so they never block first-person view
    avatar.visible = (cameraMode !== 'fpv');
    fAvatar.visible = (cameraMode !== 'fpv');

    // Silky-smooth linearly interpolated position for the female national-team skier:
    //  - Glides effortlessly AHEAD of Mika on uphills (+7 m)
    //  - Mika swoops back PAST her on downhills (-7 m)
    const rawTargetDist = curSample.dist + fRelOffsetM;
    let fx, fz, fy, fHeading, fSlope;
    if (rawTargetDist >= 0.5 && rawTargetDist <= PTS[N - 1][4] - 0.5) {
      const fsamp = sampleAtDist(rawTargetDist);
      fx = fsamp.x; fz = fsamp.z; fy = fsamp.y;
      fHeading = fsamp.heading; fSlope = fsamp.slope;
    } else {
      fx = curSample.x + Math.sin(smoothHeading) * fRelOffsetM;
      fz = curSample.z + Math.cos(smoothHeading) * fRelOffsetM;
      fy = curSample.y;
      fHeading = smoothHeading; fSlope = curSample.slope;
    }
    const passingBoost = Math.max(0, 1.0 - Math.abs(fRelOffsetM) / 4.5);
    const sideOffset = 0.65 + passingBoost * 0.65;
    const sideRx = -Math.cos(fHeading), sideRz = Math.sin(fHeading);
    fTargetPos.set(fx + sideRx * sideOffset, fy + 0.55, fz + sideRz * sideOffset);
    if (!fPosInited || scrubbing) {
      fSkierGroup.position.copy(fTargetPos);
      fPosInited = true;
    } else {
      fSkierGroup.position.lerp(fTargetPos, 0.35);
    }
    let fDiff = fHeading - fSmoothHeading;
    while (fDiff > Math.PI) fDiff -= Math.PI * 2;
    while (fDiff < -Math.PI) fDiff += Math.PI * 2;
    fSmoothHeading += fDiff * 0.14;
    fSkierGroup.rotation.y = fSmoothHeading;
    fAvatar.rotation.x += (Math.max(-0.26, Math.min(0.26, -fSlope * 1.3)) - fAvatar.rotation.x) * 0.18;

    const c = pointColorAt(curSample.idx);
    skierRing.material.color.copy(c);

    document.getElementById('t-clock').textContent = formatClock(playTime);
    document.getElementById('t-dist').textContent = (curSample.dist / 1000).toFixed(2) + ' km';
    document.getElementById('t-ele').textContent = curSample.ele.toFixed(1) + ' m';
    document.getElementById('t-hr').textContent = Math.round(curSample.hr) + ' bpm';
    document.getElementById('t-spd').textContent = curSample.spd.toFixed(1) + ' km/h';
    document.getElementById('t-gain').textContent = '+' + Math.round(curSample.gain) + ' m';
    drawProfile(playTime / TOTAL_TIME);
    drawMinimap();
  }

  // =========================================================
  // LIVE OPENSTREETMAP VUOKATTI MINIMAP
  // =========================================================
  const mmBox = document.getElementById('minimap-box');
  const mmCanvas = document.getElementById('minimap-canvas');
  const mmCtx = mmCanvas.getContext('2d');
  const mmImg = new Image();
  let mmLoaded = false;
  let showMap = true;
  mmImg.onload = () => { mmLoaded = true; drawMinimap(); };
  if (window.OSM_MAP_URI) mmImg.src = window.OSM_MAP_URI;

  mmBox.addEventListener('click', () => {
    if (window.innerWidth <= 820) mmBox.classList.toggle('expanded');
  });

  function drawMinimap() {
    if (!showMap) return;
    const w = mmCanvas.width, h = mmCanvas.height;
    mmCtx.clearRect(0, 0, w, h);
    if (mmLoaded) {
      mmCtx.drawImage(mmImg, 0, 0, w, h);
      // Slight contrast veil so route & skier pop crisply
      mmCtx.fillStyle = 'rgba(8, 16, 30, 0.14)';
      mmCtx.fillRect(0, 0, w, h);
    } else {
      mmCtx.fillStyle = '#122036';
      mmCtx.fillRect(0, 0, w, h);
    }

    // Full 8.94 km route outline (white border + cobalt blue)
    mmCtx.lineCap = 'round';
    mmCtx.lineJoin = 'round';
    mmCtx.beginPath();
    for (let i = 0; i < N; i += 3) {
      const mx = PTS[i][8] * w, my = PTS[i][9] * h;
      if (i === 0) mmCtx.moveTo(mx, my); else mmCtx.lineTo(mx, my);
    }
    mmCtx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    mmCtx.lineWidth = 6;
    mmCtx.stroke();
    mmCtx.strokeStyle = '#0284c7';
    mmCtx.lineWidth = 3.2;
    mmCtx.stroke();

    // Completed portion highlighted in bright amber-cyan
    mmCtx.beginPath();
    for (let i = 0; i <= curSample.idx; i += 3) {
      const mx = PTS[i][8] * w, my = PTS[i][9] * h;
      if (i === 0) mmCtx.moveTo(mx, my); else mmCtx.lineTo(mx, my);
    }
    mmCtx.strokeStyle = '#38bdf8';
    mmCtx.lineWidth = 3.6;
    mmCtx.stroke();

    // 8 photo dots on OSM map
    for (let i = 0; i < PHOTOS.length; i++) {
      const pi = PHOTOS[i].gpxIdx;
      const px = PTS[pi][8] * w, py = PTS[pi][9] * h;
      mmCtx.beginPath();
      mmCtx.arc(px, py, 4.5, 0, Math.PI * 2);
      mmCtx.fillStyle = '#fbbf24';
      mmCtx.fill();
      mmCtx.strokeStyle = '#0b1322';
      mmCtx.lineWidth = 1.6;
      mmCtx.stroke();
    }

    // Live skier position beacon (pulsing red/white dot + heading arrow!)
    const sx = curSample.mapU * w;
    const sy = curSample.mapV * h;
    mmCtx.beginPath();
    mmCtx.arc(sx, sy, 12, 0, Math.PI * 2);
    mmCtx.fillStyle = 'rgba(244, 63, 94, 0.34)';
    mmCtx.fill();
    mmCtx.beginPath();
    mmCtx.arc(sx, sy, 6.5, 0, Math.PI * 2);
    mmCtx.fillStyle = '#f43f5e';
    mmCtx.fill();
    mmCtx.strokeStyle = '#ffffff';
    mmCtx.lineWidth = 2.4;
    mmCtx.stroke();
  }
  updateTelemetryAndSkier();

  // =========================================================
  // WEB AUDIO SYNTHESIZER: DEFAULT ON HEARTBEAT + HERRINGBONE SFX
  // =========================================================
  let audioCtx = null;
  let noiseBuf = null;
  let audioEnabled = true;
  let heartbeatOn = true;      // ON by default!
  let herringSoundOn = true;   // Uphill herringbone sound ON by default!
  let hbTimer = 0;
  const hrHeartEl = document.getElementById('hr-heart');

  // Auto-unlock browser Web Audio on the very first tap/click/keypress anywhere
  function unlockAudioOnce() {
    if (audioEnabled || heartbeatOn || herringSoundOn) ensureAudioCtx();
    window.removeEventListener('pointerdown', unlockAudioOnce);
    window.removeEventListener('keydown', unlockAudioOnce);
  }
  window.addEventListener('pointerdown', unlockAudioOnce, { passive: true });
  window.addEventListener('keydown', unlockAudioOnce, { passive: true });

  function ensureAudioCtx() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      audioCtx = new AC();
      // Pre-generate 1s white noise buffer for crisp snow/pole effects
      const len = audioCtx.sampleRate;
      noiseBuf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
      const data = noiseBuf.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
    return audioCtx;
  }

  function syncAudioButtons() {
    const label = heartbeatOn ? '💓 Syke PÄÄLLÄ' : '🔇 Syke (F)';
    const b1 = document.getElementById('audio-btn');
    const b2 = document.getElementById('btn-audio-ctrl');
    b1.textContent = label;
    b2.textContent = label;
    b1.classList.toggle('active', heartbeatOn);
    b2.classList.toggle('active', heartbeatOn);
  }

  function toggleAudio() {
    heartbeatOn = !heartbeatOn;
    audioEnabled = heartbeatOn;
    if (heartbeatOn) ensureAudioCtx();
    syncAudioButtons();
  }
  document.getElementById('audio-btn').addEventListener('click', toggleAudio);
  document.getElementById('btn-audio-ctrl').addEventListener('click', toggleAudio);
  syncAudioButtons();

  // Realistic cardiac "lub-dub" scaled by live HR (65-162 bpm)
  function playHeartbeat(hr) {
    // Visual pulse on heart icon even if audio is muted
    hrHeartEl.classList.add('beat');
    setTimeout(() => hrHeartEl.classList.remove('beat'), 110);

    if (!heartbeatOn || !audioCtx || audioCtx.state !== 'running') return;
    const now = audioCtx.currentTime;
    const hrNorm = Math.max(0, Math.min(1, (hr - 80) / 80));
    const vol = 0.24 + hrNorm * 0.34; // Stronger thump on climbs!

    // "Lub" (S1)
    const o1 = audioCtx.createOscillator();
    const g1 = audioCtx.createGain();
    o1.type = 'sine';
    o1.frequency.setValueAtTime(64 + hrNorm * 10, now);
    o1.frequency.exponentialRampToValueAtTime(34, now + 0.11);
    g1.gain.setValueAtTime(0.001, now);
    g1.gain.linearRampToValueAtTime(vol, now + 0.015);
    g1.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    o1.connect(g1).connect(audioCtx.destination);
    o1.start(now); o1.stop(now + 0.15);

    // "Dub" (S2) ~140ms later
    const t2 = now + Math.max(0.11, 0.165 - hrNorm * 0.045);
    const o2 = audioCtx.createOscillator();
    const g2 = audioCtx.createGain();
    o2.type = 'sine';
    o2.frequency.setValueAtTime(82 + hrNorm * 12, t2);
    o2.frequency.exponentialRampToValueAtTime(42, t2 + 0.09);
    g2.gain.setValueAtTime(0.001, t2);
    g2.gain.linearRampToValueAtTime(vol * 0.72, t2 + 0.012);
    g2.gain.exponentialRampToValueAtTime(0.001, t2 + 0.11);
    o2.connect(g2).connect(audioCtx.destination);
    o2.start(t2); o2.stop(t2 + 0.12);
  }

  // Crisp ski pole plant in snow + carbon pole click + ski glide swish (stronger on fast uphills!)
  function playPolePlant(uphillIntensity, speedKmh, forcePlay = false) {
    if (forcePlay) ensureAudioCtx();
    if ((!audioEnabled && !forcePlay) || !audioCtx || audioCtx.state !== 'running' || !noiseBuf) return;
    const now = audioCtx.currentTime;
    const power = Math.min(1.0, 0.28 + uphillIntensity * 0.72);

    // 1. Crisp snow crunch from pole tip + basket ("tsik-krsh")
    const src = audioCtx.createBufferSource();
    src.buffer = noiseBuf;
    const bp = audioCtx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1600 + uphillIntensity * 1100, now);
    bp.Q.value = 1.6;
    const ng = audioCtx.createGain();
    ng.gain.setValueAtTime(0.001, now);
    ng.gain.linearRampToValueAtTime(0.16 * power, now + 0.012);
    ng.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
    src.connect(bp).connect(ng).connect(audioCtx.destination);
    src.start(now, Math.random() * 0.5, 0.15);

    // 2. Subtle carbon-pole "tok" tap when planting hard uphill
    if (uphillIntensity > 0.25) {
      const click = audioCtx.createOscillator();
      const cg = audioCtx.createGain();
      click.type = 'triangle';
      click.frequency.setValueAtTime(340 + uphillIntensity * 120, now);
      click.frequency.exponentialRampToValueAtTime(135, now + 0.045);
      cg.gain.setValueAtTime(0.001, now);
      cg.gain.linearRampToValueAtTime(0.09 * uphillIntensity, now + 0.004);
      cg.gain.exponentialRampToValueAtTime(0.001, now + 0.05);
      click.connect(cg).connect(audioCtx.destination);
      click.start(now); click.stop(now + 0.055);
    }

    // 3. Soft ski glide swish on snow ("shhh")
    const swish = audioCtx.createBufferSource();
    swish.buffer = noiseBuf;
    const hp = audioCtx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.setValueAtTime(1100, now);
    const sg = audioCtx.createGain();
    const glideVol = Math.min(0.08, 0.02 + (speedKmh / 25) * 0.055);
    sg.gain.setValueAtTime(0.001, now + 0.02);
    sg.gain.linearRampToValueAtTime(glideVol, now + 0.07);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
    swish.connect(hp).connect(sg).connect(audioCtx.destination);
    swish.start(now + 0.02, Math.random() * 0.4, 0.25);
  }

  // Realistic heavy winter skier breathing ("raskas hengitys" — frosty inhale + forceful exhale!)
  function playHeavyBreathing() {
    ensureAudioCtx();
    if (!audioCtx || audioCtx.state !== 'running' || !noiseBuf) return;
    const now = audioCtx.currentTime;

    // 1. Sharp deep inhale ("Hhhhhh")
    const inSrc = audioCtx.createBufferSource();
    inSrc.buffer = noiseBuf;
    const inBp = audioCtx.createBiquadFilter();
    inBp.type = 'bandpass';
    inBp.frequency.setValueAtTime(950, now);
    inBp.frequency.linearRampToValueAtTime(1450, now + 0.32);
    inBp.Q.value = 2.4;
    const inG = audioCtx.createGain();
    inG.gain.setValueAtTime(0.001, now);
    inG.gain.linearRampToValueAtTime(0.18, now + 0.14);
    inG.gain.exponentialRampToValueAtTime(0.001, now + 0.36);
    inSrc.connect(inBp).connect(inG).connect(audioCtx.destination);
    inSrc.start(now, 0, 0.38);

    // 2. Forceful exhausted frosty exhale ("Puhhhhhh!")
    const t2 = now + 0.42;
    const exSrc = audioCtx.createBufferSource();
    exSrc.buffer = noiseBuf;
    const exBp = audioCtx.createBiquadFilter();
    exBp.type = 'bandpass';
    exBp.frequency.setValueAtTime(720, t2);
    exBp.frequency.exponentialRampToValueAtTime(380, t2 + 0.55);
    exBp.Q.value = 1.8;
    const exG = audioCtx.createGain();
    exG.gain.setValueAtTime(0.001, t2);
    exG.gain.linearRampToValueAtTime(0.28, t2 + 0.07);
    exG.gain.exponentialRampToValueAtTime(0.001, t2 + 0.62);
    exSrc.connect(exBp).connect(exG).connect(audioCtx.destination);
    exSrc.start(t2, 0.2, 0.65);
  }

  // =========================================================
  // "HAVUJA, PERKELE!" SHOUT AT THE TOUGHEST CLIMB (162 bpm!)
  // =========================================================
  const havujaBanner = document.getElementById('havuja-banner');
  document.getElementById('havuja-sub').textContent =
    `Pahin nousu (${META.hardDistKm} km) • Syke ${META.hardHr} bpm • Nousu +${META.hardSlopePct}%`;
  let havujaTriggered = false;
  let havujaTimer = null;

  function triggerHavujaShout(forceAudio = false) {
    havujaTriggered = true;
    havujaBanner.classList.add('show');
    if (havujaTimer) clearTimeout(havujaTimer);
    havujaTimer = setTimeout(() => havujaBanner.classList.remove('show'), 3600);

    // Spoken Finnish shout via Web Speech API + dramatic stadium swell ONLY on explicit H keypress
    if (forceAudio) {
      ensureAudioCtx();
      if ('speechSynthesis' in window) {
        try {
          window.speechSynthesis.cancel();
          const u = new SpeechSynthesisUtterance('Havuja, perkele!');
          u.lang = 'fi-FI';
          u.rate = 1.05;
          u.pitch = 0.78;
          u.volume = 1.0;
          const fiVoice = window.speechSynthesis.getVoices().find(v => v.lang && v.lang.toLowerCase().startsWith('fi'));
          if (fiVoice) u.voice = fiVoice;
          window.speechSynthesis.speak(u);
        } catch (_) {}
      }
      // Dramatic low-end ski-stadium accent thump
      if (audioCtx && audioCtx.state === 'running' && noiseBuf) {
        const now = audioCtx.currentTime;
        const src = audioCtx.createBufferSource();
        src.buffer = noiseBuf;
        const bp = audioCtx.createBiquadFilter();
        bp.type = 'bandpass'; bp.frequency.value = 650; bp.Q.value = 0.9;
        const g = audioCtx.createGain();
        g.gain.setValueAtTime(0.001, now);
        g.gain.linearRampToValueAtTime(0.14, now + 0.18);
        g.gain.exponentialRampToValueAtTime(0.001, now + 1.4);
        src.connect(bp).connect(g).connect(audioCtx.destination);
        src.start(now, 0, 1.5);
      }
    }
  }

  // =========================================================
  // AUTO-PHOTO PAUSE SHOWCASE DURING PLAYBACK
  // =========================================================
  let autoPhotoPause = true;
  const PHOTO_PAUSE_DUR = 3.8; // seconds per photo pause
  let photoPauseRemaining = 0;
  let currentPausePhotoIdx = -1;
  const shownPhotoIds = new Set();

  const apCard = document.getElementById('auto-photo-card');
  const apImg = document.getElementById('ap-img');
  const apBadge = document.getElementById('ap-badge');
  const apInfo = document.getElementById('ap-info');
  const apProgBar = document.getElementById('ap-prog-bar');

  function startPhotoPause(idx) {
    const ph = PHOTOS[idx];
    if (!ph) return;
    currentPausePhotoIdx = idx;
    photoPauseRemaining = PHOTO_PAUSE_DUR;
    shownPhotoIds.add(idx);
    apImg.src = ph.full;
    apBadge.textContent = `📷 Kuva ${idx + 1} / ${PHOTOS.length} • Klo ${ph.timeStr}`;
    apInfo.innerHTML = `<b>${ph.distKm.toFixed(2)} km</b> • ${ph.ele.toFixed(1)} m (N2000)<small>Syke ${ph.hr} bpm • Vauhti ${ph.speed.toFixed(1)} km/h</small>`;
    apProgBar.style.width = '100%';
    apCard.classList.add('show');
  }

  function endPhotoPause() {
    photoPauseRemaining = 0;
    currentPausePhotoIdx = -1;
    apCard.classList.remove('show');
  }

  document.getElementById('ap-resume').addEventListener('click', endPhotoPause);
  document.getElementById('ap-open-lb').addEventListener('click', () => {
    const idx = currentPausePhotoIdx >= 0 ? currentPausePhotoIdx : 0;
    endPhotoPause();
    openLightbox(idx);
  });
  document.getElementById('btn-autopause').addEventListener('click', function() {
    autoPhotoPause = !autoPhotoPause;
    this.classList.toggle('active', autoPhotoPause);
    if (!autoPhotoPause) endPhotoPause();
  });

  // =========================================================
  // BIOMECHANICAL SKIING AVATAR ANIMATION (Mika Myllylä style)
  // =========================================================
  let stridePhase = 0;
  let lastStrideHalf = 0;

  function animateSkierAvatar(dt, moving, spd, slope, elapsedNow) {
    if (!moving || spd < 1.2) {
      // Classic exhausted hands-on-knees catching-breath pose ("polviin nojailu") at stopping spots!
      const heave = Math.sin((elapsedNow || 0) * 3.8); // heavy breathing chest heave
      hips.position.y += (0.80 - hips.position.y) * 7 * dt;
      hips.position.z += (-0.08 - hips.position.z) * 7 * dt;
      torsoPivot.rotation.x += (0.94 + heave * 0.045 - torsoPivot.rotation.x) * 7 * dt;
      headGroup.rotation.x += (-0.35 + heave * 0.04 - headGroup.rotation.x) * 7 * dt;
      leftLeg.hip.rotation.x += (-0.38 - leftLeg.hip.rotation.x) * 7 * dt;
      rightLeg.hip.rotation.x += (-0.38 - rightLeg.hip.rotation.x) * 7 * dt;
      leftLeg.knee.rotation.x += (0.62 - leftLeg.knee.rotation.x) * 7 * dt;
      rightLeg.knee.rotation.x += (0.62 - rightLeg.knee.rotation.x) * 7 * dt;
      leftLeg.ankle.rotation.x += (-0.24 - leftLeg.ankle.rotation.x) * 7 * dt;
      rightLeg.ankle.rotation.x += (-0.24 - rightLeg.ankle.rotation.x) * 7 * dt;
      leftLeg.ankle.rotation.y += (0 - leftLeg.ankle.rotation.y) * 8 * dt;
      rightLeg.ankle.rotation.y += (0 - rightLeg.ankle.rotation.y) * 8 * dt;
      // Hands resting firmly on bent knees, poles dangling loosely
      leftArm.shoulder.rotation.x += (-0.78 - leftArm.shoulder.rotation.x) * 7 * dt;
      rightArm.shoulder.rotation.x += (-0.78 - rightArm.shoulder.rotation.x) * 7 * dt;
      leftArm.elbow.rotation.x += (-0.18 - leftArm.elbow.rotation.x) * 7 * dt;
      rightArm.elbow.rotation.x += (-0.18 - rightArm.elbow.rotation.x) * 7 * dt;
      leftArm.polePivot.rotation.x += (0.12 - leftArm.polePivot.rotation.x) * 7 * dt;
      rightArm.polePivot.rotation.x += (0.12 - rightArm.polePivot.rotation.x) * 7 * dt;
      return;
    }

    // Authentic Nordic downhill aerodynamic tuck ("syöksylaskuasento / munamalli")!
    if (slope < -0.020 && spd > 12.0) {
      // Drop hips low and back, deep knee bend, torso nearly horizontal, head looking forward!
      hips.position.y += (0.62 - hips.position.y) * 7 * dt;
      hips.position.z += (-0.16 - hips.position.z) * 7 * dt;
      torsoPivot.rotation.x += (1.38 - torsoPivot.rotation.x) * 7 * dt;
      headGroup.rotation.x += (-0.98 - headGroup.rotation.x) * 7 * dt;
      leftLeg.hip.rotation.x += (-0.98 - leftLeg.hip.rotation.x) * 7 * dt;
      rightLeg.hip.rotation.x += (-0.98 - rightLeg.hip.rotation.x) * 7 * dt;
      leftLeg.knee.rotation.x += (1.55 - leftLeg.knee.rotation.x) * 7 * dt;
      rightLeg.knee.rotation.x += (1.55 - rightLeg.knee.rotation.x) * 7 * dt;
      leftLeg.ankle.rotation.x += (-0.57 - leftLeg.ankle.rotation.x) * 7 * dt;
      rightLeg.ankle.rotation.x += (-0.57 - rightLeg.ankle.rotation.x) * 7 * dt;
      leftLeg.ankle.rotation.y += (0 - leftLeg.ankle.rotation.y) * 8 * dt;
      rightLeg.ankle.rotation.y += (0 - rightLeg.ankle.rotation.y) * 8 * dt;
      // Elbows tucked tight to knees, hands forward near chest, poles tucked straight back horizontally under arms!
      leftArm.shoulder.rotation.x += (-1.25 - leftArm.shoulder.rotation.x) * 7 * dt;
      rightArm.shoulder.rotation.x += (-1.25 - rightArm.shoulder.rotation.x) * 7 * dt;
      leftArm.elbow.rotation.x += (-1.35 - leftArm.elbow.rotation.x) * 7 * dt;
      rightArm.elbow.rotation.x += (-1.35 - rightArm.elbow.rotation.x) * 7 * dt;
      leftArm.polePivot.rotation.x += (2.82 - leftArm.polePivot.rotation.x) * 7 * dt;
      rightArm.polePivot.rotation.x += (2.82 - rightArm.polePivot.rotation.x) * 7 * dt;
      return;
    }

    // Reset tuck offsets smoothly when striding
    hips.position.z += (0 - hips.position.z) * 8 * dt;
    headGroup.rotation.x += (0 - headGroup.rotation.x) * 8 * dt;

    // Classic diagonal stride ("vuorohiihto") — vigorous & faster when climbing hard!
    const uphillEffort = Math.max(0, Math.min(1, (slope - 0.005) / 0.065));
    const tempo = 4.6 + Math.min(5.5, spd * 0.24) + uphillEffort * 3.8;
    stridePhase += dt * tempo;
    const s = Math.sin(stridePhase);
    const c = Math.cos(stridePhase);

    // Uphill herringbone ("haarakäynti") sound effect on steep climbs (> +3.5%) when enabled!
    const curHalf = Math.floor(stridePhase / Math.PI);
    if (curHalf !== lastStrideHalf) {
      lastStrideHalf = curHalf;
      if (herringSoundOn && slope > 0.035) {
        playPolePlant(Math.max(0.55, uphillEffort), spd, true);
      }
    }

    const lean = 0.28 + uphillEffort * 0.34;
    torsoPivot.rotation.x += (lean - torsoPivot.rotation.x) * 10 * dt;
    hips.position.y = 0.89 + Math.abs(c) * 0.05;

    // Legs: opposite swing + knee bend on kick
    const legAmp = 0.56 + uphillEffort * 0.24;
    leftLeg.hip.rotation.x = s * legAmp;
    rightLeg.hip.rotation.x = -s * legAmp;
    leftLeg.knee.rotation.x = Math.max(0.08, -s * 0.55 + 0.25);
    rightLeg.knee.rotation.x = Math.max(0.08, s * 0.55 + 0.25);
    // Keep skis roughly parallel to snow — and splay ski TIPS OUTWARD in true V-angle ("haarakäynti")!
    // Facing +Z: leftLeg is at -X (turns outward with -Y rot), rightLeg is at +X (turns outward with +Y rot)
    leftLeg.ankle.rotation.x = -(leftLeg.hip.rotation.x + leftLeg.knee.rotation.x) * 0.72;
    rightLeg.ankle.rotation.x = -(rightLeg.hip.rotation.x + rightLeg.knee.rotation.x) * 0.72;
    const targetV = (slope > 0.045) ? 0.42 : 0.0;
    leftLeg.ankle.rotation.y += (-targetV - leftLeg.ankle.rotation.y) * 8 * dt;
    rightLeg.ankle.rotation.y += (targetV - rightLeg.ankle.rotation.y) * 8 * dt;

    // Arms: opposite to legs (classic diagonal stride!)
    const armAmp = 0.82 + uphillEffort * 0.32;
    leftArm.shoulder.rotation.x = -s * armAmp - 0.15;
    rightArm.shoulder.rotation.x = s * armAmp - 0.15;
    leftArm.elbow.rotation.x = -0.35 - Math.max(0, s) * 0.45;
    rightArm.elbow.rotation.x = -0.35 - Math.max(0, -s) * 0.45;
    // Angle poles dynamically for powerful backward push
    leftArm.polePivot.rotation.x = 0.55 + s * 0.55;
    rightArm.polePivot.rotation.x = 0.55 - s * 0.55;
  }

  // =========================================================
  // UI EVENTS
  // =========================================================
  const playBtn = document.getElementById('play-btn');
  function syncPlayBtn() { playBtn.textContent = isPlaying ? '⏸' : '▶'; }
  syncPlayBtn();

  playBtn.addEventListener('click', () => {
    if (playTime >= TOTAL_TIME - 1) playTime = 0;
    isPlaying = !isPlaying; syncPlayBtn();
  });
  document.getElementById('reset-btn').addEventListener('click', () => {
    playTime = 0;
    endPhotoPause();
    shownPhotoIds.clear();
    havujaTriggered = false;
    havujaBanner.classList.remove('show');
    updateTelemetryAndSkier();
  });
  const speedBtn = document.getElementById('speed-btn');
  speedBtn.addEventListener('click', () => {
    speedStepIdx = (speedStepIdx + 1) % speedSteps.length;
    speedBtn.textContent = speedSteps[speedStepIdx] + '×';
  });

  window.addEventListener('keydown', e => {
    if (lbEl.classList.contains('open')) {
      if (e.code === 'Escape') closeLightbox();
      else if (e.code === 'ArrowLeft') showLightboxPhoto(activePhotoIdx - 1);
      else if (e.code === 'ArrowRight') showLightboxPhoto(activePhotoIdx + 1);
      return;
    }
    if (e.code === 'Space') {
      e.preventDefault();
      if (playTime >= TOTAL_TIME - 1) playTime = 0;
      isPlaying = !isPlaying; syncPlayBtn();
    } else if (e.code === 'KeyS') {
      // S = Sauvojen ääni (energetic uphill pole plant + snow push)
      playPolePlant(0.95, Math.max(12, curSample.spd), true);
    } else if (e.code === 'KeyH') {
      // H = "Havuja, perkele!" -huuto
      triggerHavujaShout(true);
    } else if (e.code === 'KeyD') {
      // D = Raskas hengitys
      playHeavyBreathing();
    } else if (e.code === 'KeyF') {
      // F = Sydämen syke toggle
      toggleAudio();
    }
  });

  document.querySelectorAll('[data-cam]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-cam]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      cameraMode = btn.dataset.cam;
      controls.enabled = (cameraMode === 'orbit');
      avatar.visible = (cameraMode !== 'fpv');
      fAvatar.visible = (cameraMode !== 'fpv');
      if (cameraMode === 'orbit') controls.target.set(curSample.x, curSample.y + 12, curSample.z);
    });
  });

  document.querySelectorAll('[data-color]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-color]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      colorMode = btn.dataset.color;
      updateLegend(); buildRouteMeshes(); updateTelemetryAndSkier();
    });
  });

  document.querySelectorAll('[data-mood]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-mood]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      applyMood(btn.dataset.mood);
    });
  });

  document.querySelectorAll('[data-surface]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-surface]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      surfaceMode = btn.dataset.surface;
      terrainMesh.material = (surfaceMode === 'cir') ? cirTerrainMat : snowTerrainMat;
    });
  });

  const exagSlider = document.getElementById('exag-slider');
  exagSlider.addEventListener('input', () => {
    verticalExag = parseFloat(exagSlider.value);
    document.getElementById('exag-val').textContent = verticalExag.toFixed(1) + '×';
    for (let i = 0; i < vCount; i++) posAttr.setY(i, eleToY(terrainBaseEles[i]));
    posAttr.needsUpdate = true;
    computeTerrainHillshade();
    if (vaaraGeo && vaaraBaseEles) {
      const vp = vaaraGeo.attributes.position;
      for (let i = 0; i < vp.count; i++) vp.setY(i, eleToY(vaaraBaseEles[i]) - 1.4);
      vp.needsUpdate = true;
      computeVaaraHillshade();
      rebuildPistesAndLifts();
      updateMasts();
    }
    updateTreeTransforms();
    updateBuildingPositions();
    buildRoads();
    buildRouteMeshes();
    updateKmSigns();
    updateCrowdPositions();
    updateTrailLamps();
    updatePinPositions();
    updateTelemetryAndSkier();
  });

  document.getElementById('btn-photos').addEventListener('click', function() {
    showPhotos = !showPhotos;
    this.classList.toggle('active', showPhotos);
    updatePinPositions();
  });
  document.getElementById('btn-trees').addEventListener('click', function() {
    showTrees = !showTrees;
    this.classList.toggle('active', showTrees);
    treeGroup.visible = showTrees;
  });
  document.getElementById('btn-map').addEventListener('click', function() {
    showMap = !showMap;
    this.classList.toggle('active', showMap);
    mmBox.classList.toggle('hidden', !showMap);
    if (showMap) drawMinimap();
  });
  document.getElementById('btn-herring-sfx').addEventListener('click', function() {
    herringSoundOn = !herringSoundOn;
    this.classList.toggle('active', herringSoundOn);
    if (herringSoundOn) ensureAudioCtx();
  });
  document.getElementById('btn-snow').addEventListener('click', function() {
    showSnow = !showSnow;
    this.classList.toggle('active', showSnow);
    snowPoints.visible = showSnow;
  });
  document.getElementById('btn-pins').addEventListener('click', function() {
    showPins = !showPins;
    this.classList.toggle('active', showPins);
    updatePinPositions();
  });

  const ctrlPanel = document.getElementById('controls');
  const toggleBtn = document.getElementById('toggle-controls');
  document.getElementById('hide-controls').addEventListener('click', () => {
    ctrlPanel.classList.add('collapsed'); toggleBtn.style.display = 'flex';
  });
  toggleBtn.addEventListener('click', () => {
    ctrlPanel.classList.remove('collapsed'); toggleBtn.style.display = 'none';
  });

  // Auto-collapse settings panel on phones / small screens so 3D view is wide open!
  if (window.innerWidth <= 820 || window.innerHeight <= 520) {
    ctrlPanel.classList.add('collapsed');
    toggleBtn.style.display = 'flex';
  }

  // Touch-friendly SFX buttons in settings drawer (mirrors S, H, D keys)
  document.getElementById('btn-sfx-s').addEventListener('click', () => {
    playPolePlant(0.95, Math.max(12, curSample.spd), true);
  });
  document.getElementById('btn-sfx-h').addEventListener('click', () => {
    triggerHavujaShout(true);
  });
  document.getElementById('btn-sfx-d').addEventListener('click', () => {
    playHeavyBreathing();
  });

  // =========================================================
  // ANIMATION LOOP
  // =========================================================
  const clock = new THREE.Clock();
  const projVec = new THREE.Vector3();
  const desiredCamPos = new THREE.Vector3();
  const desiredLookAt = new THREE.Vector3();
  let overviewAngle = 0.55;

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.1);
    const elapsedTotal = clock.elapsedTime;

    // Handle auto-photo pause countdown
    const inPhotoPause = photoPauseRemaining > 0;
    if (inPhotoPause) {
      photoPauseRemaining -= dt;
      const pct = Math.max(0, (photoPauseRemaining / PHOTO_PAUSE_DUR) * 100);
      apProgBar.style.width = pct.toFixed(1) + '%';
      if (photoPauseRemaining <= 0) endPhotoPause();
    } else if (isPlaying && !scrubbing) {
      const prevTime = playTime;
      playTime += dt * speedSteps[speedStepIdx];
      if (playTime >= TOTAL_TIME) {
        playTime = TOTAL_TIME; isPlaying = false; syncPlayBtn();
      }
      // Trigger "Havuja, perkele!" at the toughest climb (max HR + steepest slope!)
      if (!havujaTriggered && META.hardTimeSec >= prevTime && META.hardTimeSec <= playTime) {
        triggerHavujaShout();
      }
      // Check if skier passed any photo location -> pause briefly and showcase it!
      if (autoPhotoPause && !lbEl.classList.contains('open')) {
        for (let i = 0; i < PHOTOS.length; i++) {
          if (!shownPhotoIds.has(i) && PHOTOS[i].elapsedSec >= prevTime && PHOTOS[i].elapsedSec <= playTime) {
            playTime = PHOTOS[i].elapsedSec;
            updateTelemetryAndSkier();
            startPhotoPause(i);
            break;
          }
        }
      }
      updateTelemetryAndSkier();
    }

    // Live HR heartbeat synthesizer (synced to exact real Garmin BPM!)
    const hrVal = Math.max(45, Math.min(200, curSample.hr || 100));
    hbTimer += dt;
    const beatInterval = 60.0 / hrVal;
    if (hbTimer >= beatInterval) {
      hbTimer -= beatInterval;
      if (isPlaying || inPhotoPause) playHeartbeat(hrVal);
    }

    // Animate Mika Myllylä 3D skiing avatar + effortless female national-team skier behind him!
    const isActivelySkiing = isPlaying && !scrubbing && !inPhotoPause;
    animateSkierAvatar(dt, isActivelySkiing, curSample.spd, curSample.slope, elapsedTotal);

    // Animate female skier: overtakes effortlessly on uphills, tucks on downhills while Mika overtakes back!
    if (isActivelySkiing) {
      let targetRel = -4.2; // cruising right behind on flats
      if (curSample.slope > 0.018) targetRel = 7.0;        // effortlessly skis PAST Mika on uphills!
      else if (curSample.slope < -0.015) targetRel = -7.0; // Mika zooms back PAST her on downhills!
      fRelOffsetM += (targetRel - fRelOffsetM) * Math.min(1, 0.85 * dt);
    }

    if (!isActivelySkiing || curSample.spd < 1.2) {
      // Standing upright, totally fresh & relaxed while Mika leans on his knees!
      fHips.position.y += (0.90 - fHips.position.y) * 7 * dt;
      fHips.position.z += (0 - fHips.position.z) * 7 * dt;
      fTorso.rotation.x += (0.06 - fTorso.rotation.x) * 7 * dt;
      fHead.rotation.x += (0 - fHead.rotation.x) * 7 * dt;
      fLeftLeg.hip.rotation.x *= 0.86; fRightLeg.hip.rotation.x *= 0.86;
      fLeftLeg.knee.rotation.x *= 0.86; fRightLeg.knee.rotation.x *= 0.86;
      fLeftLeg.ankle.rotation.x *= 0.86; fRightLeg.ankle.rotation.x *= 0.86;
      fLeftArm.shoulder.rotation.x *= 0.86; fRightArm.shoulder.rotation.x *= 0.86;
      fLeftArm.elbow.rotation.x += (-0.42 - fLeftArm.elbow.rotation.x) * 7 * dt;
      fRightArm.elbow.rotation.x += (-0.42 - fRightArm.elbow.rotation.x) * 7 * dt;
      fLeftArm.polePivot.rotation.x += (0.42 - fLeftArm.polePivot.rotation.x) * 7 * dt;
      fRightArm.polePivot.rotation.x += (0.42 - fRightArm.polePivot.rotation.x) * 7 * dt;
    } else if (curSample.slope < -0.020 && curSample.spd > 12.0) {
      // Downhill aerodynamic tuck ("syöksylaskuasento") — yet Mika still passes her on downhills!
      fHips.position.y += (0.62 - fHips.position.y) * 7 * dt;
      fHips.position.z += (-0.15 - fHips.position.z) * 7 * dt;
      fTorso.rotation.x += (1.35 - fTorso.rotation.x) * 7 * dt;
      fHead.rotation.x += (-0.95 - fHead.rotation.x) * 7 * dt;
      fLeftLeg.hip.rotation.x += (-0.95 - fLeftLeg.hip.rotation.x) * 7 * dt;
      fRightLeg.hip.rotation.x += (-0.95 - fRightLeg.hip.rotation.x) * 7 * dt;
      fLeftLeg.knee.rotation.x += (1.50 - fLeftLeg.knee.rotation.x) * 7 * dt;
      fRightLeg.knee.rotation.x += (1.50 - fRightLeg.knee.rotation.x) * 7 * dt;
      fLeftLeg.ankle.rotation.x += (-0.55 - fLeftLeg.ankle.rotation.x) * 7 * dt;
      fRightLeg.ankle.rotation.x += (-0.55 - fRightLeg.ankle.rotation.x) * 7 * dt;
      fLeftArm.shoulder.rotation.x += (-1.22 - fLeftArm.shoulder.rotation.x) * 7 * dt;
      fRightArm.shoulder.rotation.x += (-1.22 - fRightArm.shoulder.rotation.x) * 7 * dt;
      fLeftArm.elbow.rotation.x += (-1.32 - fLeftArm.elbow.rotation.x) * 7 * dt;
      fRightArm.elbow.rotation.x += (-1.32 - fRightArm.elbow.rotation.x) * 7 * dt;
      fLeftArm.polePivot.rotation.x += (2.80 - fLeftArm.polePivot.rotation.x) * 7 * dt;
      fRightArm.polePivot.rotation.x += (2.80 - fRightArm.polePivot.rotation.x) * 7 * dt;
    } else {
      // Smooth, light, effortless classic glide (even breezier when passing uphill!)
      fHips.position.z += (0 - fHips.position.z) * 8 * dt;
      fHead.rotation.x += (0 - fHead.rotation.x) * 8 * dt;
      fStridePhase += dt * (4.4 + Math.min(3.5, curSample.spd * 0.16) + (curSample.slope > 0.018 ? 1.8 : 0));
      const fs = Math.sin(fStridePhase), fc = Math.cos(fStridePhase);
      fTorso.rotation.x += (0.20 - fTorso.rotation.x) * 8 * dt;
      fHips.position.y = 0.89 + Math.abs(fc) * 0.035;
      fLeftLeg.hip.rotation.x = fs * 0.44; fRightLeg.hip.rotation.x = -fs * 0.44;
      fLeftLeg.knee.rotation.x = Math.max(0.06, -fs * 0.36 + 0.16);
      fRightLeg.knee.rotation.x = Math.max(0.06, fs * 0.36 + 0.16);
      fLeftLeg.ankle.rotation.x = -(fLeftLeg.hip.rotation.x + fLeftLeg.knee.rotation.x) * 0.72;
      fRightLeg.ankle.rotation.x = -(fRightLeg.hip.rotation.x + fRightLeg.knee.rotation.x) * 0.72;
      fLeftArm.shoulder.rotation.x = -fs * 0.65 - 0.12;
      fRightArm.shoulder.rotation.x = fs * 0.65 - 0.12;
      fLeftArm.elbow.rotation.x = -0.32 - Math.max(0, fs) * 0.32;
      fRightArm.elbow.rotation.x = -0.32 - Math.max(0, -fs) * 0.32;
      fLeftArm.polePivot.rotation.x = 0.48 + fs * 0.42;
      fRightArm.polePivot.rotation.x = 0.48 - fs * 0.42;
    }
    if (mood === 'aurora') updateDynamicNightLights();

    // Animate cheering crowd (extra enthusiastic wave & hop when Mika skis close by!)
    for (let i = 0; i < spectators.length; i++) {
      const sp = spectators[i];
      const dx = sp.x - curSample.x, dz = sp.z - curSample.z;
      const near = (dx * dx + dz * dz) < 55 * 55;
      const t = elapsedTotal * (near ? sp.speed * 1.45 : sp.speed * 0.55) + sp.phase;
      const wave = Math.sin(t);
      sp.armL.rotation.z = 0.25 + Math.abs(wave) * (near ? 0.55 : 0.2);
      sp.armR.rotation.z = -0.25 - Math.abs(Math.cos(t)) * (near ? 0.65 : 0.22);
      if (sp.flag) sp.flag.rotation.z = Math.sin(t * 1.6) * (near ? 0.45 : 0.18);
      sp.g.position.y = eleToY(sp.ele) + 0.15 + (near ? Math.max(0, Math.sin(t * 2)) * 0.35 : 0);
    }

    const pulse = 1.0 + 0.16 * Math.sin(elapsedTotal * 4.5);
    skierRing.scale.set(pulse, pulse, 1);

    // Gently spin golden photo beacons
    for (let i = 0; i < photoPins.length; i++) {
      photoPins[i].beacon.rotation.y = elapsedTotal * 1.4 + i;
    }

    // Aviation warning lights: steady bright red in daytime; bright flashing + rotating searchlight beam at night!
    const isNight = (mood === 'aurora');
    for (let i = 0; i < mastBeacons.length; i++) {
      const mb = mastBeacons[i];
      if (mb.isBeam) {
        mb.rig.rotation.y = elapsedTotal * 1.15;
        mb.mat.opacity = isNight ? (0.20 + 0.06 * Math.sin(elapsedTotal * 4.0)) : 0.0;
        continue;
      }
      if (isNight) {
        // Sharp night aviation strobe flash!
        const pulse = Math.pow(0.5 + 0.5 * Math.sin(elapsedTotal * 3.8 + mb.phase), 3);
        mb.mesh.visible = true;
        mb.mat.color.setRGB(1.0, 0.12 + pulse * 0.25, 0.08);
        mb.haloMat.opacity = 0.12 + pulse * 0.65;
        const sc = 0.85 + pulse * 0.55;
        mb.halo.scale.setScalar(sc);
      } else {
        // Daytime: clearly visible steady red warning lights!
        mb.mesh.visible = true;
        mb.mat.color.setHex(0xff1a1a);
        mb.haloMat.opacity = 0.28;
        mb.halo.scale.setScalar(1.0);
      }
    }

    if (mood === 'aurora') auroraUniforms.time.value = elapsedTotal;

    if (showSnow) {
      const spAttr = snowGeo.attributes.position;
      for (let i = 0; i < SNOW_COUNT; i++) {
        let y = spAttr.getY(i) - snowVel[i] * dt;
        let x = spAttr.getX(i) + Math.sin(elapsedTotal * 0.7 + i) * 5.0 * dt;
        if (y < -8) { y = 440; x = (Math.random() - 0.5) * 2000; }
        spAttr.setY(i, y); spAttr.setX(i, x);
      }
      spAttr.needsUpdate = true;
    }

    if (cameraMode === 'orbit') {
      controls.update();
    } else if (cameraMode === 'chase') {
      desiredCamPos.set(
        curSample.x - Math.sin(smoothHeading) * 28,
        curSample.y + 11,
        curSample.z - Math.cos(smoothHeading) * 28
      );
      desiredLookAt.set(
        curSample.x + Math.sin(smoothHeading) * 18,
        curSample.y + 3.5,
        curSample.z + Math.cos(smoothHeading) * 18
      );
      camera.position.lerp(desiredCamPos, 1 - Math.exp(-3.5 * dt));
      controls.target.lerp(desiredLookAt, 1 - Math.exp(-5.0 * dt));
      camera.lookAt(controls.target);
    } else if (cameraMode === 'fpv') {
      desiredCamPos.set(
        curSample.x - Math.sin(smoothHeading) * 5,
        curSample.y + 6.5,
        curSample.z - Math.cos(smoothHeading) * 5
      );
      desiredLookAt.set(
        curSample.x + Math.sin(smoothHeading) * 70,
        curSample.y + 5.5,
        curSample.z + Math.cos(smoothHeading) * 70
      );
      camera.position.lerp(desiredCamPos, 1 - Math.exp(-6.0 * dt));
      controls.target.lerp(desiredLookAt, 1 - Math.exp(-6.0 * dt));
      camera.lookAt(controls.target);
    } else if (cameraMode === 'overview') {
      overviewAngle += dt * 0.14;
      const rad = 840;
      desiredCamPos.set(
        Math.cos(overviewAngle) * rad,
        340 + Math.sin(overviewAngle * 0.5) * 55,
        Math.sin(overviewAngle) * rad * 0.75
      );
      camera.position.lerp(desiredCamPos, 1 - Math.exp(-2.5 * dt));
      controls.target.lerp(new THREE.Vector3(0, 22, 0), 1 - Math.exp(-2.5 * dt));
      camera.lookAt(controls.target);
    }

    renderer.render(scene, camera);

    const w = window.innerWidth, h = window.innerHeight;
    if (showPins) {
      for (let i = 0; i < pinMeshes.length; i++) {
        const pm = pinMeshes[i];
        projVec.copy(pm.group.position);
        projVec.y += 28;
        projVec.project(camera);
        if (projVec.z > 1) {
          pm.el.style.display = 'none';
        } else {
          pm.el.style.display = 'block';
          pm.el.style.left = (projVec.x * 0.5 + 0.5) * w + 'px';
          pm.el.style.top = (-projVec.y * 0.5 + 0.5) * h + 'px';
        }
      }
    }

    if (showPhotos) {
      for (let i = 0; i < photoPins.length; i++) {
        const pp = photoPins[i];
        projVec.copy(pp.group.position);
        projVec.y += 9.2;
        projVec.project(camera);
        if (projVec.z > 1) {
          pp.el.style.display = 'none';
        } else {
          pp.el.style.display = 'flex';
          const sx = (projVec.x * 0.5 + 0.5) * w + pp.ph.fanX;
          const sy = (-projVec.y * 0.5 + 0.5) * h + pp.ph.fanY;
          pp.el.style.left = sx + 'px';
          pp.el.style.top = sy + 'px';
        }
      }
    }
  }
  animate();

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    drawProfile(playTime / TOTAL_TIME);
  });
})();
</script>
</body>
</html>
"""


def main():
    gis = json.loads(GIS_JSON.read_text(encoding="utf-8"))
    buildings = json.loads(BUILDINGS_JSON.read_text(encoding="utf-8")) if BUILDINGS_JSON.exists() else []
    roads = json.loads(ROADS_JSON.read_text(encoding="utf-8")) if ROADS_JSON.exists() else []
    slopes = json.loads(SLOPES_JSON.read_text(encoding="utf-8")) if SLOPES_JSON.exists() else None
    meta, points, raw_pts = parse_gpx_with_gis(GPX_PATH, gis)
    photos = process_trip_photos(PHOTOS_DIR, raw_pts, points)
    atlas_uri = encode_tree_atlas_webp(TREE_ATLAS)
    cir_uri = encode_cir_jpeg(CIR_PREVIEW)
    osm_uri = encode_cir_jpeg(OSM_MAP_JPG) if OSM_MAP_JPG.exists() else ""

    html = HTML_TEMPLATE
    html = html.replace("__TRACK_META__", json.dumps(meta, ensure_ascii=False))
    html = html.replace("__TRACK_POINTS__", json.dumps(points, separators=(",", ":")))
    html = html.replace("__DEM_DATA__", json.dumps(gis["dem"], separators=(",", ":")))
    html = html.replace("__TREE_DATA__", json.dumps(gis["trees"], separators=(",", ":")))
    html = html.replace("__BUILDING_DATA__", json.dumps(buildings, separators=(",", ":")))
    html = html.replace("__ROAD_DATA__", json.dumps(roads, separators=(",", ":")))
    html = html.replace("__SLOPES_DATA__", json.dumps(slopes, separators=(",", ":")))
    html = html.replace("__PHOTO_DATA__", json.dumps(photos, separators=(",", ":")))
    html = html.replace("__TREE_ATLAS_URI__", atlas_uri)
    html = html.replace("__CIR_TEX_URI__", cir_uri)
    html = html.replace("__OSM_MAP_URI__", osm_uri)

    OUT_PATH.write_text(html, encoding="utf-8")
    print(f"Generated {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) with {len(buildings)} buildings, {len(roads)} roads, {len(photos)} photos!")


if __name__ == "__main__":
    main()
