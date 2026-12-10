"""Build docs/offices.json: the forecast-office outlines behind the viewer's "Change Sector" map.

The file only changes when the NWS changes the office boundaries (a new w_*.zip), so it is built by hand:

    npm install -g mapshaper          # keeps shared borders shared while it simplifies
    pip install shapely
    python make_office_map.py > docs/offices.json
    python make_office_map.py https://www.weather.gov/source/gis/Shapefiles/WSOM/w_<new>.zip > docs/offices.json

Output: {"w", "h", "offices": [{"c": code, "n": city, "s": state, "r": region (WR CR SR ER),
"x", "y": label point, "d": SVG path}]}, drawn in a Lambert projection w map units wide.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from shapely.geometry import Polygon, shape

SRC = "https://www.weather.gov/source/gis/Shapefiles/WSOM/w_18mr25.zip"
PROJ = "+proj=lcc +lat_1=33 +lat_2=45 +lat_0=39 +lon_0=-96 +datum=WGS84"
WIDTH = 2000            # map units across the lower 48
SIMPLIFY_M = 4000       # outline detail, meters
MIN_PART = 6            # islands smaller than this (square map units) are left out; an office's largest piece never is

# shorter names where the NWS city name is long (the rest come from the file as they are)
CITY = {
    "LOX": "Los Angeles", "DTX": "Detroit", "EAX": "Kansas City", "MKX": "Milwaukee", "MPX": "Twin Cities",
    "OAX": "Omaha", "EPZ": "El Paso", "TBW": "Tampa Bay", "HGX": "Houston", "MAF": "Midland",
    "LWX": "Baltimore/Washington", "MHX": "Newport", "GSP": "Greenville", "BOU": "Denver/Boulder",
    "BOX": "Boston/Norton", "OKX": "New York/Upton", "DVN": "Quad Cities", "IWX": "Northern Indiana",
    "LSX": "St. Louis",
}
STATE = {"EPZ": "TX", "LWX": "DC", "DVN": "IA/IL"}


def num(v):
    return str(v)


def ring_path(coords, to_px):
    pts = []
    for x, y in coords:
        p = to_px(x, y)
        if not pts or p != pts[-1]:
            pts.append(p)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3:
        return ""
    out = [f"M{pts[0][0]} {pts[0][1]}l"]
    toks = []
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        toks += [num(bx - ax), num(by - ay)]
    return out[0] + " ".join(toks).replace(" -", "-") + "z"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    tmp = tempfile.mkdtemp()
    try:
        z = os.path.join(tmp, "w.zip")
        if src.startswith("http"):
            urllib.request.urlretrieve(src, z)
        else:
            shutil.copy(src, z)
        zipfile.ZipFile(z).extractall(tmp)
        shp = next(os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".shp"))
        gj = os.path.join(tmp, "offices.json")
        subprocess.run(["mapshaper", shp,
                        "-filter", '["WR","CR","SR","ER"].indexOf(REGION) > -1 && WFO != "SJU"',
                        "-proj", PROJ,
                        "-simplify", f"interval={SIMPLIFY_M}", "keep-shapes",
                        "-dissolve", "WFO", "copy-fields=REGION,CITY,ST",
                        "-o", "format=geojson", gj], check=True)
        feats = json.load(open(gj))["features"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    geoms = [shape(f["geometry"]) for f in feats]
    x0 = min(g.bounds[0] for g in geoms); y0 = min(g.bounds[1] for g in geoms)
    x1 = max(g.bounds[2] for g in geoms); y1 = max(g.bounds[3] for g in geoms)
    k = WIDTH / (x1 - x0)
    height = math.ceil((y1 - y0) * k)

    def to_px(x, y):
        return round((x - x0) * k), round((y1 - y) * k)

    offices = []
    for f, g in zip(feats, geoms):
        p = f["properties"]
        code = p["WFO"].strip()
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        big = max(polys, key=lambda q: q.area)
        d = []
        for q in polys:
            if q is not big and q.area * k * k < MIN_PART:
                continue
            d.append(ring_path(q.exterior.coords, to_px))
            for hole in q.interiors:
                if Polygon(hole).area * k * k >= MIN_PART:
                    d.append(ring_path(hole.coords, to_px))
        lx, ly = to_px(*big.representative_point().coords[0])
        offices.append({"c": code, "n": CITY.get(code, (p.get("CITY") or code).strip()),
                        "s": STATE.get(code, (p.get("ST") or "").strip()), "r": p["REGION"],
                        "x": lx, "y": ly, "d": "".join(d)})
    offices.sort(key=lambda o: o["c"])
    json.dump({"w": WIDTH, "h": height, "offices": offices}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
    print(f"{len(offices)} offices, {WIDTH}x{height}", file=sys.stderr)


if __name__ == "__main__":
    main()
