"""Local check of option B's recorder + browser replay against matplotlib, without cartopy or real data.

    python tools/b_selftest.py OUTDIR

For each synthetic map in tools/b_fake_core.py: draws it with matplotlib (option A's way), records it with
export_hourly.Recorder (option B's way), draws the record in headless Chrome with docs/b/replay.js, and writes
side-by-side pictures plus pixel-difference numbers to OUTDIR.
"""
import http.server
import json
import os
import shutil
import sys
import threading

import matplotlib
import numpy as np
from PIL import Image

# GitHub's runners use matplotlib's own default font (DejaVu Sans), like the browser; some machines differ
matplotlib.rcParams['font.family'] = ['DejaVu Sans']

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import b_fake_core as fake       # noqa: E402
import export_hourly as E        # noqa: E402

PAGE = """<!DOCTYPE html><meta charset="utf-8"><body style="margin:0">
<script src="b/replay.js"></script>
<script>
window.run = async function (names, phase) {
  await MesoReplay.loadFonts("b/fonts/");
  MesoReplay.setHatchPhase(phase);
  const out = {};
  for (const n of names) {
    const buf = await (await fetch(n + ".rec.gz")).arrayBuffer();
    const rec = MesoReplay.parse(await MesoReplay.gunzip(buf));
    const cv = document.createElement("canvas");
    const ms = MesoReplay.draw(rec, cv, {});
    out[n] = {png: cv.toDataURL("image/png"), ms, W: rec.W, H: rec.H, fallback: rec.fallback};
  }
  return out;
};
</script>"""


def compare(a_png, b_png):
    a = np.asarray(Image.open(a_png).convert('RGB')).astype(int)
    b = np.asarray(Image.open(b_png).convert('RGB')).astype(int)
    if a.shape != b.shape:
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        a, b = a[:h, :w], b[:h, :w]
    d = np.abs(a - b).max(axis=2)
    return {'mean_abs': round(float(d.mean()), 3), 'pct_gt40': round(float((d > 40).mean() * 100), 3),
            'pct_gt100': round(float((d > 100).mean() * 100), 3)}, d


def side_by_side(a_png, b_png, d, out):
    a, b = Image.open(a_png).convert('RGB'), Image.open(b_png).convert('RGB')
    dm = Image.fromarray(np.clip(255 - d * 2, 0, 255).astype(np.uint8)).convert('RGB')
    W = a.width + b.width + dm.width
    im = Image.new('RGB', (W, max(a.height, b.height)), 'white')
    im.paste(a, (0, 0)); im.paste(b, (a.width, 0)); im.paste(dm, (a.width + b.width, 0))
    im.save(out)


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '/tmp/b_selftest')
    phase = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    os.makedirs(out, exist_ok=True)
    shutil.rmtree(os.path.join(out, 'b'), ignore_errors=True)
    shutil.copytree(os.path.join(REPO, 'docs', 'b'), os.path.join(out, 'b'))
    with open(os.path.join(out, 'index.html'), 'w') as f:
        f.write(PAGE)
    names = ['hatch_bands', 'cin_fill', 'lines']
    for n in names:
        with open(os.path.join(out, n + '_A.png'), 'wb') as f:
            f.write(fake._draw_map_png(None, n))
        rec = E.Recorder(fake)
        with rec:
            fake._draw_map_png(None, n, return_box=True)
        blob = rec.pack({'param': n, 'area': 'TEST', 'layers': {}})
        with open(os.path.join(out, n + '.rec.gz'), 'wb') as f:
            f.write(blob)
        print(f"{n}: record {len(blob) / 1024:.0f} KB, {len(rec.ops)} ops, fallback={rec.fallback}, "
              f"grid deg {rec.grids[0]['deg']}/{rec.grids[0]['ideg']} err {rec.grids[0]['err_m']:.2f} m "
              f"{rec.grids[0]['ierr_cells']:.4f} cells, size {rec.layout['W']}x{rec.layout['H']}")

    os.chdir(out)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), lambda *a: http.server.SimpleHTTPRequestHandler(
        *a, directory=out))
    srv.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=shutil.which('google-chrome'))
        pg = br.new_page()
        pg.on('console', lambda m: print('  console:', m.text))
        pg.on('pageerror', lambda e: print('  PAGE ERROR:', e))
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
        res = pg.evaluate('([n, ph]) => window.run(n, ph)', [names, phase])
        br.close()
    srv.shutdown()
    import base64
    report = {}
    for n in names:
        bp = os.path.join(out, n + '_B.png')
        with open(bp, 'wb') as f:
            f.write(base64.b64decode(res[n]['png'].split(',', 1)[1]))
        a_size = Image.open(os.path.join(out, n + '_A.png')).size
        stats, d = compare(os.path.join(out, n + '_A.png'), bp)
        side_by_side(os.path.join(out, n + '_A.png'), bp, d, os.path.join(out, n + '_cmp.png'))
        report[n] = dict(stats, ms=round(res[n]['ms']), A=a_size, B=[res[n]['W'], res[n]['H']])
        print(n, report[n])
    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)


if __name__ == '__main__':
    main()
