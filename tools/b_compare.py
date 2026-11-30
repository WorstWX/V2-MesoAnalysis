"""Compare option B's browser drawing with option A's pictures, using a sample from the b-samples branch.

    git clone -b b-samples --depth 1 https://github.com/WorstWX/V2-MesoAnalysis sample
    python tools/b_compare.py sample OUTDIR [--cwa]

Draws every map record in sample/data/b/ with docs/b/replay.js in headless Chrome (base map and CWA layers
included), and compares each with option A's picture in sample/ref_a/. Writes OUTDIR/<hour>/<area>/<map>.png
(A | B | difference) and OUTDIR/report.json.
"""
import argparse
import base64
import http.server
import json
import os
import shutil
import threading

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

PAGE = """<!DOCTYPE html><meta charset="utf-8"><body style="margin:0">
<script src="b/replay.js"></script>
<script>
async function img(url) { return new Promise(r => { const i = new Image(); i.onload = () => r(i); i.onerror = () => r(null); i.src = url; }); }
window.drawOne = async function (path, file, off, len, cwa) {
  await MesoReplay.loadFonts("b/fonts/");
  const buf = await (await fetch("data/b/" + path + file, {headers: {Range: `bytes=${off}-${off + len - 1}`}})).arrayBuffer();
  const rec = MesoReplay.parse(await MesoReplay.gunzip(buf.byteLength === len ? buf : buf.slice(off, off + len)));
  const base = await img("data/b/layers/" + rec.layers.base + ".png"), cw = await img("data/b/layers/" + rec.layers.cwa + ".png");
  const cv = document.createElement("canvas");
  const ms = MesoReplay.draw(rec, cv, {layers: {base, cwa: cw}, cwa});
  return {png: cv.toDataURL("image/png"), ms, fallback: rec.fallback, base: !!base, cwa: !!cw};
};
</script>"""


def pslug(p):
    return ''.join(ch if ch.isalnum() else '_' for ch in p).strip('_')


def diff(a, b):
    a = np.asarray(a.convert('RGB')).astype(int)
    b = np.asarray(b.convert('RGB')).astype(int)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    d = np.abs(a[:h, :w] - b[:h, :w]).max(axis=2)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sample')
    ap.add_argument('out')
    ap.add_argument('--cwa', action='store_true', help='draw the CWA outlines too (A pictures have none)')
    ap.add_argument('--areas')
    args = ap.parse_args()
    sample, out = os.path.abspath(args.sample), os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    web = os.path.join(out, '_web')
    shutil.rmtree(web, ignore_errors=True)
    os.makedirs(web)
    shutil.copytree(os.path.join(REPO, 'docs', 'b'), os.path.join(web, 'b'))
    os.symlink(os.path.join(sample, 'data'), os.path.join(web, 'data'))
    with open(os.path.join(web, 'index.html'), 'w') as f:
        f.write(PAGE)

    man = json.load(open(os.path.join(sample, 'data', 'b', 'manifest.json')))
    jobs = []
    for h in man['hours']:
        idx = json.load(open(os.path.join(sample, 'data', 'b', h['path'], 'index.json')))
        for slug, a in idx['areas'].items():
            if args.areas and slug not in args.areas.split(','):
                continue
            for param, (off, ln, W, H) in a['maps'].items():
                jobs.append((h['id'], h['path'], slug, a['file'], param, off, ln))

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def __init__(self, *a, **k):
            super().__init__(*a, directory=web, **k)

        def send_head(self):        # minimal Range support, like S3
            rng = self.headers.get('Range')
            path = self.translate_path(self.path)
            if not rng or not os.path.isfile(path):
                return super().send_head()
            a, b = rng.split('=')[1].split('-')
            data = open(path, 'rb').read()[int(a):int(b) + 1]
            self.send_response(206)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            import io
            return io.BytesIO(data)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Quiet)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    report = []
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=shutil.which('google-chrome'))
        pg = br.new_page()
        pg.on('pageerror', lambda e: print('  PAGE ERROR:', e))
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html")
        for hid, path, slug, file, param, off, ln in jobs:
            r = pg.evaluate('a => window.drawOne(...a)', [path, file, off, ln, args.cwa])
            b = Image.open(__import__('io').BytesIO(base64.b64decode(r['png'].split(',', 1)[1])))
            ap_ = os.path.join(sample, 'ref_a', hid, slug, pslug(param) + '.png')
            d = os.path.join(out, hid, slug)
            os.makedirs(d, exist_ok=True)
            item = {'hour': hid, 'area': slug, 'map': param, 'ms': round(r['ms']), 'B': list(b.size),
                    'fallback': r['fallback'], 'layers': [r['base'], r['cwa']]}
            if os.path.exists(ap_):
                a = Image.open(ap_).convert('RGB')
                dd = diff(a, b)
                item.update(A=list(a.size), mean_abs=round(float(dd.mean()), 2),
                            pct_gt40=round(float((dd > 40).mean() * 100), 2),
                            pct_gt100=round(float((dd > 100).mean() * 100), 2))
                dm = Image.fromarray(np.clip(255 - dd * 2, 0, 255).astype(np.uint8)).convert('RGB')
                im = Image.new('RGB', (a.width + b.width + dm.width, max(a.height, b.height)), 'white')
                im.paste(a, (0, 0)); im.paste(b.convert('RGB'), (a.width, 0)); im.paste(dm, (a.width + b.width, 0))
                im.save(os.path.join(d, pslug(param) + '.png'))
            else:
                b.save(os.path.join(d, pslug(param) + '_B.png'))
            report.append(item)
            print(f"{slug:<4} {param[:46]:<46} B {item['B'][0]}x{item['B'][1]} {item['ms']:4d} ms  "
                  + (f"A {item['A'][0]}x{item['A'][1]}  >40: {item['pct_gt40']:5.2f}%  >100: {item['pct_gt100']:5.2f}%"
                     if 'A' in item else 'no A picture'))
        br.close()
    srv.shutdown()
    json.dump(report, open(os.path.join(out, 'report.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
