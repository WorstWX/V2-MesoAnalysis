"""Smoke test of docs/b/index.html against a b-samples sample, in headless Chrome.

    python tools/b_viewer_check.py SAMPLE_DIR OUTDIR

Serves docs/ and the sample locally, opens the option B page, and exercises it: first map, another office,
another map, the hour slider, the CWA toggle, Create GIF and Download PNG. Screenshots go to OUTDIR.
"""
import http.server
import io
import os
import shutil
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def main():
    sample, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    web = os.path.join(out, '_web')
    shutil.rmtree(web, ignore_errors=True)
    shutil.copytree(os.path.join(REPO, 'docs'), os.path.join(web, 'docs'))
    os.symlink(os.path.join(sample, 'data'), os.path.join(web, 'sample'))

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=web, **k)

        def log_message(self, *a):
            pass

        def send_head(self):
            rng, path = self.headers.get('Range'), self.translate_path(self.path.split('?')[0])
            if not rng or not os.path.isfile(path):
                return super().send_head()
            a, b = rng.split('=')[1].split('-')
            data = open(path, 'rb').read()[int(a):int(b) + 1]
            self.send_response(206)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            return io.BytesIO(data)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=shutil.which('google-chrome'))
        pg = br.new_page(viewport={'width': 1500, 'height': 1250}, accept_downloads=True)
        pg.on('pageerror', lambda e: errors.append(str(e)))
        pg.on('console', lambda m: m.type == 'error' and errors.append(m.text))
        pg.goto(f"{base}/docs/b/index.html?debug=1&datab={base}/sample/b/&data={base}/no-a-data/#a=SLC")
        pg.wait_for_function("() => !document.getElementById('map').hidden || !document.getElementById('msg').hidden",
                             timeout=60000)
        pg.wait_for_timeout(800)
        state = lambda: pg.evaluate("() => ({area: S.area, param: S.param, off: S.off, cwa: S.cwa, "
                                    "msg: document.getElementById('msg').hidden ? '' : document.getElementById('msg').textContent, "
                                    "tag: document.getElementById('tag').textContent, hash: location.hash, "
                                    "banner: document.getElementById('banner').innerText})")
        print('opened:', state())
        pg.screenshot(path=os.path.join(out, '1_open.png'))
        pg.select_option('#area', 'GJT')
        pg.wait_for_timeout(1500)
        print('GJT:', state())
        params = pg.evaluate("() => [...document.querySelectorAll('#param option')].map(o => o.value)")
        cats = pg.evaluate("() => [...document.querySelectorAll('#cat option')].map(o => o.value)")
        print('menus:', cats, params)
        pg.keyboard.press('ArrowDown')
        pg.wait_for_timeout(1500)
        print('next map:', state())
        pg.check('#cwa', force=True)
        pg.wait_for_timeout(1500)
        print('CWA on:', state())
        pg.screenshot(path=os.path.join(out, '2_gjt_cwa.png'))
        with pg.expect_download() as dl:
            pg.click('#dlpng')
        dl.value.save_as(os.path.join(out, '3_download.png'))
        print('PNG download:', dl.value.suggested_filename)
        pg.click('#gifbtn')
        pg.click('#gifmake')
        pg.wait_for_function("() => !document.getElementById('gifdl').hidden || "
                             "document.getElementById('gifstatus').textContent.startsWith('Couldn')", timeout=60000)
        print('GIF:', pg.evaluate("() => document.getElementById('gifstatus').textContent"))
        pg.click('#gifclose')
        pg.check('#showa', force=True)
        pg.wait_for_timeout(800)
        print('show A (no A data here):', state()['msg'])
        br.close()
    srv.shutdown()
    print('page errors:', errors or 'none')


if __name__ == '__main__':
    main()
