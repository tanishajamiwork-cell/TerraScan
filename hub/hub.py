"""TerraScan hub: one link for all three projects.

The aircraft, car and ship websites run UNCHANGED, each from its own project folder and virtual environment
(see run_terrascan.sh). This hub serves the home page where you choose a category, and forwards
  /aircraft/...  ->  aircraft website
  /cars/...      ->  car website
  /ships/...     ->  ship website (including /ships/map, the ports map)
Only the addresses inside the pages are prefixed with the category, and a small "TerraScan home" bar is added
at the top of each page. Every feature, model, threshold and number comes from the original apps.
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
BACKENDS = {
    "aircraft": f"http://127.0.0.1:{os.environ.get('AIRCRAFT_PORT', 8101)}",
    "cars": f"http://127.0.0.1:{os.environ.get('CARS_PORT', 8102)}",
    "ships": f"http://127.0.0.1:{os.environ.get('SHIPS_PORT', 8103)}",
}
TITLES = {"aircraft": "✈️ Aircraft", "cars": "🚗 Cars", "ships": "🚢 Ships"}

app = FastAPI(title="TerraScan")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=5.0))


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(HERE / "static" / "home.html")


@app.get("/api/status")
async def status():
    out = {}
    for k, url in BACKENDS.items():
        try:
            r = await client.get(url + "/api/models", timeout=3)
            out[k] = r.status_code == 200
        except httpx.HTTPError:
            out[k] = False
    return out


def _bar(cat: str) -> str:
    links = "".join(
        f'<a href="/{k}/" style="color:{"#0f172a" if k == cat else "#cbd5e1"};background:{"#fff" if k == cat else "transparent"};'
        f'padding:6px 12px;border-radius:999px;text-decoration:none;font-weight:600">{t}</a>'
        for k, t in TITLES.items())
    return ('<div id="terrascan-bar" style="position:sticky;top:0;z-index:99999;display:flex;align-items:center;'
            'justify-content:space-between;gap:10px;padding:8px 16px;background:#0f172a;color:#fff;'
            'font:600 15px -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif">'
            '<a href="/" style="color:#fff;text-decoration:none;font-weight:800;font-size:17px">◉ TerraScan</a>'
            f'<nav style="display:flex;gap:4px;flex-wrap:wrap">{links}</nav></div>')


def _rewrite(text: str, cat: str, html: bool) -> str:
    p = f"/{cat}"
    for q in ("'", '"', "`"):
        text = text.replace(f"{q}/api/", f"{q}{p}/api/")
    text = text.replace("'/airports_us.json'", f"'{p}/airports_us.json'").replace("'/ports.json'", f"'{p}/ports.json'")
    if html:
        text = text.replace('href="/map"', f'href="{p}/map"').replace('href="/"', f'href="{p}/"')
        i = text.find("<body")
        if i >= 0:
            j = text.find(">", i) + 1
            text = text[:j] + _bar(cat) + text[j:]
    return text


@app.api_route("/{cat}/{path:path}", methods=["GET", "POST"])
async def proxy(cat: str, path: str, request: Request):
    if cat not in BACKENDS:
        return Response("Not found", status_code=404)
    url = f"{BACKENDS[cat]}/{path}"
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length", "accept-encoding")}
    try:
        r = await client.request(request.method, url, params=request.query_params, content=await request.body(),
                                 headers=headers)
    except httpx.HTTPError:
        return HTMLResponse(f"<h2 style='font-family:sans-serif'>The {cat} website is still starting or not running.</h2>"
                            "<p style='font-family:sans-serif'>Wait a few seconds and refresh. Start everything with "
                            "<code>./run_terrascan.sh</code>.</p><p><a href='/'>← TerraScan home</a></p>", status_code=503)
    ctype = r.headers.get("content-type", "")
    keep = {k: v for k, v in r.headers.items()
            if k.lower() not in ("content-length", "content-encoding", "transfer-encoding", "connection")}
    if "text/html" in ctype or "application/json" in ctype:
        body = _rewrite(r.text, cat, "text/html" in ctype)
        return Response(body, status_code=r.status_code, headers=keep, media_type=ctype.split(";")[0])
    return Response(r.content, status_code=r.status_code, headers=keep)


@app.get("/{cat}")
async def no_slash(cat: str, request: Request):
    if cat in BACKENDS:
        return await proxy(cat, "", request)
    return Response("Not found", status_code=404)
