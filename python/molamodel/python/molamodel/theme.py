"""MolaBoard's detail page typography, colours and spacing."""

from base64 import b64encode
from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=1)
def theme():
    assets = files("molamodel").joinpath("fonts")
    font = b64encode(assets.joinpath("geist.woff2").read_bytes()).decode("ascii")
    license_text = assets.joinpath("OFL.txt").read_text(encoding="utf-8")
    return (
        f"""/* {license_text} */
@font-face{{font-family:MolaGeist;src:url(data:font/woff2;base64,{font}) format('woff2');font-style:normal;font-weight:100 900;font-display:swap}}
"""
        + BASE
    )


BASE = """
.mola-report{--bg:#1c1c1c;--panel:#242424;--line:#303030;--muted:#a3a3a3;--text:#f5f5f5;--blue:#60a5fa;--accent:#2563eb;--warn:#fb923c;--family:MolaGeist,Geist,system-ui,sans-serif;
box-sizing:border-box;font:400 13px/18px var(--family);color:var(--text);color-scheme:dark;background:var(--bg);text-align:left;overflow-wrap:anywhere;letter-spacing:normal;font-variant-numeric:tabular-nums;container-type:inline-size;margin:0 auto;width:100%;max-width:1180px;padding:16px}
.mola-report,.mola-report *{box-sizing:border-box}
.mola-report.mola-inline{border:1px solid var(--line);border-radius:8px;max-width:none;padding:12px}
.mola-report :is(p,figure,section,header,div,span,small,summary,label){font-family:inherit;line-height:inherit;letter-spacing:normal;text-align:inherit;margin:0;padding:0}
.mola-report .m-title{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;font-size:15px;line-height:22px;font-weight:600;color:white}
.mola-report .m-title small{font-size:11px;font-weight:400;color:var(--muted)}
.mola-report .m-facts{display:flex;align-items:center;gap:8px 20px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin:7px 0 15px}
.mola-report .m-facts b{font-weight:500;color:var(--text);margin-left:5px}
.mola-report .m-facts .marked{color:var(--warn)}
.mola-report label,.mola-report summary{cursor:pointer;user-select:none}
.mola-report small{font-size:11px;color:var(--muted)}
.mola-report :focus-visible{outline:2px solid var(--blue);outline-offset:-2px}
"""
