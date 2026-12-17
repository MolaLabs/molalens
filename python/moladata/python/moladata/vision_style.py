"""Styles scoped to a single vision report."""

CSS = """
.mv .tabs{display:flex;gap:0;border-bottom:1px solid var(--line);margin:9px 0 16px}
.mv .tab,.mv .views label,.mv .jump,.mv .steps label{display:inline-flex;align-items:center;justify-content:center;white-space:nowrap;gap:6px;color:var(--muted);font:500 12px/16px var(--family)}
.mv .tab{height:36px;padding:0 15px;border-bottom:2px solid transparent;margin-bottom:-1px}
.mv .tab small{font-size:11px;color:var(--muted);font-weight:400}
.mv .tab:hover,.mv .views label:hover,.mv .steps label:hover{color:white;background:#2b2b2b}
.mv .tab:has(:checked){border-color:var(--accent);color:white}
.mv input[type=radio]{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none;margin:0}
.mv .tab:has(:focus-visible),.mv .views label:has(:focus-visible),.mv:has(.pick:focus-visible) .steps{outline:1px solid var(--blue);border-radius:4px}
.mv .page,.mv .slide{display:none}
.mv:has(.examples:checked) .gallery,.mv:has(.stats:checked) .summary,.mv:has(.issues:checked) .audit,.mv .pick:checked+.slide{display:block}
.mv .workspace{display:grid;grid-template-columns:minmax(0,1fr) 302px;gap:24px;align-items:start}
.mv .canvas{min-width:0}
.mv .toolbar,.mv .steps,.mv .views,.mv .actions,.mv .fade{display:flex;align-items:center;gap:7px}
.mv .toolbar{min-height:30px;justify-content:space-between;margin-bottom:12px;gap:10px;flex-wrap:wrap}
.mv .steps{display:none;gap:4px;font-size:12px;color:#ccc}
.mv .steps label{width:28px;height:28px;border-radius:6px;color:#d4d4d4}
.mv .steps label:after{content:"";width:6px;height:6px;border-top:1.5px solid currentColor;border-right:1.5px solid currentColor;transform:rotate(45deg);margin-right:3px}
.mv .steps label:first-child:after{transform:rotate(-135deg);margin-right:0;margin-left:3px}
.mv .steps span{min-width:48px;text-align:center;font-size:12px}
.mv .views{gap:0;border:1px solid #404040;border-radius:7px;height:30px;overflow:hidden}
.mv .views label{height:28px;padding:0 11px}
.mv .views label:has(:checked){background:#404040;color:#fff}
.mv .fade{font-size:11px;color:var(--muted);display:none;margin-right:6px}
.mv:has(.blend:checked) .fade{display:flex}
.mv .fade input{width:80px;accent-color:var(--blue);padding:0;margin:0}
.mv .stage{width:100%;aspect-ratio:var(--ratio);max-height:565px;background:#151515;position:relative;display:grid;place-items:center;overflow:hidden;border-radius:8px;min-height:160px}
.mv .stage img,.mv .tile img{display:block;position:absolute;inset:0;width:100%;height:100%;object-fit:contain;max-width:100%;margin:0;padding:0;border:0;border-radius:0}
.mv .stage .labels{opacity:0;image-rendering:pixelated}
.mv:has(.blend:checked) .labels{opacity:var(--opacity,.52)}
.mv:has(.only:checked) .labels{opacity:1}
.mv .missing{display:none;position:absolute;bottom:10px;left:10px;background:#161616ed;padding:5px 9px;border-radius:5px;color:#eee;font-size:12px}
.mv:has(.blend:checked,.only:checked) .missing{display:block}
.mv .meta{min-width:0;max-height:570px;overflow:auto;scrollbar-width:thin}
.mv .name{font-size:13px;font-weight:600;color:white}
.mv .facts{color:var(--muted);font-size:11px;margin:3px 0 0}
.mv .issue{margin-top:10px;color:var(--warn);font-size:12px}
.mv .dialogue{display:grid;gap:16px;margin-top:16px;padding-top:16px;border-top:1px solid var(--line)}
.mv .dialogue p{font-size:13px;line-height:20px;white-space:pre-wrap;color:var(--text);margin-top:3px}
.mv .dialogue small{font-size:12px}
.mv .film{display:flex;gap:6px;overflow:auto;scrollbar-width:thin;margin-top:10px;max-width:calc(100% - 326px);padding:3px}
.mv .tile{display:grid;place-items:center;position:relative;flex:1 0 46px;max-width:86px;aspect-ratio:1.52;border-radius:5px;overflow:hidden;opacity:.7;background:#111}
.mv .tile img{object-fit:cover}
.mv .tile:hover{opacity:1}
.mv .tile i{position:absolute;top:5px;right:5px;width:7px;height:7px;border-radius:50%;background:var(--warn);box-shadow:0 0 0 1px #111}
.mv details{border-top:1px solid var(--line);margin:16px 0 0;color:#e5e5e5}
.mv summary{font-size:12px;font-weight:500;padding:11px 0;list-style:none}
.mv summary::-webkit-details-marker{display:none}
.mv summary:before{content:"";display:inline-block;width:5px;height:5px;border-right:1px solid currentColor;border-bottom:1px solid currentColor;transform:rotate(-45deg);margin:0 9px 2px 2px}
.mv details[open] summary:before{transform:rotate(45deg)}
.mv .parts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px 18px;font-size:11px}
.mv .part{display:flex;align-items:center;gap:6px}
.mv .part small{margin-left:auto}
.mv .dot{display:inline-block;flex:none;width:8px;height:8px;margin-right:6px;border-radius:2px}
.mv .part .dot{margin:0}
.mv .summary{max-width:900px}
.mv .subtitle{display:flex;align-items:baseline;gap:9px;margin:20px 0 9px;font-weight:600;font-size:13px}
.mv .subtitle small{font-weight:400}
.mv .table{overflow-x:auto;border:1px solid var(--line);border-radius:8px}
.mv table{border:0;border-collapse:collapse;white-space:nowrap;width:100%;color:#e5e5e5;font:12px/18px var(--family);background:var(--bg);margin:0}
.mv tr,.mv tbody tr:nth-child(odd),.mv tbody tr:nth-child(even){background:var(--bg);color:#e5e5e5}
.mv td,.mv th{padding:7px 12px;text-align:right;border:none;font-weight:400}
.mv td{border-top:1px solid var(--line)}
.mv th{background:var(--panel);color:#d4d4d4;font-weight:500;font-size:11px}
.mv td:first-child,.mv th:first-child,.mv .audit :is(td,th){text-align:left}
.mv td:first-child,.mv .audit td{white-space:normal;overflow-wrap:anywhere}
.mv tbody tr:hover{background:#242424}
.mv .jump{color:var(--blue);white-space:normal;text-align:left;background:none;border:0;padding:0;cursor:pointer}
.mv .jump:hover{text-decoration:underline}
.mv .hist{display:flex;align-items:end;gap:2px;height:54px;margin-bottom:5px}
.mv .hist i{background:var(--blue);flex:1;border-radius:1px}
.mv .hist i:hover{background:#dbeafe}
.mv .axis{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
.mv .summary .hist{max-width:440px;margin-top:12px}
.mv .summary .axis{max-width:440px}
.mv .foot{font-size:11px;color:var(--muted);margin-top:10px}
.mv .sampled{margin-top:0}
.mv .value{display:inline-block;width:72px;margin-left:9px;background:#303030;border-radius:2px;vertical-align:middle}
.mv .value i{display:block;height:5px;background:#60a5fa;border-radius:2px}
.mv.mola-inline .stage{max-height:370px}
@container(max-width:850px){
.mv .workspace{grid-template-columns:minmax(0,1fr);gap:12px}
.mv .film{max-width:100%;margin:0}
.mv .meta{max-height:none}
.mv .dialogue{grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:14px;padding-top:0;margin-top:12px;border:0}
.mv .name,.mv .facts{display:inline}
.mv .facts{margin-left:9px}
.mv .parts{grid-template-columns:repeat(auto-fit,minmax(110px,1fr))}
.mv .slide{padding-bottom:14px}
.mv .stage{max-height:410px}
.mv details{margin:10px 0 0}
.mv .fade input{width:52px}
}
@container(max-width:500px){
.mv .views label,.mv .tab{padding:0 8px}
.mv .fade{order:2;width:100%}
.mv .actions{flex-wrap:wrap;justify-content:flex-end;max-width:210px}
.mv .toolbar{align-items:flex-start}
.mv .fade{justify-content:flex-end}
.mv .value{display:none}
.mv .stage{min-height:120px}
.mv .tabs{margin-top:6px}
.mv .m-title{gap:5px 10px}
.mv .dialogue{gap:9px}
}
"""
