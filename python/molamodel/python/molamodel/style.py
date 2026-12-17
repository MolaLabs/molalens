"""Scoped styles for interactive and notebook views."""

CSS = """
.mm{font-size:12px}
.mm .media .main{min-width:0}
.mm .media canvas,.mm .movie,.mm .static-points{display:block;width:100%;border-radius:8px;overflow:hidden;background:#12151a;aspect-ratio:1;max-height:560px;touch-action:none}
.mm .media canvas{cursor:grab}
.mm .media canvas:active{cursor:grabbing}
.mm .media .switch button,.mm .media .play,.mm .media .reset{border:none;background:transparent;height:28px;padding:0 10px}
.mm .media :is(.switch button,.play,.reset):hover{background:#333;color:white}
.mm .media .switch button.on,.mm .media .play{color:#fff;background:#404040}
.mm .media .play{border-radius:6px;min-width:68px}
.mm .media .rank button{height:30px;font-weight:400;font-size:11px;width:100%;background:transparent;border:0;color:#ddd;padding:0 5px;text-align:left;border-radius:5px;grid-template-columns:1fr 24% 62px}
.mm .media .rank button:hover,.mm .media .rank .chosen{background:#303030;color:#fff}
.mm .media .current{display:flex;justify-content:space-between;align-items:center}
.mm .media .current b{font-size:13px;font-weight:500}
.mm .movie{aspect-ratio:auto;max-height:500px;object-fit:contain;touch-action:auto}
.mm .media .transport{display:flex;gap:12px;align-items:center;margin-top:12px;font-size:11px;color:#ccc}
.mm .media .transport input{min-width:0;flex:1;accent-color:var(--blue)}
.mm .timeline{display:flex;gap:2px;height:76px;align-items:end}
.mm .timeline button{height:100%;position:relative;min-width:0;padding:0;flex-basis:0;border:none;border-radius:3px;background:#242424}
.mm .timeline button i{position:absolute;bottom:0;left:0;width:100%;background:var(--blue);border-radius:2px}
.mm .timeline button:hover,.mm .timeline button.chosen{background:#404040;outline:1px solid #eee}
.mm .recording{display:grid;position:relative;overflow:hidden;gap:4px;border-radius:7px;cursor:crosshair}
.mm .recording img{display:block;width:100%;height:100px;margin:0}
.mm .recording img+img{height:205px}
.mm .recording span{position:absolute;left:6px;bottom:4px;background:#111b;padding:1px 4px;color:#eee;font-size:10px;border-radius:3px}
.mm .recording span:first-of-type{bottom:182px}
.mm .recording i{position:absolute;top:0;bottom:0;width:1px;background:white;box-shadow:0 0 2px #111}
.mm .insight audio,.mm .still audio{display:block;width:100%;height:36px;margin-top:10px}
.mm .still .recording{cursor:default}
.mm .static-points{max-width:420px;max-height:420px;object-fit:contain;margin:auto}
.mm .contact{display:flex;gap:7px;overflow:auto}
.mm .contact img{width:100%;display:block;border-radius:6px}
.mm .contact div{min-width:128px}
.mm .still{margin:12px 0}
.mm .insight .controls .save:focus-visible{outline:1px solid var(--blue)}
.mm .insight .controls,.mm .selectors,.mm .selectors label,.mm .key{display:flex;align-items:center;gap:10px}
.mm .insight .controls{justify-content:space-between;margin-bottom:16px;flex-wrap:wrap}
.mm .selectors{gap:16px}
.mm .selectors label{font-size:12px;color:#ccc}
.mm .insight select{border:1px solid #404040;background:#252525;border-radius:6px;color:#eee;font:500 12px var(--family);height:30px;padding:0 10px;min-width:72px;max-width:100%}
.mm button.go-layer{height:28px;color:var(--blue);font-size:11px;padding:0 5px;background:none;border:0}
.mm .side button.go-layer{margin-top:9px;padding-left:0}
.mm .go-layer:hover{text-decoration:underline}
.mm .selectors{flex-wrap:wrap}
.mm .save{color:var(--blue);text-decoration:none;font-size:12px}
.mm .save:hover{text-decoration:underline}
.mm .insight .workspace{grid-template-columns:minmax(0,1fr) clamp(215px,28%,280px)}
.mm .heatgrid{max-height:610px;overflow:auto;scrollbar-width:thin}
.mm .heatgrid table{border:0;width:100%;margin:0;border-collapse:separate;border-spacing:2px;table-layout:fixed;font:11px var(--family)}
.mm .heatgrid td,.mm .heatgrid th{padding:0;border:0;text-align:center;min-width:0;background:#1c1c1c;color:#aaa;height:clamp(22px,3.8cqw,42px);border-radius:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mm .heatgrid tr:first-child th{height:56px;vertical-align:bottom;overflow:visible}
.mm .heatgrid tr:first-child th span{position:absolute;bottom:2px;left:20%;transform:rotate(-50deg);transform-origin:0 50%;max-width:62px;overflow:hidden;text-overflow:ellipsis}
.mm .heatgrid{padding-right:14px}
.mm .heatgrid th:first-child{width:53px;position:sticky;left:0;z-index:1}
.mm .heatgrid tr:not(:first-child) th{top:auto;text-align:right;padding-right:6px}
.mm .heatgrid button{font:11px var(--family);background:none;border:none;padding:0;color:inherit}
.mm .heatgrid td{cursor:pointer}
.mm .heatgrid :is(.chosen,tr:hover) th{color:#fff}
.mm .heatgrid .chosen td{box-shadow:inset 0 0 0 1px #729ced91}
.mm .heatgrid td:hover,.mm .heatgrid td.pointed{outline:1px solid white}
.mm .heads .side select{width:100%;margin-top:10px}
.mm .insight .legend i{background:linear-gradient(to right,#23272b,#4471a5,#60a5fa)}
.mm .keys{max-height:405px;overflow:auto;scrollbar-width:thin}
.mm .key{display:grid;grid-template-columns:minmax(0,1fr) 30% 54px;gap:6px;height:26px;font-size:11px}
.mm .key span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mm .key span:last-child{text-align:right}
.mm .key .bar{height:5px;border-radius:2px;background:#303030;overflow:hidden}
.mm .bar i{display:block;height:100%;background:#79b4ff}
@container(max-width:670px){.mm .insight .workspace{grid-template-columns:minmax(0,1fr)}}
.mm .page{display:none;margin-top:16px}
.mm small,.mm .muted,.mm .note{font-size:11px;color:var(--muted)}
.mm .note{margin:10px 0}
.mm input[type=radio]{position:absolute;width:1px;height:1px;opacity:0;margin:0;pointer-events:none}
.mm label:has(:focus-visible){outline:1px solid var(--blue);outline-offset:-1px}
.mm .tabs,.mm .switch,.mm .controls,.mm .tools,.mm .attention{display:flex;align-items:center}
.mm .tabs{overflow:auto;scrollbar-width:thin;margin-top:9px;box-shadow:inset 0 -1px var(--line)}
.mm .tabs label,.mm .switch label,.mm .attention label,.mm button{display:inline-flex;align-items:center;justify-content:center;white-space:nowrap;font:500 12px/16px var(--family);color:var(--muted);background:none;cursor:pointer}
.mm .tabs label{padding:0 15px;height:36px;border-bottom:2px solid transparent}
.mm .tabs label:hover,.mm .switch label:hover,.mm button:hover,.mm .link:hover,.mm .attention label:hover{color:white;background:#2c2c2c}
.mm .tabs label:has(:checked){color:white;border-color:var(--accent)}
.mm .switch{border-radius:7px;overflow:hidden;border:1px solid #404040}
.mm .switch label,.mm .attention label{height:28px;padding:0 11px}
.mm .switch label:has(:checked),.mm .attention label:has(:checked){color:#fff;background:#404040}
.mm .sheet,.mm .tree,.mm .graph{border:1px solid var(--line);border-radius:8px;overflow:auto;scrollbar-width:thin}
.mm .sheet,.mm .tree{max-height:680px}
.mm .sheet table{width:100%;margin:0;border:none;border-spacing:0;border-collapse:separate;white-space:nowrap;background:transparent;color:#e5e5e5;font:12px/18px var(--family)}
.mm tr,.mm tbody tr:nth-child(even),.mm tbody tr:nth-child(odd){background:var(--bg);color:#e5e5e5}
.mm th,.mm td{padding:7px 12px;text-align:left;border:none;font-weight:400}
.mm td{border-top:1px solid var(--line)}
.mm td:first-child{white-space:normal;overflow-wrap:anywhere;min-width:100px;max-width:380px}
.mm td.identifier:first-child{width:max-content;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:320px}
.mm td.identifier:first-child{position:sticky;left:0;background:inherit}
.mm .sheet th:first-child{left:0;z-index:2;background:var(--panel)}
.mm th,.mm .tree .head{position:sticky;top:0;z-index:1;background:var(--panel);font-weight:500;font-size:11px;color:#d4d4d4}
.mm tbody tr:hover,.mm .leaf:hover,.mm summary:hover{background:#242424}
.mm .num{text-align:right}
.mm .pos{color:#7ab6ff}
.mm .neg{color:#ffac7a}
.mm .track{position:relative;min-width:105px;height:16px;background:linear-gradient(to right,transparent 49.7%,#666 49.7% 50.3%,transparent 50.3%)}
.mm .running{background:#282828;border-radius:3px}
.mm .track i{position:absolute;height:8px;top:4px;border-radius:2px}
.mm .hist{display:flex;align-items:flex-end;gap:1px;height:48px;margin-top:8px}
.mm td .hist{height:20px;min-width:94px;max-width:140px;margin:0}
.mm .hist i{background:#79aff2;flex:1;border-radius:1px}
.mm .hist i:hover{background:#dbeafe}
.mm .axis,.mm .tensor,.mm .link,.mm .legend,.mm .legend div{display:flex;align-items:center;justify-content:space-between;gap:6px}
.mm .axis{font-size:10px;color:var(--muted);margin:3px 0 12px}
.mm .tree .leaf,.mm .tree summary{display:grid;grid-template-columns:38% 24% 14% 24%;align-items:center;min-height:34px;padding:6px 12px;border-top:1px solid var(--line);position:relative}
.mm .tree .head{position:sticky;border:none}
.mm .tree :is(summary,.leaf)>span:first-child{padding-left:calc(16px + var(--indent,0px))}
.mm .tree .shapes{padding-left:22px;color:var(--muted);font-size:11px}
.mm summary::-webkit-details-marker{display:none}
.mm .tree summary:before{content:"";position:absolute;left:calc(11px + var(--indent));width:6px;height:6px;border-right:1px solid #bbb;border-bottom:1px solid #bbb;transform:rotate(-45deg)}
.mm .tree details[open]>summary:before{transform:rotate(45deg)}
.mm .graph,.mm .workspace{display:grid;grid-template-columns:minmax(0,1fr) clamp(220px,29%,294px)}
.mm .graph{--height:clamp(420px,calc(100vh - 174px),790px);overflow:hidden}
.mm.mola-inline .graph{--height:430px}
.mm .plot{min-width:0;background-color:#191919;background-image:radial-gradient(#303030 .85px,transparent 1px);background-size:16px 16px}
.mm .tools{border-bottom:1px solid var(--line);height:44px;background:var(--bg);padding:0 8px;gap:3px}
.mm .tools input{width:42%;min-width:70px;max-width:220px;border-radius:6px;border:1px solid #383838;background:var(--panel);padding:0 9px;color:white;height:28px;font:12px var(--family)}
.mm .tools small{margin:0 auto 0 4px;white-space:nowrap}
.mm .tools button{padding:0 6px;min-width:26px;height:26px;border:0;border-radius:5px;font-size:16px}
.mm .tools button:nth-of-type(2){font-size:11px}
.mm .scroll{height:calc(var(--height) - 44px);overflow:auto;scrollbar-width:thin}
.mm.mola-inline .scroll{height:var(--height)}
.mm .plane{margin:0 auto;position:relative}
.mm .edges{position:absolute;inset:0;max-width:none;pointer-events:none}
.mm .edges g{fill:none;stroke:#707070;stroke-width:1.35px}
.mm .node{position:absolute;width:176px;height:52px;padding:0 13px;gap:11px;display:flex;align-items:center;background:#252525;border:1px solid #474747;border-radius:8px;box-shadow:0 2px 6px #0002}
.mm .node:hover{background:#303030;border-color:#777}
.mm .node:has(:checked){background:#1b2b45;border-color:#5799ff;box-shadow:0 0 0 2px #2563eb36}
.mm .node svg{flex:none}
.mm .node span,.mm .node b,.mm .node small{min-width:0;display:block;white-space:nowrap;text-overflow:ellipsis;overflow:hidden}
.mm .node b,.mm .pairs b{font-weight:500}
.mm .side{padding:17px;border-left:1px solid var(--line);min-width:0;max-height:var(--height);overflow:auto;scrollbar-width:thin}
.mm .inspect{display:none}
.mm .heading{font-weight:600;font-size:13px}
.mm .pairs{display:grid;grid-template-columns:auto minmax(0,1fr);gap:8px;margin-top:15px}
.mm .pairs span{color:var(--muted)}
.mm .pairs b{text-align:right}
.mm .sub{padding-top:14px;border-top:1px solid var(--line);margin:15px 0 9px;font-weight:600}
.mm .link,.mm .tensor{min-height:24px}
.mm .link{color:var(--blue)}
.mm .workspace{gap:20px}
.mm .workspace .side{padding:3px 0 0 20px}
.mm .controls{justify-content:space-between;margin-bottom:12px;flex-wrap:wrap;gap:9px}
.mm .controls:empty{display:none}
.mm .opacity{display:none;align-items:center;gap:8px;font-size:11px;color:var(--muted)}
.mm .opacity input{width:85px;accent-color:var(--blue)}
.mm .workspace:has(.overlay:checked) .opacity{display:flex}
.mm .stage{display:grid;background:#111;border-radius:8px;overflow:hidden}
.mm .stage img{display:block;grid-area:1/1;width:100%;height:auto;max-height:min(65vh,600px);margin:0;object-fit:contain}
.mm.mola-inline .stage img{max-height:365px}
.mm .workspace:has(.overlay:checked) .heat{opacity:var(--alpha,.8)}
.mm .workspace:has(.input:checked) .heat,.mm .workspace:has(.map:checked) img:first-child{opacity:0}
.mm .legend{margin:9px 0;color:var(--muted);font-size:11px;flex-wrap:wrap}
.mm .legend div{margin-left:auto}
.mm .legend i{width:70px;height:5px;border-radius:2px;background:linear-gradient(90deg,#181818,#68295c,#bf5134,#edb94e,#fffaaf)}
.mm .legend .signed{background:linear-gradient(90deg,#fd9b5f,#181818,#54a3ff)}
.mm .check{max-width:620px;margin:12px 0 22px}
.mm .checkline{display:grid;grid-template-columns:110px 1fr 76px;align-items:center;gap:12px;padding:7px 0}
.mm .checkline .track{min-width:0}
.mm .checkline .track i{height:10px;top:3px}
.mm .last{max-width:230px}
.mm .tokens{display:flex;gap:4px;flex-wrap:wrap;margin-top:17px}
.mm .tokens span{border-radius:4px;padding:6px 9px;font-size:14px}
.mm .attention{flex-wrap:wrap;gap:5px}
.mm .attention label{border-radius:5px}
.mm .attention img{display:none;order:1;width:min(100%,360px);margin:12px auto 0;image-rendering:pixelated}
.mm .attention label:has(:checked)+:is(img,.matrix){display:block}
.mm .matrix{display:none;order:1;width:100%;margin:12px 0 0;overflow:auto}
.mm .matrix table{margin:auto;border:0;border-spacing:2px;border-collapse:separate;color:#ccc;font:11px var(--family)}
.mm .matrix td,.mm .matrix th{border:0;min-width:28px;height:28px;padding:2px 5px;max-width:85px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;text-align:right;background:none;border-radius:3px}
.mm .matrix td:hover{outline:1px solid white}
.mm .matrix th{position:static;color:#ccc;text-align:center}
.mm .matrix td:first-child{min-width:36px}
.mm .matrix tr:hover td:first-child{color:white}
.mm .hierarchy,.mm .outline{border-radius:8px;overflow:hidden;border:1px solid var(--line);--height:clamp(410px,calc(100vh - 245px),810px)}
.mm .outline{overflow:auto;max-height:520px}
.mm .outline :is(summary,div){padding:6px 12px;border-bottom:1px solid var(--line)}
.mm .outline details details,.mm .outline details div{margin-left:14px;border-left:1px solid #343434}
.mm .outline small{margin-left:10px}
.mm .viewport{display:grid;grid-template-columns:minmax(0,1fr) clamp(228px,29%,304px)}
.mm .hierarchy .scroll{height:var(--height)}
.mm .hierarchy .tools input{max-width:290px}
.mm .hierarchy button{border:0;border-radius:5px;padding:0}
.mm .hierarchy .location,.mm .location nav,.mm .siblings{display:flex;align-items:center;gap:8px;min-width:0}
.mm .hierarchy .location{height:36px;border-bottom:1px solid var(--line);padding:0 12px;justify-content:space-between}
.mm .location nav{overflow-x:auto;scrollbar-width:none;white-space:nowrap;line-height:24px}
.mm .location nav button,.mm .location nav b{font-size:11px;font-weight:500;line-height:22px}
.mm .location nav button{color:var(--blue)}
.mm .location nav small{font-size:14px}
.mm .location .siblings{gap:4px;flex-shrink:0}
.mm .siblings button{font-size:18px;width:25px;height:24px;color:var(--text);padding-bottom:2px}
.mm .siblings button:disabled{opacity:.35;cursor:default}
.mm .hierarchy .node{padding:0;gap:0;overflow:hidden}
.mm .node.port{border-style:dashed;background:#1f242a}
.mm .hierarchy .node.port b{color:#86b6f9}
.mm .node.active{background:#1b2b45;border-color:#5799ff;box-shadow:0 0 0 2px #2563eb36}
.mm .hierarchy .pick{display:flex;justify-content:flex-start;gap:7px;color:inherit;text-align:left;min-width:0;flex:1;padding:0 0 0 9px;height:100%}
.mm .hierarchy .pick span{line-height:17px}
.mm .hierarchy .pick small{font-weight:400}
.mm .hierarchy .pick:hover{background:none}
.mm .hierarchy .enter{width:21px;height:100%;font-size:19px;color:#cecece}
.mm .hierarchy .enter:hover{background:#ffffff14}
.mm .hierarchy .side{padding:16px}
.mm .hierarchy .tensor{display:block;margin:10px 0}
.mm .hierarchy .tensor small{display:block}
.mm .hierarchy .open-group{background:var(--accent);height:30px;width:100%;color:#fff;margin-top:16px;overflow:hidden;text-overflow:ellipsis;display:block;padding:0 8px}
.mm .hierarchy .open-group:hover{background:#3474f5}
.mm .layer-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(28px,1fr));gap:5px}
.mm .layer-grid button{border:1px solid #393939;background:#242424;color:#dedede;height:28px;font-size:11px}
.mm .layer-grid button:hover{border-color:var(--blue);color:#fff}
.mm .parts{max-height:240px;overflow:auto;scrollbar-width:thin}
.mm .parts button{width:100%;display:flex;justify-content:space-between;gap:6px;min-height:26px;color:var(--blue);white-space:normal;text-align:left}
.mm .parts button small{font-weight:400;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:48%}
@container(max-width:630px){
.mm .viewport{grid-template-columns:minmax(0,1fr)}
.mm .hierarchy{--height:350px}
.mm .hierarchy .side{border-top:1px solid var(--line)}
.mm .hierarchy .tools input{width:50%}
}
@container(max-width:670px){
.mm .graph,.mm .workspace{grid-template-columns:minmax(0,1fr)}
.mm .graph,.mm.mola-inline .graph{--height:370px}
.mm .side,.mm .workspace .side{border-left:none;border-top:1px solid var(--line);padding:14px}
.mm .workspace .side{padding:14px 0}
.mm .tabs label{padding:0 10px}
.mm .tree .shapes{display:none}
.mm .tree .leaf,.mm .tree summary{grid-template-columns:45% 32% 23%}
.mm .legend svg{display:none}
}
"""
