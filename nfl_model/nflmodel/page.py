"""Writes the weekly page: ONE self-contained HTML file (dark, mobile-friendly, works offline).
All data is embedded as JSON; a small script draws the tables, the parlay builder and the tracker."""
import base64
import json
import math

import numpy as np
import pandas as pd

from .config import OUTPUT

LOG = OUTPUT / "pick_log.csv"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) or math.isinf(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def tracker_rows():
    """Every flagged pick (first time it was logged = the price you could have bet), with result and CLV."""
    if not LOG.exists():
        return []
    lg = pd.read_csv(LOG)
    lg = lg[lg["flag"].astype(str).str.lower() == "true"]
    if lg.empty:
        return []
    lg = lg.sort_values("logged_at").drop_duplicates(["game_id", "pick"], keep="first")
    cols = ["logged_at", "kind", "pick", "odds", "model_prob", "edge", "won", "clv"]
    if "status" in lg:
        cols.append("status")
    return _clean(lg[cols].to_dict(orient="records"))


def _img(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode() if path.exists() else ""


def render(payload):
    payload = dict(payload)
    payload["charts"] = {"games": _img(OUTPUT / "calibration_games.png"), "props": _img(OUTPUT / "calibration_props.png")}
    js = json.dumps(_clean(payload), separators=(",", ":")).replace("</", "<\\/")
    st = payload["status"]
    title = f"NFL Model — {st['season']} Week {st['week']}"
    return TEMPLATE.replace("__TITLE__", title).replace("__DATA__", js)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>__TITLE__</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--txt:#e6edf3;--mut:#8b949e;--grn:#3fb950;--red:#f85149;--yel:#d29922;--blu:#58a6ff;--pur:#bc8cff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:15px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
main{max-width:1100px;margin:0 auto;padding:12px 12px 140px}
h1{font-size:22px;margin:8px 0 2px}h2{font-size:18px;margin:28px 0 8px;padding-bottom:4px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:16px 0 6px}.mut{color:var(--mut);font-size:13px}
.banner{border-radius:10px;padding:12px 14px;margin:12px 0;font-weight:600}
.bad{background:#3d1214;border:1px solid var(--red)}.good{background:#0f2d1a;border:1px solid var(--grn)}.info{background:#0c2340;border:1px solid var(--blu);font-weight:400}
.warnb{background:#2e2207;border:1px solid var(--yel);font-weight:400}
.controls{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;position:sticky;top:0;z-index:5}
.controls label{font-size:14px;white-space:nowrap}input[type=number]{width:96px;background:#0d1117;color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:5px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;margin:12px 0}
.ghead{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;align-items:baseline}
.gname{font-size:17px;font-weight:700}.tag{display:inline-block;font-size:11px;font-weight:700;padding:2px 7px;border-radius:10px;margin-left:6px;vertical-align:middle}
.t-div{background:#272115;color:var(--yel);border:1px solid var(--yel)}
.s-PASS{color:var(--mut)}.s-LEAN{background:#2e2207;color:var(--yel)}.s-BET{background:#0f2d1a;color:var(--grn)}.s-STRONG{background:var(--grn);color:#04260f}.s-TOVERIFY{background:#3d1214;color:#ffa198}
ul.notes{margin:6px 0 4px 18px;padding:0;font-size:13px}ul.notes li{margin:2px 0}.w{color:#ffa198}.q{color:var(--mut)}
.tw{overflow-x:auto;-webkit-overflow-scrolling:touch}table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:640px}
th,td{padding:7px 6px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:12px}
td.l,th.l{text-align:left}tr.row{cursor:pointer}tr.row:hover td{background:#1c2330}tr.flag td{background:#221d0c}
tr.det td{background:#0d1117;white-space:normal;text-align:left;font-size:13px}.det ol,.det ul{margin:4px 0 6px 18px;padding:0}
.pos{color:var(--grn)}.neg{color:var(--red)}
button.add{background:#21262d;color:var(--blu);border:1px solid var(--line);border-radius:6px;padding:3px 9px;font-weight:700;cursor:pointer}
button.add.on{background:var(--blu);color:#04111f}button:disabled{opacity:.35;cursor:not-allowed}
#parlay{position:fixed;left:0;right:0;bottom:0;background:#11161d;border-top:2px solid var(--blu);z-index:9;max-height:55vh;overflow:auto}
@media (max-width:700px){.controls{position:static}#parlay{max-height:70vh}}
#parlay .inner{max-width:1100px;margin:0 auto;padding:10px 12px}#parlay summary{font-weight:700;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:8px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}.kpi b{display:block;font-size:17px}.kpi span{font-size:12px;color:var(--mut)}
.leg{display:flex;justify-content:space-between;gap:8px;font-size:13px;padding:3px 0;border-bottom:1px dashed var(--line)}
.x{background:none;border:none;color:var(--red);cursor:pointer;font-size:15px}
img{max-width:100%;border-radius:8px;border:1px solid var(--line)}
details>summary{cursor:pointer}
.bl{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--yel);border-radius:10px;padding:10px 14px;margin:12px 0}
.bl p{margin:6px 0}
.slips{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px}
.slip{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
.slip h3{margin:0 0 4px}.slip.Safest{border-top:4px solid var(--grn)}.slip.Moderate{border-top:4px solid var(--yel)}.slip.Risky{border-top:4px solid var(--red)}
.slip .big{font-size:15px;margin:6px 0}.slip ol{margin:6px 0 6px 18px;padding:0;font-size:13.5px}.slip li{margin:4px 0}
select{background:#0d1117;color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:5px}
</style></head><body><main id="app"></main>
<div id="parlay"><div class="inner" id="pbox"></div></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const S = D.status;
const st = {bank: +(localStorage.getItem('nfl_bank')||1000), hideDiv: localStorage.getItem('nfl_hidediv')==='1',
            onlyFlag: localStorage.getItem('nfl_onlyflag')==='1', legs: [], stake: 10, boost: 0, pOpen: false,
            book: (S.book_keys||[])[0] || null};
const BOOKNAME = k => (S.books||[])[(S.book_keys||[]).indexOf(k)] || k;
const legOdds = l => (l.books && Object.keys(l.books).length) ? (st.book? (l.books[st.book] ?? null) : null) : l.odds;
const $ = s => document.querySelector(s);
const pct = (x,d=1) => x==null? '—' : (x*100).toFixed(d)+'%';
const odds = o => o==null? 'n/a' : (o>0?'+':'')+Math.round(o);
const money = x => (x<0?'−$':'$')+Math.abs(x).toFixed(2);
const esc = s => String(s??'').replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const dec = o => o>0? 1+o/100 : 1+100/(-o);
const SLOTS = ['1pm ET','4pm ET','Prime time','Other windows'];
const ACTIVE = ['BET','STRONG'];

function kellyMath(p, o, cap, status){
  const b = dec(o)-1, q = 1-p, full = (b*p-q)/b, quarter = Math.max(0, full*S.kelly_fraction), cap_ = Math.min(quarter, cap);
  const active = ACTIVE.includes(status);
  const stake = active? cap_*st.bank : 0;
  const txt = `Kelly: b (profit per $1) = ${b.toFixed(3)}; full Kelly = (b·p − q)/b = (${b.toFixed(3)}×${p.toFixed(4)} − ${q.toFixed(4)})/${b.toFixed(3)} = ${(full*100).toFixed(2)}%; ` +
    `quarter-Kelly = ${(quarter*100).toFixed(2)}%; cap ${(cap*100).toFixed(0)}% → ${(cap_*100).toFixed(2)}% of $${st.bank.toFixed(0)} = ${money(cap_*st.bank)}. ` +
    (active? `Suggested stake ${money(stake)}.` : `Suggested stake $0: status is ${status} (only validated BET/STRONG picks get a stake).`);
  return {stake, txt};
}

function statusTag(s){ return s==='PASS'? '<span class="s-PASS">pass</span>' : `<span class="tag s-${s.replace(' ','')}">${s}</span>`; }

function sideRows(rows, showGame){
  let h = '';
  rows.forEach((r,i)=>{
    const id = 'd'+Math.random().toString(36).slice(2);
    const ed = r.edge==null? '—' : `<span class="${r.edge>0?'pos':'neg'}">${(r.edge*100>0?'+':'')+(r.edge*100).toFixed(1)}</span>`;
    const k = r.odds==null? {stake:0,txt:'No price — TO VERIFY.'} : kellyMath(r.model, r.odds, S.single_cap, r.status);
    const inP = st.legs.includes(r.leg);
    h += `<tr class="row ${r.status!=='PASS'?'flag':''}" onclick="tog('${id}')">` +
      (showGame? `<td class="l">${esc(r.game)}${r.div?'<span class="tag t-div">DIV</span>':''}</td>`:'') +
      `<td class="l">${esc(r.pick)}</td><td>${r.line==null?'—':r.line}</td><td>${odds(r.odds)}${r.book?`<div class="mut" style="font-size:11px">${esc(r.book)}</div>`:''}</td><td>${pct(r.breakeven)}</td><td>${pct(r.model)}</td><td>${ed}</td>` +
      `<td>${esc(r.band)} ${r.proven?'✅':'❌'}</td><td>${statusTag(r.status)}</td><td>${money(k.stake)}</td>` +
      `<td><button class="add ${inP?'on':''}" ${r.odds==null||!D.legs[r.leg]?'disabled':''} onclick="event.stopPropagation();addLeg('${r.leg}')">${inP?'✓':'+'}</button></td></tr>` +
      `<tr class="det" id="${id}" style="display:none"><td colspan="${showGame?11:10}">` +
      `<b>Key reasons</b><ol>${r.reasons.map(x=>`<li>${esc(x)}</li>`).join('')}</ol>` +
      `<b>The math</b><ul>${r.math.map(x=>`<li>${esc(x)}</li>`).join('')}<li>${esc(k.txt)}</li></ul></td></tr>`;
  });
  return h;
}
function tog(id){ const e=document.getElementById(id); e.style.display = e.style.display==='none'?'':'none'; }

function gameCard(g){
  let sides = g.sides.slice().sort((a,b)=>(b.edge??-9)-(a.edge??-9));
  if (st.onlyFlag) sides = sides.filter(s=>s.status!=='PASS');
  const w = g.weather||{};
  const wx = g.roof==='dome'||g.roof==='closed' ? 'Dome / closed roof' :
             (w.wind_mph!=null? `${w.temp_f.toFixed(0)}°F, wind ${w.wind_mph.toFixed(0)} mph, precip ${(w.precip_mm??0).toFixed(1)} mm` : `Weather: ${esc(w.wx_note||'unavailable')}`);
  const fm = g.final_margin==null? '' : `Market: ${g.home} by ${g.spread>0?'+':''}${g.spread} · Model alone: ${g.model_margin>=0?'+':''}${g.model_margin.toFixed(1)} · Final ${g.final_margin>=0?'+':''}${g.final_margin.toFixed(1)}`;
  const ft = g.total==null? '' : ` · Total: market ${g.total}, model ${g.model_total.toFixed(1)}, final ${g.final_total.toFixed(1)}`;
  return `<div class="card"><div class="ghead"><div class="gname">${g.away} @ ${g.home}${g.div?'<span class="tag t-div">DIVISION</span>':''}</div>` +
   `<div class="mut">${esc(g.kickoff)}</div></div><div class="mut">${fm}${ft}</div><div class="mut">${wx}</div>` +
   `<ul class="notes">${g.qb_notes.map(x=>`<li class="q">${esc(x)}</li>`).join('')}${g.inj_notes.map(x=>`<li>${esc(x)}</li>`).join('')}` +
   `${g.warnings.map(x=>`<li class="w">⚠ ${esc(x)}</li>`).join('')}</ul>` +
   (sides.length? `<div class="tw"><table><tr><th class="l">Pick</th><th>Line</th><th>Best odds</th><th>Break-even</th><th>Model</th><th>Edge (pts)</th><th>Band</th><th>Status</th><th>Stake</th><th>Parlay</th></tr>${sideRows(sides,false)}</table></div>`
                 : '<div class="mut">No flagged sides in this game.</div>') + `</div>`;
}

function render(){
  const bt = D.backtest, g2 = bt.games_gate2;
  let h = `<h1>NFL Model — ${S.season} Week ${S.week}</h1><div class="mut">Generated ${esc(S.generated)} · Lines: ${esc(S.line_source)}</div>`;
  h += S.games_edge ? `<div class="banner good">GAMES: validation passed — flagged, data-complete sides are shown as BETS.</div>` :
    `<div class="banner bad">NO EDGE FOUND. In the 2019-2025 backtest this model did not beat the closing line: only ${g2.bets} flagged bets (300+ needed) and it was no more accurate than the market (Brier ${bt.games_brier.model_brier.toFixed(4)} vs market ${bt.games_brier.market_brier.toFixed(4)}). Everything flagged below is a LEAN, not a bet, and gets a $0 stake.</div>`;
  h += `<div class="banner info">PROPS are leans only until 300+ logged prop picks show positive closing-line value (now ${S.gate_live_props.bets}). Free data has no historical prop prices, so props are proven calibrated but not proven profitable.</div>`;
  h += `<div class="bl"><b>The bottom line, in plain English</b>${S.bottom_line.map(x=>`<p>${esc(x)}</p>`).join('')}</div>`;
  (S.api_notes||[]).forEach(n=>{ h += `<div class="banner warnb">⚠ ${esc(n)}</div>`; });
  h += howTo() + slipsHtml();
  if (!S.live) h += `<div class="banner warnb">No live sportsbook prices (add your Odds API key to the .env file). Every flagged side is marked TO VERIFY and excluded, and props can't be priced.</div>`;
  if (!S.injury_report) h += `<div class="banner warnb">This week's injury report isn't published yet — flagged sides are TO VERIFY.</div>`;
  h += `<div class="controls"><label>Bankroll $ <input type="number" id="bank" value="${st.bank}" min="0" step="50"></label>` +
       `<label><input type="checkbox" id="hidediv" ${st.hideDiv?'checked':''}> Hide division games</label>` +
       `<label><input type="checkbox" id="onlyflag" ${st.onlyFlag?'checked':''}> Only flagged sides</label>` +
       `<span class="mut">Tap any row for reasons and the full math.</span></div>`;
  const games = D.games.filter(g=>!(st.hideDiv && g.div));
  SLOTS.forEach(sl=>{
    const gs = games.filter(g=>g.slot===sl);
    if (!gs.length) return;
    h += `<h2>${sl} <span class="mut">(${gs.length} game${gs.length>1?'s':''})</span></h2>` + gs.map(gameCard).join('');
  });
  // props
  let props = D.props.filter(p=>!(st.hideDiv && p.div));
  if (st.onlyFlag) props = props.filter(p=>p.status!=='PASS');
  props.sort((a,b)=>b.edge-a.edge);
  h += `<h2>Player props</h2>`;
  if (props.length) {
    h += `<div class="tw"><table><tr><th class="l">Game</th><th class="l">Pick</th><th>Line</th><th>Best odds</th><th>Break-even</th><th>Model</th><th>Edge (pts)</th><th>Band</th><th>Status</th><th>Stake</th><th>Parlay</th></tr>${sideRows(props.slice(0,250),true)}</table></div>`;
  } else h += `<p class="mut">No priced props: ${S.live? 'no prop lines were posted for these players.' : 'no live odds (no Odds API key).'} No lines were guessed.</p>`;
  if (D.most_pass_yds.length) {
    h += `<h3>Most passing yards in the game (QB vs QB, same simulations)</h3><div class="tw"><table><tr><th class="l">Game</th><th class="l">QB</th><th>Chance</th><th class="l">QB</th><th>Chance</th></tr>` +
      D.most_pass_yds.map(m=>`<tr><td class="l">${esc(m.game)}</td><td class="l">${esc(m.qb_a)}</td><td>${pct(m.p_a)}</td><td class="l">${esc(m.qb_b)}</td><td>${pct(m.p_b)}</td></tr>`).join('') + `</table></div>` +
      `<p class="mut">No line is posted for these, so there is no edge to show — compare to the book's price yourself: break-even for −110 is 52.4%.</p>`;
  }
  const mp = D.missing_props.filter(p=>!(st.hideDiv && p.div));
  if (mp.length) {
    h += `<details><summary>${mp.filter(p=>p.stat!=='anytime_td').length} yardage/reception projections skipped (no posted line)</summary><div class="tw"><table><tr><th class="l">Game</th><th class="l">Player</th><th class="l">Stat</th><th>Median</th><th>10th pct</th><th>90th pct</th><th class="l">Why skipped</th></tr>` +
      mp.filter(p=>p.stat!=='anytime_td').map(p=>`<tr><td class="l">${esc(p.game)}</td><td class="l">${esc(p.player)} (${p.pos})</td><td class="l">${p.stat.replace('_',' ')}</td><td>${p.proj_median.toFixed(p.stat==='receptions'?1:0)}</td><td>${p.p10.toFixed(0)}</td><td>${p.p90.toFixed(0)}</td><td class="l mut">${esc(p.reason)}</td></tr>`).join('') + `</table></div></details>`;
    const sc = mp.filter(p=>p.stat==='anytime_td').sort((a,b)=>b.p_anytime-a.p_anytime);
    if (sc.length) h += `<details><summary>Scoring projections: anytime / first / 2+ TDs (${sc.length} players, no posted line — skipped)</summary><div class="tw"><table><tr><th class="l">Game</th><th class="l">Player</th><th>Anytime TD</th><th>First TD</th><th>2+ TDs</th><th>Fair price (anytime)</th></tr>` +
      sc.map(p=>`<tr><td class="l">${esc(p.game)}</td><td class="l">${esc(p.player)} (${p.pos})</td><td>${pct(p.p_anytime)}</td><td>${pct(p.p_first)}</td><td>${pct(p.p_two)}</td><td>${odds(p.p_anytime>=0.5? -100*p.p_anytime/(1-p.p_anytime) : 100*(1-p.p_anytime)/p.p_anytime)}</td></tr>`).join('') +
      `</table></div><p class="mut">"Fair price" = the odds where the model's chance and the price break even. A book paying MORE than this (e.g. +200 when fair is +150) is the direction of value, once the model is proven.</p></details>`;
  }
  h += trackerHtml() + validationHtml();
  $('#app').innerHTML = h;
  $('#bank').onchange = e=>{ const v = Math.max(0, +e.target.value||0); if (v===st.bank) return; st.bank = v; localStorage.setItem('nfl_bank', v); setTimeout(render); };
  $('#hidediv').onchange = e=>{ st.hideDiv = e.target.checked; localStorage.setItem('nfl_hidediv', st.hideDiv?'1':'0'); render(); };
  $('#onlyflag').onchange = e=>{ st.onlyFlag = e.target.checked; localStorage.setItem('nfl_onlyflag', st.onlyFlag?'1':'0'); render(); };
  parlay();
}

function howTo(){
  return `<details class="card"><summary><b>How to read this page (plain English)</b></summary>
  <p><b>Break-even</b>: how often a bet has to win just to not lose money at that price. −110 needs 52.4%. +200 needs 33.3%.</p>
  <p><b>Model</b>: how often our model thinks it wins. <b>Edge</b> = model minus break-even. +5 means the model thinks it wins 5 more times per 100 than the price needs.</p>
  <p><b>Status</b>: PASS = doesn't meet your rules. LEAN = meets your rules but the model isn't proven yet, so $0. BET / STRONG = only once the model proves itself. TO VERIFY = something couldn't be checked (price, injuries, weather), so it's left out.</p>
  <p><b>Band ✅/❌</b>: whether picks at that confidence level actually came true about as often as predicted in testing.</p>
  <p><b>Best odds</b>: the better price between ${esc((S.books||[]).join(' and '))} for that exact line. Always check the app before betting; prices move.</p>
  <p><b>Slips</b>: Safest / Moderate / Risky combinations from different games, priced at one book (a slip has to be placed at one book).</p></details>`;
}

function slipsHtml(){
  let h = `<h2>Slip ideas: Safest · Moderate · Risky</h2><p class="mut">Built from legs that clear your rules (edge +3 or more and at least 55%; the Risky slip allows one long shot). Each leg is from a different game so the book pays a normal parlay. ${S.games_edge? '' : '<b>The model is not proven, so the suggested stake is $0. These are ideas, not advice to bet.</b>'}</p><div class="slips">`;
  (D.slips||[]).forEach((s,i)=>{
    if (s.empty){ h += `<div class="slip ${s.tier}"><h3>${s.tier}</h3><div class="mut">${esc(s.plain)}</div><p>${esc(s.why)}</p></div>`; return; }
    const tenX = Math.round(s.p_all*10), profit = s.payout-10;
    const oneIn = s.p_all>0? Math.round(1/s.p_all) : 0;
    h += `<div class="slip ${s.tier}"><h3>${s.tier} — ${esc(s.book)}</h3><div class="mut">${esc(s.plain)}</div><ol>` +
      s.legs.map(l=>`<li><b>${esc(l.pick)}</b> (${odds(l.odds)}) · <span class="mut">${esc(l.game)} · model ${pct(l.model)}</span><br><span class="mut">Why: ${esc(l.reason)}</span></li>`).join('') +
      `</ol><div class="big">Hits about <b>${tenX>=1? tenX+' in 10' : '1 in '+oneIn}</b> times (${pct(s.p_all)}).</div>` +
      `<div class="big">$10 pays <b>${money(s.payout)}</b> back (${money(profit)} profit) at ${esc(s.book)}.</div>` +
      `<div class="big">Model's average result: <b class="${s.ev>0?'pos':'neg'}">${s.ev>=0?'+':''}${money(s.ev)}</b> per $10.</div>` +
      `<div class="mut">Plain truth: ${s.p_all>=0.5? 'This loses about '+(10-tenX)+' times in 10 — "safest" still loses.' : 'Most weeks this loses the whole stake.'} ` +
      `${S.games_edge? '' : 'The model has no proven edge, so the suggested stake is $0. If you play it for fun, your cap is 1% of bankroll ('+money(st.bank*S.parlay_cap)+').'}</div>` +
      `<p><button class="add" onclick="loadSlip(${i})">Open in parlay builder</button></p></div>`;
  });
  return h + `</div>`;
}
function loadSlip(i){ const s = D.slips[i]; st.legs = s.legs.map(l=>l.leg); const k = (S.book_keys||[])[(S.books||[]).indexOf(s.book)]; if (k) st.book = k; st.pOpen = true; render(); }

function trackerHtml(){
  const T = D.tracker || [];
  let h = `<h2>Season tracker</h2>`;
  if (!T.length) return h + `<p class="mut">No flagged picks logged yet. Every flagged pick (bet, lean or to-verify) is logged at the price first seen; run <code>python run_weekly.py --grade</code> after games to fill results and closing-line value.</p>`;
  let units=0, n=0, clvSum=0, clvN=0, rows='';
  T.forEach(t=>{
    let res='pending';
    if (t.won===1){ units += dec(t.odds)-1; n++; res='won'; } else if (t.won===0){ units -= 1; n++; res='lost'; }
    if (t.clv!=null){ clvSum += t.clv; clvN++; }
    rows += `<tr><td class="l">${esc(String(t.logged_at).slice(0,10))}</td><td class="l">${esc(t.pick)}</td><td>${odds(t.odds)}</td><td>${statusTag(t.status||'LEAN')}</td><td>${pct(t.model_prob)}</td><td>${res}</td>` +
      `<td>${n? ((units/n*100).toFixed(1)+'%') : '—'}</td><td>${t.clv==null?'—':(t.clv*100).toFixed(2)}</td><td>${clvN? (clvSum/clvN*100).toFixed(2) : '—'}</td></tr>`;
  });
  h += `<div class="grid"><div class="kpi"><b>${T.length}</b><span>flagged picks logged</span></div><div class="kpi"><b>${n}</b><span>graded</span></div>` +
       `<div class="kpi"><b>${n?(units>=0?'+':'')+units.toFixed(2)+'u':'—'}</b><span>units (1u each)</span></div><div class="kpi"><b>${n?(units/n*100).toFixed(1)+'%':'—'}</b><span>running ROI</span></div>` +
       `<div class="kpi"><b>${clvN?(clvSum/clvN*100).toFixed(2)+' pts':'—'}</b><span>running CLV (${clvN} graded)</span></div></div>`;
  return h + `<div class="tw"><table><tr><th class="l">Logged</th><th class="l">Pick</th><th>Odds</th><th>Status</th><th>Model</th><th>Result</th><th>Running ROI</th><th>CLV (pts)</th><th>Running CLV</th></tr>${rows}</table></div>`;
}

function validationHtml(){
  const b = D.backtest;
  const sumRows = b.games_summary.map(s=>`<tr><td class="l">${esc(s.strategy)}</td><td>${s.bets.toLocaleString()}</td><td>${pct(s.win_rate)}</td><td>${pct(s.roi)}</td><td>${s.max_losing_streak??'—'}</td><td>${s.brier==null?'—':s.brier.toFixed(4)}</td></tr>`).join('');
  const cal = c => `<div class="tw"><table><tr><th class="l">Band</th><th>Bets</th><th>Predicted</th><th>Actual</th><th>Proven?</th></tr>` +
     c.map(r=>`<tr><td class="l">${r.bucket}</td><td>${r.bets.toLocaleString()}</td><td>${pct(r.predicted)}</td><td>${pct(r.actual)}</td><td>${r.proven?'✅':'❌'}</td></tr>`).join('') + `</table></div>`;
  const ps = b.props_by_stat.map(s=>`<tr><td class="l">${s.stat}</td><td>${s.props.toLocaleString()}</td><td>${s.model_brier.toFixed(4)}</td><td>${s.naive_brier.toFixed(4)}</td><td>${s.coin_brier==null?'—':s.coin_brier.toFixed(4)}</td></tr>`).join('');
  return `<h2>Validation (walk-forward 2019-2025)</h2><details><summary>Show the backtest scorecard, calibration and charts</summary>` +
    `<h3>Games — win rate, ROI at real posted odds, losing streak, Brier</h3><div class="tw"><table><tr><th class="l">Strategy</th><th>Bets</th><th>Win %</th><th>ROI</th><th>Max losing streak</th><th>Brier</th></tr>${sumRows}</table></div>` +
    `<p class="mut">Gate 2 (beat the closing number): ${b.games_gate2.bets} flagged bets, ${(b.games_gate2.beat_close*100).toFixed(1)} pts better than the closing no-vig price ± ${(b.games_gate2.std_error*100).toFixed(1)}. Needs 300+ bets → ${b.games_gate2.edge_found?'PASS':'NO EDGE FOUND'}.</p>` +
    `<h3>Game calibration</h3>${cal(b.games_calibration)}${D.charts.games?`<img src="${D.charts.games}" alt="game calibration chart">`:''}` +
    `<h3>Prop calibration (proxy lines)</h3>${cal(b.props_calibration)}${D.charts.props?`<img src="${D.charts.props}" alt="prop calibration chart">`:''}` +
    (b.props_scoring_calibration? `<h3>Scoring props calibration (anytime / first / 2+ TDs)</h3>${cal(b.props_scoring_calibration)}` : '') +
    `<h3>Props — Brier vs baselines (lower is better)</h3><div class="tw"><table><tr><th class="l">Stat</th><th>Props</th><th>Model</th><th>Naive (recent games)</th><th>Coin flip</th></tr>${ps}</table></div></details>`;
}

// ---------------- parlay builder
function bookPicker(){
  if (!(S.book_keys||[]).length || !S.live) return `<div class="mut">Prices: nflverse consensus (no live book prices) — TO VERIFY.</div>`;
  return `<div style="margin:6px 0">Price this slip at: <select id="pbook">${S.book_keys.map(k=>`<option value="${k}" ${k===st.book?'selected':''}>${esc(BOOKNAME(k))}</option>`).join('')}</select> <span class="mut">(a parlay has to be placed at one book)</span></div>`;
}
function wireBook(){ const e = $('#pbook'); if (e) e.onchange = ev=>{ st.book = ev.target.value; setTimeout(parlay); }; }
const BITS = {};
function bitsOf(b64){ if (BITS[b64]) return BITS[b64]; const s = atob(b64), a = new Uint8Array(s.length); for (let i=0;i<s.length;i++) a[i]=s.charCodeAt(i); return BITS[b64]=a; }
const bit = (a,i) => (a[i>>3] >> (7-(i&7))) & 1;
function addLeg(id){ const i = st.legs.indexOf(id); if (i>=0) st.legs.splice(i,1); else st.legs.push(id); render(); }

function parlay(){
  const box = $('#pbox');
  if (!st.legs.length){ box.innerHTML = `<div class="mut">Parlay builder: tap <b>+</b> on any priced row to add a leg.</div>`; return; }
  const allLegs = st.legs.map(id=>({id, ...D.legs[id], W:bitsOf(D.legs[id].w), P:bitsOf(D.legs[id].p)}));
  allLegs.forEach(l=>{ l.o = legOdds(l); });
  const missing = allLegs.filter(l=>l.o==null), legs = allLegs.filter(l=>l.o!=null);
  if (!legs.length){ box.innerHTML = bookPicker() + `<div class="mut">None of these legs are offered at ${esc(BOOKNAME(st.book))} at this line. <button class="add" onclick="st.legs=[];render()">Clear</button></div>`; wireBook(); return; }
  const N = S.parlay_sims, stake = st.stake, boost = st.boost/100;
  let allWin=0, noLoss=0, ev=0; const marg = legs.map(()=>0);
  for (let i=0;i<N;i++){
    let lost=false, d=1, any=false;
    legs.forEach((l,j)=>{ const w=bit(l.W,i), p=bit(l.P,i); if (w) marg[j]++; if (lost) return; if (!w && !p){ lost=true; return; } if (w){ d*=dec(l.o); any=true; } });
    if (lost) ev -= stake; else if (any){ noLoss++; ev += stake*(d-1)*(1+boost);}
    let aw=true; legs.forEach(l=>{ if(!bit(l.W,i)) aw=false; }); if (aw) allWin++;
  }
  const pAll = allWin/N, pCash = noLoss/N, indep = marg.reduce((a,m)=>a*m/N,1);
  const D_ = legs.reduce((a,l)=>a*dec(l.o),1), profitMult = (D_-1)*(1+boost);
  const payout = stake*(1+profitMult), evd = ev/N, be = 1/(1+profitMult);
  const games = new Set(legs.map(l=>l.game)), sameGame = games.size < legs.length;
  const statuses = legs.map(l=>l.id).map(id=>{ for (const g of D.games) for (const s of g.sides) if (s.leg===id) return s.status; for (const p of D.props) if (p.leg===id) return p.status; return 'PASS'; });
  const allValid = statuses.every(s=>ACTIVE.includes(s));
  const q = 1-pAll, full = (profitMult*pAll - q)/profitMult, quarter = Math.max(0, full*S.kelly_fraction), capped = Math.min(quarter, S.parlay_cap);
  const sugg = allValid && evd>0 ? capped*st.bank : 0;
  box.innerHTML = `<details id="pdet" ${st.pOpen?'open':''}><summary>Parlay: ${legs.length} leg${legs.length>1?'s':''} · true chance ${pct(pAll)} · EV ${money(evd)}${sameGame?' · same-game correlation included':''} <span class="mut">(tap to ${st.pOpen?'close':'open'})</span></summary>` +
    bookPicker() + legs.map((l,j)=>`<div class="leg"><span>${esc(l.label)} (${odds(l.o)}) <span class="mut">model ${pct(marg[j]/N)} · ${statusTag(statuses[j])}</span></span><button class="x" onclick="addLeg('${l.id}')">✕</button></div>`).join('') +
    missing.map(l=>`<div class="leg w"><span>⚠ ${esc(l.label)}: not offered at ${esc(BOOKNAME(st.book))} at this line — left out</span><button class="x" onclick="addLeg('${l.id}')">✕</button></div>`).join('') +
    `<div class="controls" style="position:static;margin-top:8px"><label>Stake $ <input type="number" id="pstake" value="${stake}" min="0" step="5"></label>` +
    `<label>Profit boost % <input type="number" id="pboost" value="${st.boost}" min="0" step="5"></label><button class="add" onclick="st.legs=[];render()">Clear</button></div>` +
    `<div class="grid"><div class="kpi"><b>${pct(pAll)}</b><span>true chance all legs win</span></div><div class="kpi"><b>${pct(indep)}</b><span>if legs were independent (wrong for same game)</span></div>` +
    `<div class="kpi"><b>${odds(D_>=2? (D_-1)*100 : -100/(D_-1))}</b><span>book parlay odds (decimal ${D_.toFixed(2)})</span></div>` +
    `<div class="kpi"><b>${money(payout)}</b><span>total payout if all win${boost?` (with ${st.boost}% boost)`:''}</span></div>` +
    `<div class="kpi"><b>${pct(be)}</b><span>break-even chance</span></div><div class="kpi"><b class="${evd>0?'pos':'neg'}">${money(evd)}</b><span>expected value on ${money(stake)}</span></div>` +
    `<div class="kpi"><b>${money(sugg)}</b><span>suggested stake (¼-Kelly, max 1%)</span></div></div>` +
    `<details><summary class="mut">Show the parlay math</summary><ul class="mut">` +
    `<li>Decimal odds multiply: ${legs.map(l=>dec(l.o).toFixed(3)).join(' × ')} = ${D_.toFixed(3)}. Profit per $1 = ${(D_-1).toFixed(3)}${boost?`; with a ${st.boost}% profit boost: ${(D_-1).toFixed(3)} × ${(1+boost).toFixed(2)} = ${profitMult.toFixed(3)}`:''}.</li>` +
    `<li>Payout = ${money(stake)} × (1 + ${profitMult.toFixed(3)}) = ${money(payout)}. Break-even = 1/(1 + ${profitMult.toFixed(3)}) = ${pct(be,2)}.</li>` +
    (sameGame? `<li><b>Same-game legs:</b> ${esc(BOOKNAME(st.book))} prices same-game parlays with its own correlation adjustment, usually LOWER than multiplying the odds. Check the payout in the app; if it's lower, the real break-even is higher than shown.</li>` : '') +
    `<li>True chance: in ${N.toLocaleString()} simulated games, all legs won together ${allWin.toLocaleString()} times = ${pct(pAll,2)}; with pushes counted as dropped legs the ticket cashes ${pct(pCash,2)}. Same-game legs come from the same simulated game, so they move together.</li>` +
    `<li>Expected value = average result over every simulation (lose ${money(stake)}, push $0, or win the boosted profit; pushed legs drop out) = ${money(evd)} (${(evd/stake*100).toFixed(1)}% of stake).</li>` +
    `<li>Kelly: full = (b·p − q)/b = (${profitMult.toFixed(3)}×${pAll.toFixed(4)} − ${q.toFixed(4)})/${profitMult.toFixed(3)} = ${(full*100).toFixed(2)}%; ¼ = ${(quarter*100).toFixed(2)}%; cap 1% → ${(capped*100).toFixed(2)}% of $${st.bank}. ` +
    `${allValid? (evd>0? '' : 'EV is negative → $0.') : 'Stake $0: at least one leg is not a validated BET.'}</li></ul></details></details>`;
  wireBook();
  $('#pdet').ontoggle = e=>{ if (st.pOpen !== e.target.open){ st.pOpen = e.target.open; parlay(); } };
  $('#pstake').onchange = e=>{ const v = Math.max(0,+e.target.value||0); if (v===st.stake) return; st.stake = v; setTimeout(parlay); };
  $('#pboost').onchange = e=>{ const v = Math.max(0,+e.target.value||0); if (v===st.boost) return; st.boost = v; setTimeout(parlay); };
}
render();
</script></body></html>
"""
