#!/usr/bin/env python3
"""Build the local Phase 1E TRAIN/VALIDATION temporal-annotation UI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temporal_annotation_common import (  # noqa: E402
    load_annotation_samples,
    sha256_file,
    wav_header_duration,
)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>MiniWakeWord · Phase 1E temporal annotation</title>
  <style>
    :root { color-scheme: light; --ink:#162033; --muted:#667085; --line:#d7dce5; --blue:#2457d6; --pale:#f5f7fb; --warn:#9a5b00; --bad:#b42318; --good:#11734b; }
    * { box-sizing:border-box; }
    body { margin:0; font:14px/1.35 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:var(--ink); background:#eef1f6; }
    header { position:sticky; top:0; z-index:20; padding:12px 18px; border-bottom:1px solid var(--line); background:rgba(255,255,255,.97); box-shadow:0 2px 12px rgba(17,24,39,.08); }
    h1 { margin:0 0 5px; font-size:19px; }
    .instruction { margin:0 0 10px; color:#344054; }
    .toolbar,.summary { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
    .summary { margin-bottom:9px; font-variant-numeric:tabular-nums; }
    .pill { padding:4px 8px; border:1px solid var(--line); border-radius:999px; background:var(--pale); }
    button,select,input,textarea { font:inherit; }
    button,select { min-height:32px; padding:5px 9px; border:1px solid #b8c0ce; border-radius:7px; background:#fff; color:var(--ink); cursor:pointer; }
    button:hover { border-color:var(--blue); }
    .primary { color:#fff; border-color:var(--blue); background:var(--blue); font-weight:650; }
    #storage-state { color:var(--muted); }
    main { width:min(1180px,100%); margin:0 auto; padding:12px; }
    .sample { scroll-margin-top:145px; display:grid; grid-template-columns:minmax(245px,1fr) minmax(330px,1.6fr); gap:12px; margin-bottom:10px; padding:12px; border:1px solid var(--line); border-radius:10px; background:#fff; }
    .sample.active { outline:2px solid #9bb5ff; }
    .sample.invalid-card { border-color:#e08b84; }
    .meta { min-width:0; }
    .heading { display:flex; gap:7px; align-items:center; margin-bottom:5px; }
    .number { min-width:28px; font-size:17px; font-weight:750; }
    .split { padding:2px 7px; border-radius:999px; background:#e9efff; color:#1d46ad; font-size:12px; font-weight:750; }
    .id { overflow-wrap:anywhere; color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }
    .transcript { margin:7px 0 4px; font-size:16px; font-weight:650; }
    .duration { color:var(--muted); }
    audio { width:100%; height:38px; margin-bottom:7px; }
    .play-row,.time-row,.status-row { display:flex; gap:7px; align-items:center; flex-wrap:wrap; }
    .play-row { margin-bottom:8px; }
    .clock { min-width:72px; font-variant-numeric:tabular-nums; font-weight:650; }
    .time-row label { display:flex; align-items:center; gap:4px; }
    .time-row input { width:94px; min-height:32px; padding:5px 7px; border:1px solid #b8c0ce; border-radius:6px; font-variant-numeric:tabular-nums; }
    .computed { min-width:115px; font-variant-numeric:tabular-nums; }
    .message { min-height:19px; margin:5px 0; color:var(--muted); }
    .message.warn { color:var(--warn); font-weight:650; }
    .message.error { color:var(--bad); font-weight:650; }
    .status-row { padding-top:4px; border-top:1px solid #eceff4; }
    .status-row label { cursor:pointer; white-space:nowrap; }
    textarea { width:100%; min-height:42px; margin-top:7px; padding:6px 8px; resize:vertical; border:1px solid #b8c0ce; border-radius:6px; }
    .empty { display:none; padding:30px; text-align:center; color:var(--muted); }
    @media (max-width:760px) { header { position:static; } .sample { grid-template-columns:1fr; scroll-margin-top:10px; } }
  </style>
</head>
<body>
<header>
  <h1>Phase 1E · ручные границы слова «Алиса»</h1>
  <p class="instruction">Поставьте START на начале акустического произнесения слова и END на его конце; паузу после слова не включайте. Если граница неточна — выберите UNCERTAIN. Автоматической коррекции timestamps нет.</p>
  <div class="summary" aria-live="polite">
    <span class="pill"><strong id="reviewed">Reviewed 0 / 84</strong></span>
    <span class="pill">LABELED <strong id="count-labeled">0</strong></span>
    <span class="pill">UNCERTAIN <strong id="count-uncertain">0</strong></span>
    <span class="pill">INVALID <strong id="count-invalid">0</strong></span>
    <span class="pill">UNREVIEWED <strong id="count-unreviewed">84</strong></span>
  </div>
  <div class="toolbar">
    <button id="next" class="primary" type="button">NEXT UNREVIEWED</button>
    <button id="export" type="button">Export CSV</button>
    <label>Показать <select id="filter"><option value="ALL">ALL</option><option value="UNREVIEWED">UNREVIEWED</option><option value="TRAIN">TRAIN</option><option value="VALIDATION">VALIDATION</option></select></label>
    <span id="storage-state">Progress: localStorage</span>
  </div>
</header>
<main id="samples"></main>
<div id="empty" class="empty">Нет записей для выбранного фильтра.</div>
<script>
"use strict";
const SAMPLES = __SAMPLES_JSON__;
const STORAGE_KEY = "miniwakeword_phase1e_temporal_annotations_v1";
const STATUSES = ["UNREVIEWED", "LABELED", "UNCERTAIN", "INVALID"];
const state = Object.create(null);
let activeIndex = -1;

function blankState() { return { start:"", end:"", status:"UNREVIEWED", comment:"" }; }
function finiteNumber(value) { const number = Number(value); return value !== "" && Number.isFinite(number) ? number : null; }
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]); }
function csvCell(value) { const text=String(value ?? ""); return /[",\r\n]/.test(text) ? '"'+text.replaceAll('"','""')+'"' : text; }
function fmt(value) { return Number(value).toFixed(3); }

function loadProgress() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    for (const sample of SAMPLES) {
      const value = saved[sample.utterance_id];
      state[sample.utterance_id] = value && STATUSES.includes(value.status)
        ? { start:String(value.start ?? ""), end:String(value.end ?? ""), status:value.status, comment:String(value.comment ?? "") }
        : blankState();
    }
  } catch (error) {
    for (const sample of SAMPLES) state[sample.utterance_id] = blankState();
    document.getElementById("storage-state").textContent = "localStorage недоступен: " + error.message;
  }
}

function saveProgress() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); document.getElementById("storage-state").textContent="Progress saved locally"; }
  catch (error) { document.getElementById("storage-state").textContent="Не удалось сохранить: "+error.message; }
}

function bounds(sample, value) {
  const start=finiteNumber(value.start), end=finiteNumber(value.end), duration=Number(sample.audio_duration_sec);
  if (start === null && end === null) return { valid:false, empty:true, message:"Границы ещё не заданы." };
  if (start === null || end === null) return { valid:false, empty:false, message:"Нужны обе границы START и END." };
  if (!(0 <= start && start < end && end <= duration)) return { valid:false, empty:false, message:`Ошибка: требуется 0 ≤ START < END ≤ ${duration.toFixed(3)} s.` };
  const keywordDuration=end-start;
  if (keywordDuration < 0.2 || keywordDuration > 1.2) return { valid:true, empty:false, duration:keywordDuration, message:`Warning: длительность ${keywordDuration.toFixed(3)} s вне sanity range 0.2–1.2 s.` };
  return { valid:true, empty:false, duration:keywordDuration, message:"Границы валидны." };
}

function render() {
  const host=document.getElementById("samples");
  host.innerHTML=SAMPLES.map((sample,index) => {
    const value=state[sample.utterance_id];
    return `<article class="sample" id="sample-${index}" data-index="${index}" data-split="${sample.split}">
      <section class="meta"><div class="heading"><span class="number">${sample.sample_number}</span><span class="split">${sample.split}</span></div>
      <div class="id">${escapeHtml(sample.utterance_id)}</div><div class="transcript">${escapeHtml(sample.transcription)}</div>
      <div class="duration">Audio duration: ${Number(sample.audio_duration_sec).toFixed(6)} s · ${escapeHtml(sample.audio_filename)}</div></section>
      <section><audio controls preload="metadata" src="${escapeHtml(sample.audio_filename)}"></audio>
      <div class="play-row"><span class="clock">0.000 s</span><label>Speed <select class="speed"><option value="0.75">0.75×</option><option value="1" selected>1.0×</option><option value="1.25">1.25×</option></select></label></div>
      <div class="time-row"><button class="set-start" type="button">SET START</button><label>start <input class="start" type="number" min="0" max="${sample.audio_duration_sec}" step="0.001" value="${escapeHtml(value.start)}"></label>
      <button class="set-end" type="button">SET END</button><label>end <input class="end" type="number" min="0" max="${sample.audio_duration_sec}" step="0.001" value="${escapeHtml(value.end)}"></label>
      <button class="clear" type="button">CLEAR</button><span class="computed">keyword: —</span></div>
      <div class="message"></div><div class="status-row">${STATUSES.map(status => `<label><input type="radio" name="status-${index}" value="${status}" ${value.status===status?"checked":""}> ${status}</label>`).join("")}</div>
      <textarea class="comment" placeholder="Comment (optional)">${escapeHtml(value.comment)}</textarea></section></article>`;
  }).join("");
  wireCards(); updateAll();
}

function wireCards() {
  document.querySelectorAll(".sample").forEach(card => {
    const index=Number(card.dataset.index), sample=SAMPLES[index], value=state[sample.utterance_id];
    const audio=card.querySelector("audio"), start=card.querySelector(".start"), end=card.querySelector(".end");
    card.addEventListener("pointerdown",()=>setActive(index));
    audio.addEventListener("play",()=>{ document.querySelectorAll("audio").forEach(other=>{if(other!==audio) other.pause();}); setActive(index); });
    audio.addEventListener("timeupdate",()=>card.querySelector(".clock").textContent=fmt(audio.currentTime)+" s");
    audio.addEventListener("loadedmetadata",()=>{ if(Math.abs(audio.duration-sample.audio_duration_sec)>0.002){card.classList.add("invalid-card"); card.querySelector(".message").textContent="Audio metadata duration mismatch.";} });
    card.querySelector(".speed").addEventListener("change",event=>audio.playbackRate=Number(event.target.value));
    card.querySelector(".set-start").addEventListener("click",()=>{ start.value=fmt(audio.currentTime); value.start=start.value; changed(card,sample,value); });
    card.querySelector(".set-end").addEventListener("click",()=>{ end.value=fmt(audio.currentTime); value.end=end.value; changed(card,sample,value); });
    card.querySelector(".clear").addEventListener("click",()=>{ start.value=""; end.value=""; value.start=""; value.end=""; value.status="UNREVIEWED"; card.querySelector('input[value="UNREVIEWED"]').checked=true; changed(card,sample,value); });
    start.addEventListener("input",()=>{value.start=start.value; changed(card,sample,value);});
    end.addEventListener("input",()=>{value.end=end.value; changed(card,sample,value);});
    card.querySelectorAll('input[type="radio"]').forEach(input=>input.addEventListener("change",()=>{value.status=input.value; changed(card,sample,value);}));
    card.querySelector(".comment").addEventListener("input",event=>{value.comment=event.target.value; saveProgress();});
  });
}

function setActive(index) { activeIndex=index; document.querySelectorAll(".sample").forEach((card,i)=>card.classList.toggle("active",i===index)); }
function changed(card,sample,value) { updateCard(card,sample,value); updateSummary(); saveProgress(); applyFilter(); }
function updateCard(card,sample,value) {
  const result=bounds(sample,value), message=card.querySelector(".message"), computed=card.querySelector(".computed");
  computed.textContent=result.valid ? `keyword: ${result.duration.toFixed(3)} s` : "keyword: —";
  message.textContent=result.message;
  message.className="message" + (!result.valid&&!result.empty?" error":result.valid&&(result.duration<.2||result.duration>1.2)?" warn":"");
  const statusNeedsBounds=value.status==="LABELED"||value.status==="UNCERTAIN";
  card.classList.toggle("invalid-card",statusNeedsBounds&&!result.valid);
}
function updateAll() { document.querySelectorAll(".sample").forEach((card,i)=>updateCard(card,SAMPLES[i],state[SAMPLES[i].utterance_id])); updateSummary(); applyFilter(); }
function updateSummary() {
  const counts=Object.fromEntries(STATUSES.map(status=>[status,0]));
  for(const sample of SAMPLES) counts[state[sample.utterance_id].status]++;
  document.getElementById("reviewed").textContent=`Reviewed ${SAMPLES.length-counts.UNREVIEWED} / ${SAMPLES.length}`;
  for(const status of STATUSES) document.getElementById("count-"+status.toLowerCase()).textContent=counts[status];
}
function applyFilter() {
  const filter=document.getElementById("filter").value; let visible=0;
  document.querySelectorAll(".sample").forEach((card,index)=>{const sample=SAMPLES[index], show=filter==="ALL"||sample.split===filter||state[sample.utterance_id].status===filter; card.hidden=!show; if(show) visible++;});
  document.getElementById("empty").style.display=visible?"none":"block";
}
function nextUnreviewed() {
  for(let step=1;step<=SAMPLES.length;step++){const index=(activeIndex+step+SAMPLES.length)%SAMPLES.length, sample=SAMPLES[index]; if(state[sample.utterance_id].status==="UNREVIEWED"){
    document.getElementById("filter").value="ALL"; applyFilter(); const card=document.getElementById("sample-"+index); setActive(index); card.scrollIntoView({behavior:"smooth",block:"center"}); card.querySelector("audio").play().catch(()=>{}); return;
  }} alert("Все 84 записи имеют review status.");
}
function exportCsv() {
  const errors=[];
  const header=["utterance_id","split","transcription","audio_filename","audio_duration_sec","keyword_start_sec","keyword_end_sec","keyword_duration_sec","status","comment"];
  const rows=SAMPLES.map(sample=>{const value=state[sample.utterance_id], result=bounds(sample,value), supplied=value.start!==""||value.end!=="";
    if(supplied&&!result.valid) errors.push(`${sample.utterance_id}: ${result.message}`);
    if((value.status==="LABELED"||value.status==="UNCERTAIN")&&!result.valid) errors.push(`${sample.utterance_id}: ${value.status} requires valid START/END`);
    return [sample.utterance_id,sample.split,sample.transcription,sample.audio_filename,Number(sample.audio_duration_sec).toFixed(6),value.start,value.end,result.valid?result.duration.toFixed(6):"",value.status,value.comment];
  });
  if(errors.length){alert("CSV не экспортирован. Исправьте timestamps:\n\n"+errors.slice(0,12).join("\n")+(errors.length>12?`\n… ещё ${errors.length-12}`:"")); return;}
  const csv="\ufeff"+[header,...rows].map(row=>row.map(csvCell).join(",")).join("\r\n")+"\r\n";
  const link=document.createElement("a"); link.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"})); link.download="alisa_temporal_annotations.csv"; document.body.appendChild(link); link.click(); link.remove(); setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}

loadProgress(); render();
document.getElementById("next").addEventListener("click",nextUnreviewed);
document.getElementById("export").addEventListener("click",exportCsv);
document.getElementById("filter").addEventListener("change",applyFilter);
</script>
</body>
</html>
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    samples = load_annotation_samples(root)
    output_dir = root / "artifacts" / "temporal_annotation"
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    expected_destinations: set[Path] = set()
    for sample in samples:
        source = root / sample.source_audio_path
        destination = output_dir / sample.audio_filename
        expected_destinations.add(destination.resolve())
        if not source.is_file():
            raise FileNotFoundError(f"required cached WAV is missing: {source}")
        observed_duration = wav_header_duration(source)
        if abs(observed_duration - sample.audio_duration_sec) > 1e-6:
            raise RuntimeError(
                f"WAV/metadata duration mismatch for {sample.utterance_id}: "
                f"{observed_duration} != {sample.audio_duration_sec}"
            )
        if destination.exists():
            if not destination.is_file() or sha256_file(destination) != sha256_file(source):
                raise RuntimeError(f"existing annotation audio differs from frozen cache: {destination}")
        else:
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)

    unexpected = sorted(
        path for path in audio_dir.iterdir() if path.is_file() and path.resolve() not in expected_destinations
    )
    if unexpected:
        raise RuntimeError(f"unexpected files in annotation audio cache: {unexpected[:3]}")

    public_samples = []
    for sample in samples:
        item = sample.as_dict()
        item.pop("source_audio_path")
        public_samples.append(item)
    manifest_path = output_dir / "annotation_manifest.json"
    manifest_path.write_text(
        json.dumps(public_samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    samples_json = json.dumps(public_samples, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (output_dir / "index.html").write_text(
        HTML_TEMPLATE.replace("__SAMPLES_JSON__", samples_json), encoding="utf-8"
    )
    print(f"Built {len(samples)} annotation samples: 65 TRAIN + 19 VALIDATION")
    print(f"Audio: {audio_dir} ({len(expected_destinations)} unchanged WAV files)")
    print(f"UI: {output_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
