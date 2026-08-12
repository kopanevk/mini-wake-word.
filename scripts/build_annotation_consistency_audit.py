#!/usr/bin/env python3
"""Build a deterministic blind endpoint re-annotation audit UI (no model work)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import wave


ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS_RELATIVE = Path("reports/alisa_temporal_annotations.csv")
FROZEN_ANNOTATIONS_SHA256 = "324cdec0fca687054d4197494f4bd2b66dd80dc82b7b635b2c22e14c56a75339"
SELECTION_NAMESPACE = "miniwakeword-annotation-consistency-audit-v1-2026-08-11"
SAMPLES_PER_SPLIT = 10
EXPECTED_SPLIT_COUNTS = {"TRAIN": 65, "VALIDATION": 19}
EXPECTED_COLUMNS = (
    "utterance_id",
    "split",
    "transcription",
    "audio_filename",
    "audio_duration_sec",
    "keyword_start_sec",
    "keyword_end_sec",
    "keyword_duration_sec",
    "status",
    "comment",
)
CRITERION = {
    "ok_verdict": "ANNOTATIONS_OK",
    "suspect_verdict": "ANNOTATIONS_SUSPECT",
    "median_endpoint_disagreement_ms_max": 50.0,
    "p90_endpoint_disagreement_ms_max": 100.0,
    "count_endpoint_disagreement_gt_150_ms_max": 2,
    "logic": "median <= 50 ms AND p90 <= 100 ms AND count(abs_delta_end_ms > 150) <= 2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            newline="",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        temporary.replace(path)
        path.chmod(0o644)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_annotations(root: Path) -> list[dict[str, str]]:
    path = root / ANNOTATIONS_RELATIVE
    observed_hash = sha256_file(path)
    if observed_hash != FROZEN_ANNOTATIONS_SHA256:
        raise RuntimeError(f"frozen annotations changed: {observed_hash}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != EXPECTED_COLUMNS:
            raise RuntimeError(f"unexpected annotation columns: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != 84 or len({row["utterance_id"] for row in rows}) != 84:
        raise RuntimeError("expected exactly 84 unique annotated utterances")
    counts = {split: sum(row["split"] == split for row in rows) for split in EXPECTED_SPLIT_COUNTS}
    if counts != EXPECTED_SPLIT_COUNTS:
        raise RuntimeError(f"unexpected annotation split counts: {counts}")
    if any(row["status"] != "LABELED" for row in rows):
        raise RuntimeError("audit source must contain 84 LABELED annotations")
    return rows


def selection_rank(split: str, utterance_id: str) -> str:
    payload = f"{SELECTION_NAMESPACE}\0select\0{split}\0{utterance_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def display_rank(utterance_id: str) -> str:
    payload = f"{SELECTION_NAMESPACE}\0display\0{utterance_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    for split in ("TRAIN", "VALIDATION"):
        candidates = [row for row in rows if row["split"] == split]
        candidates.sort(key=lambda row: (selection_rank(split, row["utterance_id"]), row["utterance_id"]))
        selected.extend(candidates[:SAMPLES_PER_SPLIT])
    selected.sort(key=lambda row: (display_rank(row["utterance_id"]), row["utterance_id"]))
    if len(selected) != 20 or {split: sum(row["split"] == split for row in selected) for split in EXPECTED_SPLIT_COUNTS} != {"TRAIN": 10, "VALIDATION": 10}:
        raise RuntimeError("deterministic audit selection has unexpected counts")
    return selected


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def public_items(root: Path, rows: list[dict[str, str]]) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for number, row in enumerate(rows, 1):
        source = root / "artifacts" / "temporal_annotation" / row["audio_filename"]
        if not source.is_file():
            raise FileNotFoundError(f"selected WAV is missing: {source}")
        observed_duration = wav_duration(source)
        if abs(observed_duration - float(row["audio_duration_sec"])) > 1e-6:
            raise RuntimeError(f"selected WAV duration mismatch: {row['utterance_id']}")
        items.append(
            {
                "audit_number": number,
                "utterance_id": row["utterance_id"],
                "split": row["split"],
                "transcription": row["transcription"],
                "audio_filename": row["audio_filename"],
                "audio_src": "../temporal_annotation/" + row["audio_filename"],
            }
        )
    return items


HTML_TEMPLATE = r'''<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>MiniWakeWord · Blind annotation consistency audit</title>
  <style>
    :root{color-scheme:light;--ink:#162033;--muted:#667085;--line:#d7dce5;--blue:#2457d6;--pale:#f5f7fb;--bad:#b42318;--good:#11734b}
    *{box-sizing:border-box} body{margin:0;font:14px/1.35 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);background:#eef1f6}
    header{position:sticky;top:0;z-index:10;padding:12px 18px;border-bottom:1px solid var(--line);background:rgba(255,255,255,.97);box-shadow:0 2px 12px rgba(17,24,39,.08)}
    h1{margin:0 0 5px;font-size:19px}.instruction{margin:0 0 10px;color:#344054}.summary,.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.summary{margin-bottom:9px;font-variant-numeric:tabular-nums}
    .pill{padding:4px 8px;border:1px solid var(--line);border-radius:999px;background:var(--pale)}button,select,textarea{font:inherit}button,select{min-height:32px;padding:5px 9px;border:1px solid #b8c0ce;border-radius:7px;background:#fff;color:var(--ink);cursor:pointer}button:hover{border-color:var(--blue)}.primary{color:#fff;border-color:var(--blue);background:var(--blue);font-weight:650}#storage-state{color:var(--muted)}
    main{width:min(1100px,100%);margin:0 auto;padding:12px}.sample{scroll-margin-top:145px;display:grid;grid-template-columns:minmax(260px,1fr) minmax(340px,1.5fr);gap:12px;margin-bottom:10px;padding:12px;border:1px solid var(--line);border-radius:10px;background:#fff}.sample.active{outline:2px solid #9bb5ff}.sample.invalid-card{border-color:#e08b84}
    .heading{display:flex;gap:7px;align-items:center;margin-bottom:6px}.number{font-size:17px;font-weight:750}.split{padding:2px 7px;border-radius:999px;background:#e9efff;color:#1d46ad;font-size:12px;font-weight:750}.transcript{margin:7px 0;font-size:16px;font-weight:650}audio{width:100%;height:38px;margin-bottom:7px}.controls,.status-row{display:flex;gap:7px;align-items:center;flex-wrap:wrap}.clock,.captured{font-variant-numeric:tabular-nums;font-weight:650}.captured{min-width:150px}.message{min-height:19px;margin:5px 0;color:var(--muted)}.message.error{color:var(--bad);font-weight:650}.message.good{color:var(--good);font-weight:650}.status-row{padding-top:5px;border-top:1px solid #eceff4}.status-row label{cursor:pointer;white-space:nowrap}textarea{width:100%;min-height:42px;margin-top:7px;padding:6px 8px;resize:vertical;border:1px solid #b8c0ce;border-radius:6px}
    @media(max-width:760px){header{position:static}.sample{grid-template-columns:1fr;scroll-margin-top:10px}}
  </style>
</head>
<body>
<header>
  <h1>Blind endpoint re-annotation · 20 samples</h1>
  <p class="instruction">Не открывайте исходный annotation CSV. Прослушайте запись, остановитесь на акустическом конце слова «Алиса» и нажмите <strong>SET END</strong>. Повторное прослушивание и перемотка разрешены.</p>
  <div class="summary" aria-live="polite">
    <span class="pill"><strong id="reviewed">Reviewed 0 / 20</strong></span>
    <span class="pill">LABELED <strong id="count-labeled">0</strong></span>
    <span class="pill">UNCERTAIN <strong id="count-uncertain">0</strong></span>
    <span class="pill">INVALID <strong id="count-invalid">0</strong></span>
  </div>
  <div class="toolbar"><button id="next" class="primary" type="button">PLAY NEXT UNREVIEWED</button><button id="export" type="button">Export blind CSV</button><span id="storage-state">Progress: localStorage</span></div>
</header>
<main id="samples"></main>
<script>
"use strict";
const SAMPLES=__SAMPLES_JSON__;
const SELECTION_FINGERPRINT="__SELECTION_FINGERPRINT__";
const STORAGE_KEY="miniwakeword_annotation_consistency_audit_v1_"+SELECTION_FINGERPRINT.slice(0,16);
const STATUSES=["UNREVIEWED","LABELED","UNCERTAIN","INVALID"];
const state=Object.create(null); let activeIndex=-1;
function blankState(){return{end:"",status:"UNREVIEWED",comment:""}}
function escapeHtml(value){return String(value).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c])}
function csvCell(value){const text=String(value??"");return /[",\r\n]/.test(text)?'"'+text.replaceAll('"','""')+'"':text}
function fmt(value){return Number(value).toFixed(3)}
function loadProgress(){try{const saved=JSON.parse(localStorage.getItem(STORAGE_KEY)||"{}");for(const sample of SAMPLES){const value=saved[sample.utterance_id];state[sample.utterance_id]=value&&STATUSES.includes(value.status)?{end:String(value.end??""),status:value.status,comment:String(value.comment??"")}:blankState()}}catch(error){for(const sample of SAMPLES)state[sample.utterance_id]=blankState();document.getElementById("storage-state").textContent="localStorage недоступен: "+error.message}}
function saveProgress(){try{localStorage.setItem(STORAGE_KEY,JSON.stringify(state));document.getElementById("storage-state").textContent="Progress saved locally"}catch(error){document.getElementById("storage-state").textContent="Не удалось сохранить: "+error.message}}
function render(){document.getElementById("samples").innerHTML=SAMPLES.map((sample,index)=>{const value=state[sample.utterance_id];return `<article class="sample" id="sample-${index}" data-index="${index}"><section><div class="heading"><span class="number">#${sample.audit_number}</span><span class="split">${sample.split}</span></div><div class="transcript">${escapeHtml(sample.transcription)}</div></section><section><audio controls preload="metadata" src="${escapeHtml(sample.audio_src)}"></audio><div class="controls"><span class="clock">0.000 s</span><button class="set-end primary" type="button">SET END</button><button class="clear" type="button">CLEAR</button><span class="captured">Endpoint: ${value.end?escapeHtml(value.end)+" s":"—"}</span></div><div class="message"></div><div class="status-row">${STATUSES.slice(1).map(status=>`<label><input type="radio" name="status-${index}" value="${status}" ${value.status===status?"checked":""}> ${status}</label>`).join("")}</div><textarea class="comment" placeholder="Comment (optional)">${escapeHtml(value.comment)}</textarea></section></article>`}).join("");wireCards();updateAll()}
function wireCards(){document.querySelectorAll(".sample").forEach(card=>{const index=Number(card.dataset.index),sample=SAMPLES[index],value=state[sample.utterance_id],audio=card.querySelector("audio");card.addEventListener("pointerdown",()=>setActive(index));audio.addEventListener("play",()=>{document.querySelectorAll("audio").forEach(other=>{if(other!==audio)other.pause()});setActive(index)});audio.addEventListener("timeupdate",()=>card.querySelector(".clock").textContent=fmt(audio.currentTime)+" s");audio.addEventListener("error",()=>{card.classList.add("invalid-card");card.querySelector(".message").textContent="Audio не загрузился."});card.querySelector(".set-end").addEventListener("click",()=>{value.end=fmt(audio.currentTime);if(value.status==="UNREVIEWED")value.status="LABELED";changed(card,sample,value)});card.querySelector(".clear").addEventListener("click",()=>{value.end="";value.status="UNREVIEWED";card.querySelectorAll('input[type="radio"]').forEach(input=>input.checked=false);changed(card,sample,value)});card.querySelectorAll('input[type="radio"]').forEach(input=>input.addEventListener("change",()=>{value.status=input.value;changed(card,sample,value)}));card.querySelector(".comment").addEventListener("input",event=>{value.comment=event.target.value;saveProgress()})})}
function setActive(index){activeIndex=index;document.querySelectorAll(".sample").forEach((card,i)=>card.classList.toggle("active",i===index))}
function validate(sample,value,audio){const end=Number(value.end);if(value.status==="UNREVIEWED")return{valid:false,message:"Статус ещё не выбран."};if(value.end===""||!Number.isFinite(end)||end<0)return{valid:false,message:"Нажмите SET END на конце слова."};if(Number.isFinite(audio.duration)&&end>audio.duration+.002)return{valid:false,message:"Endpoint находится после конца audio."};return{valid:true,message:value.status==="INVALID"?"Endpoint сохранён со статусом INVALID.":"Новый endpoint сохранён."}}
function updateCard(card,sample,value){const result=validate(sample,value,card.querySelector("audio"));card.querySelector(".captured").textContent=value.end?`Endpoint: ${value.end} s`:"Endpoint: —";card.querySelector(".message").textContent=result.message;card.querySelector(".message").className="message "+(result.valid?"good":"error");card.classList.toggle("invalid-card",!result.valid&&value.status!=="UNREVIEWED");card.querySelectorAll('input[type="radio"]').forEach(input=>input.checked=input.value===value.status)}
function changed(card,sample,value){updateCard(card,sample,value);updateSummary();saveProgress()}
function updateAll(){document.querySelectorAll(".sample").forEach((card,i)=>updateCard(card,SAMPLES[i],state[SAMPLES[i].utterance_id]));updateSummary()}
function updateSummary(){const counts=Object.fromEntries(STATUSES.map(status=>[status,0]));for(const sample of SAMPLES)counts[state[sample.utterance_id].status]++;document.getElementById("reviewed").textContent=`Reviewed ${SAMPLES.length-counts.UNREVIEWED} / ${SAMPLES.length}`;for(const status of STATUSES.slice(1))document.getElementById("count-"+status.toLowerCase()).textContent=counts[status]}
function nextUnreviewed(){for(let step=1;step<=SAMPLES.length;step++){const index=(activeIndex+step+SAMPLES.length)%SAMPLES.length,sample=SAMPLES[index];if(state[sample.utterance_id].status==="UNREVIEWED"){const card=document.getElementById("sample-"+index);setActive(index);card.scrollIntoView({behavior:"smooth",block:"center"});card.querySelector("audio").play().catch(()=>{});return}}alert("Все 20 записей имеют review status.")}
function exportCsv(){const errors=[];for(let i=0;i<SAMPLES.length;i++){const sample=SAMPLES[i],value=state[sample.utterance_id],card=document.getElementById("sample-"+i),result=validate(sample,value,card.querySelector("audio"));if(!result.valid)errors.push(`#${sample.audit_number}: ${result.message}`)}if(errors.length){alert("CSV не экспортирован. Завершите все 20 записей:\n\n"+errors.join("\n"));return}const header=["audit_number","utterance_id","split","transcription","audio_filename","new_keyword_end_sec","status","comment"];const rows=SAMPLES.map(sample=>{const value=state[sample.utterance_id];return[sample.audit_number,sample.utterance_id,sample.split,sample.transcription,sample.audio_filename,value.end,value.status,value.comment]});const csv="\ufeff"+[header,...rows].map(row=>row.map(csvCell).join(",")).join("\r\n")+"\r\n";const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"})),link=document.createElement("a");link.href=url;link.download="alisa_annotation_audit_blind.csv";document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000)}
loadProgress();render();document.getElementById("next").addEventListener("click",nextUnreviewed);document.getElementById("export").addEventListener("click",exportCsv);
</script>
</body>
</html>
'''


def pending_report(manifest: dict[str, object]) -> str:
    items = manifest["items"]
    lines = [
        "# Human annotation consistency audit",
        "",
        "**STATUS: AWAITING HUMAN RE-ANNOTATION.** Результаты ещё не просмотрены и verdict ещё не вычислен.",
        "",
        "## Frozen protocol",
        "",
        f"До повторной разметки зафиксирована детерминированная псевдослучайная выборка: 10 TRAIN + 10 VALIDATION из 84 LABELED positives. Метод: SHA-256 ranking с namespace `{SELECTION_NAMESPACE}`; затем независимый SHA-256 display order. Selection fingerprint: `{manifest['selection_fingerprint_sha256']}`.",
        "",
        f"Исходный CSV только прочитан и не изменён: `{ANNOTATIONS_RELATIVE}`; SHA-256 `{FROZEN_ANNOTATIONS_SHA256}`.",
        "",
        "Blind UI не содержит и не показывает существующие `keyword_start_sec`, `keyword_end_sec` или `keyword_duration_sec`. Человек повторно ставит только endpoint кнопкой `SET END`; доступны audio, transcript, split, status и comment.",
        "",
        "## Criterion frozen before result",
        "",
        "`ANNOTATIONS_OK` iff одновременно:",
        "",
        "- median endpoint disagreement ≤ 50 ms;",
        "- p90 endpoint disagreement ≤ 100 ms;",
        "- не более 2 из 20 examples имеют disagreement > 150 ms.",
        "",
        "Иначе: `ANNOTATIONS_SUSPECT`.",
        "",
        "Primary per-item metric: `abs_delta_end_ms = 1000 × abs(old_end − new_end)`. Planned summary: median, mean, p75, p90, p95, max and counts ≤40/≤60/≤100/>100/>150 ms. Percentiles use linear interpolation at `(N−1)×p`.",
        "",
        "Keyword duration — sanity check only. Поскольку blind task повторно размечает только END, comparator вычисляет `new_duration_sanity = new_end − old_start`. Это не независимая повторная разметка START, математически наследует endpoint delta и не участвует в verdict.",
        "",
        "## Frozen blind selection",
        "",
        "| # | Split | Utterance ID | Transcript |",
        "|---:|---|---|---|",
    ]
    for item in items:
        transcript = str(item["transcription"]).replace("|", "\\|")
        lines.append(f"| {item['audit_number']} | {item['split']} | `{item['utterance_id']}` | {transcript} |")
    lines.extend(
        [
            "",
            "## Next human step",
            "",
            "Откройте `artifacts/annotation_audit/index.html`, завершите все 20 blind endpoints и экспортируйте `alisa_annotation_audit_blind.csv`. Затем запустите:",
            "",
            "```bash",
            "python3 scripts/compare_annotation_consistency.py /path/to/alisa_annotation_audit_blind.csv",
            "```",
            "",
            "До появления human export comparator не запускался; обучение не выполнялось.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    root = ROOT.resolve()
    rows = load_annotations(root)
    selected = select_rows(rows)
    items = public_items(root, selected)
    fingerprint_payload = "\n".join(
        f"{item['audit_number']}\t{item['split']}\t{item['utterance_id']}" for item in items
    ).encode("utf-8")
    fingerprint = hashlib.sha256(fingerprint_payload).hexdigest()
    manifest: dict[str, object] = {
        "format_version": "annotation-consistency-audit-selection-v1",
        "status": "AWAITING HUMAN RE-ANNOTATION",
        "selection_namespace": SELECTION_NAMESPACE,
        "selection_method": "within-split SHA-256 rank; 10 lowest ranks per split; independent SHA-256 display order",
        "selection_fingerprint_sha256": fingerprint,
        "source_annotations": str(ANNOTATIONS_RELATIVE),
        "source_annotations_sha256": FROZEN_ANNOTATIONS_SHA256,
        "source_count": 84,
        "selected_counts": {"TRAIN": 10, "VALIDATION": 10, "total": 20},
        "criterion_frozen_before_result": CRITERION,
        "items": items,
    }
    output = root / "artifacts" / "annotation_audit"
    output.mkdir(parents=True, exist_ok=True)
    atomic_text(
        output / "selection.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    samples_json = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = HTML_TEMPLATE.replace("__SAMPLES_JSON__", samples_json).replace(
        "__SELECTION_FINGERPRINT__", fingerprint
    )
    atomic_text(output / "index.html", html)
    atomic_text(root / "reports" / "annotation_consistency_audit.md", pending_report(manifest))
    print(f"Built blind audit UI: {output / 'index.html'}")
    print("Selection: 10 TRAIN + 10 VALIDATION; existing timestamps omitted")
    print(f"Selection fingerprint: {fingerprint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
