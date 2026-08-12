#!/usr/bin/env node
/** Build and validate reports/keyword_candidates.csv with @oai/artifact-tool. */

import fs from "node:fs";
import path from "node:path";
import { Workbook } from "@oai/artifact-tool";

const TOP_FIVE = ["салют", "афина", "включи", "найди", "джой"];
const TOP_TWENTY = [
  "джой",
  "сбер",
  "афина",
  "салют",
  "включи",
  "знаешь",
  "найди",
  "канал",
  "фильм",
  "валюта",
  "карты",
  "карту",
  "карте",
  "рублей",
  "деньги",
  "хочу",
  "набери",
  "виды",
  "переведи",
  "день",
];
const MANDATORY = new Set(["привет", "включи", "поставь"]);
const PRIMARY = "салют";
const LOW_RESOURCE_CASE_STUDY = "алиса";

const args = process.argv.slice(2);
function option(name, fallback = undefined) {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : fallback;
}

const analysisPath = option("--analysis");
const outputPath = option("--output");
const previewPath = option("--preview");
if (!analysisPath || !outputPath || !previewPath) {
  throw new Error("Usage: build_keyword_candidates_csv.mjs --analysis FILE --output FILE --preview PNG");
}

const analysis = JSON.parse(fs.readFileSync(analysisPath, "utf8"));
const observedTop20 = analysis.top_eligible_by_positive_utterances.slice(0, 20).map((row) => row.token);
if (JSON.stringify(observedTop20) !== JSON.stringify(TOP_TWENTY)) {
  throw new Error(`Filtered top-20 changed; review selection: ${observedTop20.join(", ")}`);
}

function selectionFields(row) {
  const top5Index = TOP_FIVE.indexOf(row.token);
  const top20Index = TOP_TWENTY.indexOf(row.token);
  let tier = row.filter_status === "eligible" ? "ELIGIBLE" : "REJECTED";
  if (row.token === LOW_RESOURCE_CASE_STUDY) tier = "LOW_RESOURCE_CASE_STUDY";
  if (MANDATORY.has(row.token)) tier = "MANDATORY_CHECK";
  if (top20Index >= 0) tier = "TOP20";
  if (top5Index >= 0) tier = "TOP5";
  if (row.token === PRIMARY) tier = "PRIMARY";

  const noteParts = [];
  if (row.token === PRIMARY) {
    noteParts.push("Selected primary controlled KWS keyword; require position-matched invocation negatives.");
  } else if (top5Index >= 0) {
    noteParts.push(`TOP-5 rank ${top5Index + 1}; see Markdown report for trade-offs.`);
  } else if (top20Index >= 0) {
    noteParts.push(`Filtered frequency top-20 rank ${top20Index + 1}; not selected.`);
  }
  if (row.token === "привет") noteParts.push("Mandatory check: present but only 39 utterances.");
  if (row.token === "включи") noteParts.push("Mandatory check: present; best ordinary command token, 466 utterances.");
  if (row.token === "поставь") noteParts.push("Mandatory check: present but only 3 validation and 7 test utterances.");
  if (row.token === LOW_RESOURCE_CASE_STUDY) noteParts.push("Preserved low-resource case study; not replaced or deleted.");
  if (row.filter_status === "rejected") noteParts.push(`Excluded by lexical filter: ${row.filter_reasons}.`);

  return {
    selection_tier: tier,
    selected_primary: row.token === PRIMARY,
    top5_rank: top5Index >= 0 ? top5Index + 1 : "",
    top20_rank: top20Index >= 0 ? top20Index + 1 : "",
    mandatory_check: MANDATORY.has(row.token),
    low_resource_case_study: row.token === LOW_RESOURCE_CASE_STUDY,
    notes: noteParts.join(" "),
  };
}

const headers = [
  "selection_tier",
  "selected_primary",
  "top5_rank",
  "top20_rank",
  "mandatory_check",
  "low_resource_case_study",
  "frequency_rank_after_filter",
  "token",
  "filter_status",
  "filter_reasons",
  "syllables",
  "preferred_syllable_range",
  "total_occurrences",
  "positive_utterances",
  "train_occurrences",
  "validation_occurrences",
  "test_occurrences",
  "train_utterances",
  "validation_utterances",
  "test_utterances",
  "first_count",
  "middle_count",
  "last_count",
  "first_pct",
  "middle_pct",
  "last_pct",
  "positive_audio_hours",
  "median_utterance_duration_seconds",
  "p25_utterance_duration_seconds",
  "p75_utterance_duration_seconds",
  "unique_normalized_transcripts",
  "context_diversity",
  "unique_neighbor_contexts",
  "neighbor_context_diversity",
  "dominant_transcript",
  "dominant_transcript_count",
  "dominant_transcript_pct",
  "dominant_neighbor_context",
  "dominant_neighbor_context_count",
  "dominant_neighbor_context_pct",
  "dominant_position_index",
  "dominant_position_index_pct",
  "dominant_previous_token",
  "dominant_previous_token_pct",
  "dominant_next_token",
  "dominant_next_token_pct",
  "after_assistant_pct",
  "first_or_after_assistant_pct",
  "leading_assistant_utterance_pct",
  "repeated_in_utterance_count",
  "notes",
];

const records = analysis.tokens.map((row) => ({ ...row, ...selectionFields(row) }));
const tierOrder = new Map([
  ["PRIMARY", 0],
  ["TOP5", 1],
  ["TOP20", 2],
  ["MANDATORY_CHECK", 3],
  ["LOW_RESOURCE_CASE_STUDY", 4],
  ["ELIGIBLE", 5],
  ["REJECTED", 6],
]);
records.sort((left, right) => {
  const tierDelta = tierOrder.get(left.selection_tier) - tierOrder.get(right.selection_tier);
  if (tierDelta !== 0) return tierDelta;
  if (left.selection_tier === "TOP5" && left.top5_rank !== right.top5_rank) {
    return left.top5_rank - right.top5_rank;
  }
  if (left.selection_tier === "TOP20" && left.top20_rank !== right.top20_rank) {
    return left.top20_rank - right.top20_rank;
  }
  const leftRank = left.frequency_rank_after_filter ?? Number.MAX_SAFE_INTEGER;
  const rightRank = right.frequency_rank_after_filter ?? Number.MAX_SAFE_INTEGER;
  if (leftRank !== rightRank) return leftRank - rightRank;
  if (left.positive_utterances !== right.positive_utterances) {
    return right.positive_utterances - left.positive_utterances;
  }
  return left.token.localeCompare(right.token, "ru");
});

const matrix = [headers, ...records.map((row) => headers.map((header) => row[header] ?? ""))];

function excelColumn(index) {
  let value = index + 1;
  let result = "";
  while (value > 0) {
    const remainder = (value - 1) % 26;
    result = String.fromCharCode(65 + remainder) + result;
    value = Math.floor((value - 1) / 26);
  }
  return result;
}

const workbook = Workbook.create();
const sheet = workbook.worksheets.add("Candidates");
const endColumn = excelColumn(headers.length - 1);
const endRow = matrix.length;
sheet.getRange(`A1:${endColumn}${endRow}`).values = matrix;

sheet.getRange(`A1:${endColumn}1`).format = {
  fill: "#1F4E78",
  font: { bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
sheet.getRange(`A1:${endColumn}1`).format.rowHeight = 34;
sheet.freezePanes.freezeRows(1);

const columnWidths = {
  A: 24,
  B: 13,
  C: 10,
  D: 10,
  E: 13,
  F: 20,
  G: 18,
  H: 18,
  I: 12,
  J: 28,
  K: 10,
  L: 14,
  M: 15,
  N: 16,
  O: 15,
  P: 18,
  Q: 14,
  R: 16,
  S: 19,
  T: 14,
};
for (const [column, width] of Object.entries(columnWidths)) {
  sheet.getRange(`${column}:${column}`).format.columnWidth = width;
}
sheet.getRange(`U:${endColumn}`).format.columnWidth = 15;
sheet.getRange(`AI:AI`).format.columnWidth = 42;
sheet.getRange(`AL:AL`).format.columnWidth = 26;
sheet.getRange(`${endColumn}:${endColumn}`).format.columnWidth = 52;

const headerToColumn = new Map(headers.map((header, index) => [header, excelColumn(index)]));
for (const header of [
  "first_pct",
  "middle_pct",
  "last_pct",
  "dominant_transcript_pct",
  "dominant_neighbor_context_pct",
  "dominant_position_index_pct",
  "dominant_previous_token_pct",
  "dominant_next_token_pct",
  "after_assistant_pct",
  "first_or_after_assistant_pct",
  "leading_assistant_utterance_pct",
]) {
  const column = headerToColumn.get(header);
  sheet.getRange(`${column}2:${column}${endRow}`).format.numberFormat = "0.00";
}
for (const header of [
  "positive_audio_hours",
  "median_utterance_duration_seconds",
  "p25_utterance_duration_seconds",
  "p75_utterance_duration_seconds",
  "context_diversity",
  "neighbor_context_diversity",
]) {
  const column = headerToColumn.get(header);
  sheet.getRange(`${column}2:${column}${endRow}`).format.numberFormat = "0.000000";
}

const tierColors = new Map([
  ["PRIMARY", "#D9EAD3"],
  ["TOP5", "#DDEBF7"],
  ["TOP20", "#FFF2CC"],
  ["MANDATORY_CHECK", "#FCE4D6"],
  ["LOW_RESOURCE_CASE_STUDY", "#E4DFEC"],
]);
records.forEach((row, index) => {
  const fill = tierColors.get(row.selection_tier);
  if (fill) {
    sheet.getRange(`A${index + 2}:${endColumn}${index + 2}`).format.fill = fill;
  }
});

const inspect = workbook.inspect({
  kind: "table",
  range: "Candidates!A1:T24",
  include: "values,formulas",
  tableMaxRows: 24,
  tableMaxCols: 20,
});
process.stdout.write(`INSPECT\n${JSON.stringify(inspect, null, 2)}\n`);

const formulaErrors = workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
process.stdout.write(`ERROR_SCAN\n${JSON.stringify(formulaErrors, null, 2)}\n`);

const image = await workbook.render({
  sheetName: "Candidates",
  range: "A1:T18",
  scale: 1,
  format: "png",
});
fs.writeFileSync(previewPath, new Uint8Array(await image.arrayBuffer()));

function csvCell(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "boolean") return value ? "true" : "false";
  const text = String(value);
  if (/[",\r\n]/.test(text)) return `"${text.replaceAll('"', '""')}"`;
  return text;
}

const csv = matrix.map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, csv, "utf8");

process.stdout.write(
  `WROTE ${outputPath} rows=${records.length} columns=${headers.length} preview=${previewPath}\n`,
);
