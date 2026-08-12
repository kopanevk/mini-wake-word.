#!/usr/bin/env node
/**
 * Re-rank the existing keyword candidate inventory for a boundary-resistant
 * controlled KWS target.  The source CSV is read through @oai/artifact-tool;
 * no dataset metadata, audio, splits, or model artifacts are opened.
 */

import fs from "node:fs/promises";
import { Workbook } from "@oai/artifact-tool";

const args = process.argv.slice(2);
function option(name) {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : undefined;
}

const inputPath = option("--input");
const outputPath = option("--output");
if (!inputPath || !outputPath) {
  throw new Error("Usage: rank_controlled_keyword_candidates.mjs --input CSV --output JSON");
}

const csvText = await fs.readFile(inputPath, "utf8");
const workbook = await Workbook.fromCSV(csvText, { sheetName: "Candidates" });
const inspection = await workbook.inspect({
  kind: "workbook,sheet,table,region",
  sheetId: "Candidates",
  range: "A1:AY8",
  maxChars: 8000,
  tableMaxRows: 8,
  tableMaxCols: 51,
  tableMaxCellChars: 100,
});

const sheet = workbook.worksheets.getItem("Candidates");
const values = sheet.getUsedRange(true).values;
if (!values || values.length < 2) {
  throw new Error("Candidate CSV imported without data rows");
}

const headers = values[0].map((value) => String(value));
const headerIndex = new Map(headers.map((header, index) => [header, index]));
for (const required of [
  "token",
  "filter_status",
  "syllables",
  "positive_utterances",
  "train_utterances",
  "validation_utterances",
  "test_utterances",
  "first_pct",
  "middle_pct",
  "last_pct",
  "context_diversity",
]) {
  if (!headerIndex.has(required)) {
    throw new Error(`Missing required column: ${required}`);
  }
}

function cell(row, name) {
  return row[headerIndex.get(name)];
}

function numberCell(row, name) {
  const value = Number(cell(row, name));
  if (!Number.isFinite(value)) throw new Error(`Non-numeric ${name}: ${cell(row, name)}`);
  return value;
}

const records = values.slice(1).filter((row) => String(cell(row, "token") ?? "").length > 0).map((row) => ({
  token: String(cell(row, "token")),
  filter_status: String(cell(row, "filter_status")),
  filter_reasons: String(cell(row, "filter_reasons") ?? ""),
  syllables: numberCell(row, "syllables"),
  total_occurrences: numberCell(row, "total_occurrences"),
  positive_utterances: numberCell(row, "positive_utterances"),
  train_utterances: numberCell(row, "train_utterances"),
  validation_utterances: numberCell(row, "validation_utterances"),
  test_utterances: numberCell(row, "test_utterances"),
  first_pct: numberCell(row, "first_pct"),
  middle_pct: numberCell(row, "middle_pct"),
  last_pct: numberCell(row, "last_pct"),
  context_diversity: numberCell(row, "context_diversity"),
  dominant_transcript: String(cell(row, "dominant_transcript") ?? ""),
  dominant_transcript_pct: numberCell(row, "dominant_transcript_pct"),
  dominant_position_index: numberCell(row, "dominant_position_index"),
  dominant_position_index_pct: numberCell(row, "dominant_position_index_pct"),
  dominant_previous_token: String(cell(row, "dominant_previous_token") ?? ""),
  dominant_previous_token_pct: numberCell(row, "dominant_previous_token_pct"),
  dominant_next_token: String(cell(row, "dominant_next_token") ?? ""),
  dominant_next_token_pct: numberCell(row, "dominant_next_token_pct"),
  first_or_after_assistant_pct: numberCell(row, "first_or_after_assistant_pct"),
}));

function lexicalAndBoundaryFilter(row) {
  return row.filter_status === "eligible"
    && row.syllables >= 2
    && row.syllables <= 4
    && row.context_diversity >= 0.7
    && row.first_pct <= 60
    && row.middle_pct >= 25;
}

function rank(rows) {
  return [...rows].sort((left, right) =>
    right.middle_pct - left.middle_pct
    || right.positive_utterances - left.positive_utterances
    || right.context_diversity - left.context_diversity
    || left.token.localeCompare(right.token, "ru")
  );
}

const antiBoundaryPool = records.filter(lexicalAndBoundaryFilter);
const hard = rank(antiBoundaryPool.filter((row) => row.positive_utterances >= 300));
const tightened = rank(antiBoundaryPool.filter((row) =>
  row.positive_utterances >= 500 && row.first_pct <= 50 && row.middle_pct >= 35
));

function highestFloorForCount(targetCount) {
  const counts = antiBoundaryPool
    .map((row) => row.positive_utterances)
    .sort((left, right) => right - left);
  if (counts.length < targetCount) return { floor: 1, rows: rank(antiBoundaryPool) };
  const floor = counts[targetCount - 1];
  return {
    floor,
    rows: rank(antiBoundaryPool.filter((row) => row.positive_utterances >= floor)),
  };
}

const top5Pool = highestFloorForCount(5);
const top10Pool = highestFloorForCount(10);
const top20Pool = highestFloorForCount(20);

function levenshtein(left, right) {
  const previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let i = 1; i <= left.length; i += 1) {
    let diagonal = previous[0];
    previous[0] = i;
    for (let j = 1; j <= right.length; j += 1) {
      const above = previous[j];
      previous[j] = Math.min(
        previous[j] + 1,
        previous[j - 1] + 1,
        diagonal + (left[i - 1] === right[j - 1] ? 0 : 1),
      );
      diagonal = above;
    }
  }
  return previous[right.length];
}

const phoneticGroups = new Map();
for (const [letters, symbol] of [
  ["ая", "A"], ["оё", "O"], ["ую", "U"], ["эе", "E"], ["ыи", "I"],
  ["бп", "P"], ["вф", "F"], ["гкх", "K"], ["дт", "T"],
  ["жшщ", "S"], ["зсц", "Z"], ["ч", "C"], ["л", "L"],
  ["м", "M"], ["н", "N"], ["р", "R"], ["й", "J"],
]) {
  for (const letter of letters) phoneticGroups.set(letter, symbol);
}

function phoneticSignature(token) {
  return [...token.toLowerCase()]
    .filter((letter) => letter !== "ь" && letter !== "ъ")
    .map((letter) => phoneticGroups.get(letter) ?? letter)
    .join("");
}

function normalizedDistance(left, right) {
  return levenshtein(left, right) / Math.max(left.length, right.length, 1);
}

function confusablesFor(target, limit = 12) {
  const targetSignature = phoneticSignature(target.token);
  return records
    .filter((row) => row.token !== target.token && /^[а-яё]+$/u.test(row.token))
    .map((row) => {
      const signature = phoneticSignature(row.token);
      const phoneticDistance = normalizedDistance(targetSignature, signature);
      const orthographicDistance = normalizedDistance(target.token, row.token);
      const sameInitial = targetSignature[0] === signature[0];
      const sameEnding = targetSignature.at(-1) === signature.at(-1);
      const syllableGap = Math.abs(target.syllables - row.syllables);
      const score = 0.68 * phoneticDistance
        + 0.32 * orthographicDistance
        + 0.06 * Math.min(syllableGap, 2)
        - (sameInitial ? 0.04 : 0)
        - (sameEnding ? 0.03 : 0);
      return {
        token: row.token,
        positive_utterances: row.positive_utterances,
        syllables: row.syllables,
        phonetic_distance: phoneticDistance,
        orthographic_distance: orthographicDistance,
        similarity_score: score,
      };
    })
    .filter((row) => row.phonetic_distance <= 0.55 || row.orthographic_distance <= 0.5)
    .sort((left, right) =>
      left.similarity_score - right.similarity_score
      || right.positive_utterances - left.positive_utterances
      || left.token.localeCompare(right.token, "ru")
    )
    .slice(0, limit);
}

// "TOP-10" is the first half of the displayed TOP-20, not a separately
// thresholded ranking.  This keeps the downstream confusable audit aligned
// with the table a reviewer actually sees.
const top10ForConfusableAudit = top20Pool.rows.slice(0, 10);
const confusables = Object.fromEntries(top10ForConfusableAudit.map((row) => [
  row.token,
  confusablesFor(row),
]));

const result = {
  source: inputPath,
  source_rows: records.length,
  source_headers: headers,
  artifact_tool_inspection: inspection.ndjson ?? String(inspection),
  exact_filter: {
    rule: {
      positive_utterances_min: 300,
      filter_status: "eligible",
      syllables_min: 2,
      syllables_max: 4,
      context_diversity_min: 0.7,
      first_pct_max: 60,
      middle_pct_min: 25,
    },
    count: hard.length,
    rows: hard,
  },
  tightened_filter: {
    rule: { positive_utterances_min: 500, first_pct_max: 50, middle_pct_min: 35 },
    count: tightened.length,
    rows: tightened,
  },
  adaptive_shortlists: {
    top5: { positive_utterances_floor: top5Pool.floor, rows: top5Pool.rows.slice(0, 5) },
    top10: { positive_utterances_floor: top10Pool.floor, rows: top10Pool.rows.slice(0, 10) },
    top20: { positive_utterances_floor: top20Pool.floor, rows: top20Pool.rows.slice(0, 20) },
  },
  potential_confusables: confusables,
};

await fs.writeFile(outputPath, `${JSON.stringify(result, null, 2)}\n`, "utf8");
console.log(JSON.stringify({
  source_rows: records.length,
  exact_count: hard.length,
  tightened_count: tightened.length,
  top5_floor: top5Pool.floor,
  top10_floor: top10Pool.floor,
  top20_floor: top20Pool.floor,
  exact_tokens: hard.map((row) => row.token),
}, null, 2));
