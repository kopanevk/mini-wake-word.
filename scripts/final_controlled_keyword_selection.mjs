#!/usr/bin/env node
/**
 * Deterministic metadata-only lemma-family audit for Golos farfield.
 *
 * The script deliberately does not read audio, model outputs, or custom/final
 * holdout manifests.  Russian morphology is represented by an explicit,
 * conservative catalogue of normal inflectional forms.  Ambiguous forms are
 * excluded rather than guessed.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";

const SOURCE = "bond005/sberdevices_golos_100h_farfield";
const REVISION = "c93949f7140beef4adc404e7b54841e957f81c54";
const SPLITS = ["train", "validation", "test"];
const EXPECTED_ROWS = { train: 9570, validation: 933, test: 1916 };
const ASSISTANT_NAMES = new Set(["алекса", "алиса", "афина", "джой", "маруся", "салют", "сбер", "сири", "гугл"]);
const RUSSIAN_TOKEN = /^[а-яё]+$/u;
const RUSSIAN_VOWELS = new Set([..."аеёиоуыэюя"]);
const WHICH_FORMS = new Set(words("какой какая какое какие какого какому каким какой какую какою каком какие каких каким какими"));

const args = process.argv.slice(2);
function option(name) {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : undefined;
}

const metadataDir = option("--metadata-dir");
const outputCsv = option("--output-csv");
const outputAnalysis = option("--output-analysis");
if (!metadataDir || !outputCsv || !outputAnalysis) {
  throw new Error(
    "Usage: final_controlled_keyword_selection.mjs "
    + "--metadata-dir DIR --output-csv FILE --output-analysis FILE",
  );
}

function words(text) {
  return text.trim().split(/\s+/u).filter(Boolean);
}

function family(lemma, formsText, options = {}) {
  const declaredForms = [...new Set(words(formsText))].sort((a, b) => a.localeCompare(b, "ru"));
  return {
    lemma,
    declaredForms,
    contentWord: options.contentWord ?? true,
    familyType: options.familyType ?? "content_lemma",
    ambiguity: options.ambiguity ?? "none_known",
    notes: options.notes ?? "",
  };
}

// Explicit forms only.  Aspectual partners and derivational relatives are not
// merged.  Forms absent from the corpus remain declared but do not affect any
// count.  This catalogue covers every high-frequency content family considered
// plausible in the prior exact-token inventory plus additional automatic-audit
// comparators; it is not a general-purpose Russian morphological dictionary.
const FAMILY_SPECS = [
  family("карта", "карта карты карте карту картой картою карт картам картами картах"),
  family("канал", "канал канала каналу каналом канале каналы каналов каналам каналами каналах"),
  family("валюта", "валюта валюты валюте валюту валютой валютою валют валютам валютами валютах"),
  family("деньги", "деньги денег деньгам деньгами деньгах", { notes: "Pluralia tantum; singular lexical relatives are excluded." }),
  family("найти", "найти найду найдешь найдёшь найдет найдёт найдем найдём найдете найдёте найдут нашел нашёл нашла нашло нашли найди найдите", { notes: "Finite, past, infinitive and imperative forms; participles excluded." }),
  family("включить", "включить включу включишь включит включим включите включат включил включила включило включили включи", { notes: "Aspectual partner включать and its imperative включай are excluded." }),
  family("фильм", "фильм фильма фильму фильмом фильме фильмы фильмов фильмам фильмами фильмах"),
  family("знать", "знать знаю знаешь знает знаем знаете знают знал знала знало знали знай знайте"),
  family("хотеть", "хотеть хочу хочешь хочет хотим хотите хотят хотел хотела хотело хотели"),
  family("набрать", "набрать наберу наберешь наберёшь наберет наберёт наберем наберём наберете наберёте наберут набрал набрала набрало набрали набери наберите"),
  family("вид", "вид вида виду видом виде виды видов видам видами видах", { notes: "Only noun forms; verb forms and derivations excluded." }),
  family("перевести", "перевести переведу переведешь переведёшь переведет переведёт переведем переведём переведете переведёте переведут перевел перевёл перевела перевело перевели переведи переведите", { notes: "Aspectual partner переводить excluded." }),
  family("день", "день дня дню днем днём дне дни дней дням днями днях"),
  family("баланс", "баланс баланса балансу балансом балансе балансы балансов балансам балансами балансах"),
  family("банкомат", "банкомат банкомата банкомату банкоматом банкомате банкоматы банкоматов банкоматам банкоматами банкоматах"),
  family("узнать", "узнать узнаю узнаешь узнает узнаем узнаете узнают узнал узнала узнало узнали узнай узнайте", { notes: "Aspectual partner узнавать excluded." }),
  family("музыка", "музыка музыки музыке музыку музыкой музыкою музык музыкам музыками музыках"),
  family("перевод", "перевод перевода переводу переводом переводе переводы переводов переводам переводами переводах"),
  family("будильник", "будильник будильника будильнику будильником будильнике будильники будильников будильникам будильниками будильниках"),
  family("сделать", "сделать сделаю сделаешь сделает сделаем сделаете сделают сделал сделала сделало сделали сделай сделайте"),
  family("поставить", "поставить поставлю поставишь поставит поставим поставите поставят поставил поставила поставило поставили поставь поставьте"),
  family("номер", "номер номера номеру номером номере номера номеров номерам номерами номерах"),
  family("показать", "показать покажу покажешь покажет покажем покажете покажут показал показала показало показали покажи покажите"),
  family("смотреть", "смотреть смотрю смотришь смотрит смотрим смотрите смотрят смотрел смотрела смотрело смотрели смотри"),
  family("время", "время времени временем времена времен времён временам временами временах"),
  family("банк", "банк банку банком банке банки банков банкам банками банках", { ambiguity: "excluded_ambiguous_form:банка", notes: "банка is excluded because it can be BANK-genitive or JAR-nominative without contextual morphology." }),
  family("телефон", "телефон телефона телефону телефоном телефоне телефоны телефонов телефонам телефонами телефонах"),
  family("погода", "погода погоды погоде погоду погодой погодою погод погодам погодами погодах"),
  family("курс", "курс курса курсу курсом курсе курсы курсов курсам курсами курсах"),
  family("звонок", "звонок звонка звонку звонком звонке звонки звонков звонкам звонками звонках"),
  family("сказать", "сказать скажу скажешь скажет скажем скажете скажут сказал сказала сказало сказали скажи скажите"),
  family("песня", "песня песни песне песню песней песнею песен песням песнями песнях"),
  family("таймер", "таймер таймера таймеру таймером таймере таймеры таймеров таймерам таймерами таймерах"),
  family("кредит", "кредит кредита кредиту кредитом кредите кредиты кредитов кредитам кредитами кредитах"),
  family("счёт", "счет счёт счета счёта счету счёту счетом счётом счете счёте счеты счёты счетов счётов счетам счётам счетами счётами счетах счётах", { notes: "е/ё spelling variants are one pronunciation family." }),
  family("платёж", "платеж платёж платежа платёжа платежу платёжу платежом платёжом платеже платёже платежи платежей платежам платежами платежах", { notes: "е/ё metadata spelling variants are grouped." }),
  family("год", "год года году годом годе годы годов годам годами годах"),
  family("страна", "страна страны стране страну страной страною стран странам странами странах"),
  family("город", "город города городу городом городе города городов городам городами городах"),
  family("язык", "язык языка языку языком языке языки языков языкам языками языках"),
  family("рубль", "рубль рубля рублю рублем рублём рубле рубли рублей рублям рублями рублях", { notes: "Orthographic е/ё variants grouped." }),
  family("доллар", "доллар доллара доллару долларом долларе доллары долларов долларам долларами долларах"),
  family("приложение", "приложение приложения приложению приложением приложении приложения приложений приложениям приложениями приложениях"),
  family("телеканал", "телеканал телеканала телеканалу телеканалом телеканале телеканалы телеканалов телеканалам телеканалами телеканалах"),
  family("телевизор", "телевизор телевизора телевизору телевизором телевизоре телевизоры телевизоров телевизорам телевизорами телевизорах"),
  family("кино", "кино", { notes: "Indeclinable noun." }),
  family("видео", "видео", { notes: "Indeclinable noun." }),
  family("свет", "свет света свету светом свете света светов светам светами светах"),
  family("яркость", "яркость яркости яркостью яркостей яркостям яркостями яркостях"),
  family("новость", "новость новости новостью новостей новостям новостями новостях"),
  family("температура", "температура температуры температуре температуру температурой температурою температур температурам температурами температурах"),
  family("дата", "дата даты дате дату датой датою дат датам датами датах"),
  family("минута", "минута минуты минуте минуту минутой минутою минут минутам минутами минутах"),
  family("час", "час часа часу часом часе часы часов часам часами часах"),
  family("сумма", "сумма суммы сумме сумму суммой суммою сумм суммам суммами суммах"),
  family("бонус", "бонус бонуса бонусу бонусом бонусе бонусы бонусов бонусам бонусами бонусах"),
  family("комиссия", "комиссия комиссии комиссию комиссией комиссиею комиссий комиссиям комиссиями комиссиях"),
  family("лимит", "лимит лимита лимиту лимитом лимите лимиты лимитов лимитам лимитами лимитах"),
  family("трек", "трек трека треку треком треке треки треков трекам треками треках"),
  family("вызов", "вызов вызова вызову вызовом вызове вызовы вызовов вызовам вызовами вызовах"),
  family("рассказать", "рассказать расскажу расскажешь расскажет расскажем расскажете расскажут рассказал рассказала рассказало рассказали расскажи расскажите"),
  family("позвонить", "позвонить позвоню позвонишь позвонит позвоним позвоните позвонят позвонил позвонила позвонило позвонили позвони"),
  family("записать", "записать запишу запишешь запишет запишем запишете запишут записал записала записало записали запиши запишите"),
  family("открыть", "открыть открою откроешь откроет откроем откроете откроют открыл открыла открыло открыли открой откройте"),
  family("оплатить", "оплатить оплачу оплатишь оплатит оплатим оплатите оплатят оплатил оплатила оплатило оплатили оплати"),
  family("пополнить", "пополнить пополню пополнишь пополнит пополним пополните пополнят пополнил пополнила пополнило пополнили пополни"),
  family("купить", "купить куплю купишь купит купим купите купят купил купила купило купили купи"),
  family("закрыть", "закрыть закрою закроешь закроет закроем закроете закроют закрыл закрыла закрыло закрыли закрой закройте"),
  family("оформить", "оформить оформлю оформишь оформит оформим оформите оформят оформил оформила оформило оформили оформи"),
  family("посмотреть", "посмотреть посмотрю посмотришь посмотрит посмотрим посмотрите посмотрят посмотрел посмотрела посмотрело посмотрели посмотри"),
  family("запустить", "запустить запущу запустишь запустит запустим запустите запустят запустил запустила запустило запустили запусти"),
  family("выключить", "выключить выключу выключишь выключит выключим выключите выключат выключил выключила выключило выключили выключи"),
  family("отключить", "отключить отключу отключишь отключит отключим отключите отключат отключил отключила отключило отключили отключи"),
  family("подключить", "подключить подключу подключишь подключит подключим подключите подключат подключил подключила подключило подключили подключи"),
  family("установить", "установить установлю установишь установит установим установите установят установил установила установило установили установи"),
  family("разбудить", "разбудить разбужу разбудишь разбудит разбудим разбудите разбудят разбудил разбудила разбудило разбудили разбуди"),
  family("помочь", "помочь помогу поможешь поможет поможем поможете помогут помог помогла помогло помогли помоги помогите"),
  family("переключить", "переключить переключу переключишь переключит переключим переключите переключат переключил переключила переключило переключили переключи"),
  family("салют", "салют салюта салюту салютом салюте салюты салютов салютам салютами салютах", { familyType: "assistant_name_or_common_noun_comparator", ambiguity: "assistant_invocation_vs_common_noun_unresolved", notes: "Comparator only; assistant semantics receive no ranking benefit." }),
  family("афина", "афина афины афине афину афиной афиною афин", { contentWord: false, familyType: "assistant_name_comparator", notes: "Proper-name comparator only." }),
  family("джой", "джой джоя джою джоем джое", { contentWord: false, familyType: "assistant_name_comparator", notes: "Proper-name comparator only; monosyllabic." }),
];

function normalizeText(value) {
  if (value === null || value === undefined) return "";
  const normalized = String(value).normalize("NFKC").toLowerCase();
  return normalized
    .replace(/[\p{P}\p{S}]+/gu, " ")
    .trim()
    .split(/\s+/u)
    .filter(Boolean)
    .join(" ");
}

function sha256(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex");
}

function quantile(values, probability) {
  if (values.length === 0) return null;
  const ordered = [...values].sort((a, b) => a - b);
  if (ordered.length === 1) return ordered[0];
  const index = (ordered.length - 1) * probability;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  if (lower === upper) return ordered[lower];
  return ordered[lower] * (upper - index) + ordered[upper] * (index - lower);
}

function syllables(token) {
  return [...token].filter((character) => RUSSIAN_VOWELS.has(character)).length;
}

function increment(map, key, amount = 1) {
  map.set(key, (map.get(key) ?? 0) + amount);
}

function sortedCounter(map) {
  return [...map.entries()].sort((left, right) => right[1] - left[1] || String(left[0]).localeCompare(String(right[0]), "ru"));
}

function neighborGroup(token) {
  if (ASSISTANT_NAMES.has(token)) return "<ASSISTANT_NAME>";
  if (WHICH_FORMS.has(token)) return "<КАКОЙ_КАКАЯ_*>";
  return formOwners?.get(token) ? `<LEMMA:${formOwners.get(token)}>` : token;
}

function round(value, digits = 6) {
  if (value === null || value === undefined) return value;
  const factor = 10 ** digits;
  return Math.round((value + Number.EPSILON) * factor) / factor;
}

async function loadRows() {
  const rows = [];
  const seenIds = new Set();
  const inputFiles = {};
  let malformedJsonLines = 0;
  let nullTranscripts = 0;
  let emptyNormalizedTranscripts = 0;

  for (const split of SPLITS) {
    const filePath = path.join(metadataDir, `farfield_${split}.jsonl`);
    if (!fs.existsSync(filePath)) throw new Error(`Missing metadata: ${filePath}`);
    const stream = fs.createReadStream(filePath, { encoding: "utf8" });
    const reader = readline.createInterface({ input: stream, crlfDelay: Infinity });
    let splitRows = 0;
    let lineNumber = 0;
    let splitDurationSeconds = 0;
    for await (const line of reader) {
      lineNumber += 1;
      if (!line.trim()) continue;
      let raw;
      try {
        raw = JSON.parse(line);
      } catch (error) {
        malformedJsonLines += 1;
        throw new Error(`Malformed JSON ${filePath}:${lineNumber}: ${error.message}`);
      }
      if (raw.source !== SOURCE || raw.revision !== REVISION || raw.domain !== "farfield" || raw.split !== split) {
        throw new Error(`Unexpected source/revision/domain/split at ${filePath}:${lineNumber}`);
      }
      if (!raw.utterance_id || seenIds.has(raw.utterance_id)) {
        throw new Error(`Missing or duplicate utterance_id at ${filePath}:${lineNumber}`);
      }
      const duration = Number(raw.duration);
      if (!Number.isFinite(duration) || duration <= 0) {
        throw new Error(`Invalid duration at ${filePath}:${lineNumber}`);
      }
      seenIds.add(raw.utterance_id);
      if (raw.transcription === null || raw.transcription === undefined) nullTranscripts += 1;
      const transcript = normalizeText(raw.transcription);
      if (!transcript) emptyNormalizedTranscripts += 1;
      const tokens = transcript ? transcript.split(" ") : [];
      rows.push({
        utteranceId: raw.utterance_id,
        split,
        rowIndex: Number(raw.row_index),
        duration,
        transcript,
        tokens,
      });
      splitRows += 1;
      splitDurationSeconds += duration;
    }
    if (splitRows !== EXPECTED_ROWS[split]) {
      throw new Error(`${filePath}: rows=${splitRows}, expected=${EXPECTED_ROWS[split]}`);
    }
    inputFiles[split] = {
      path: filePath,
      rows: splitRows,
      hours: splitDurationSeconds / 3600,
      sha256: sha256(filePath),
    };
  }

  rows.sort((left, right) => SPLITS.indexOf(left.split) - SPLITS.indexOf(right.split) || left.rowIndex - right.rowIndex);
  return {
    rows,
    qc: {
      total_rows: rows.length,
      unique_utterance_ids: seenIds.size,
      duplicate_utterance_ids: rows.length - seenIds.size,
      malformed_json_lines: malformedJsonLines,
      null_transcripts: nullTranscripts,
      empty_normalized_transcripts: emptyNormalizedTranscripts,
      input_files: inputFiles,
    },
  };
}

function buildVocabulary(rows) {
  const vocabulary = new Map();
  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const row = rows[rowIndex];
    const localCounts = new Map();
    for (const token of row.tokens) {
      increment(localCounts, token);
      if (!vocabulary.has(token)) vocabulary.set(token, { occurrences: 0, utteranceRows: new Set() });
      const stats = vocabulary.get(token);
      stats.occurrences += 1;
      stats.utteranceRows.add(rowIndex);
    }
  }
  return vocabulary;
}

// Weighted grapheme approximation.  It is intentionally conservative and is
// not represented as a true G2P model.
const NEAR_GROUPS = ["бп", "вф", "гкх", "дт", "жшщ", "зсц", "аея", "оё", "иы", "у ю".replace(" ", ""), "еэ"];
const nearPairs = new Set();
for (const group of NEAR_GROUPS) {
  for (const left of group) for (const right of group) nearPairs.add(`${left}:${right}`);
}

function substitutionCost(left, right) {
  if (left === right) return 0;
  if (nearPairs.has(`${left}:${right}`)) return 0.35;
  if ((left === "ь" || left === "ъ" || right === "ь" || right === "ъ")) return 0.45;
  if ((left === "й" && right === "и") || (left === "и" && right === "й")) return 0.4;
  return 1;
}

function weightedDistance(left, right) {
  const previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let i = 1; i <= left.length; i += 1) {
    let diagonal = previous[0];
    previous[0] = i;
    for (let j = 1; j <= right.length; j += 1) {
      const above = previous[j];
      previous[j] = Math.min(
        previous[j] + 1,
        previous[j - 1] + 1,
        diagonal + substitutionCost(left[i - 1], right[j - 1]),
      );
      diagonal = above;
    }
  }
  return previous[right.length];
}

function similarity(left, right) {
  return 1 - weightedDistance(left, right) / Math.max(left.length, right.length, 1);
}

function almostPrefix(targetForm, otherToken) {
  if (targetForm.length < 4 || otherToken.length <= targetForm.length) return false;
  if (otherToken.startsWith(targetForm)) return true;
  const prefix = otherToken.slice(0, targetForm.length);
  return similarity(targetForm, prefix) >= 0.9;
}

function riskOrder(value) {
  return { LOW: 0, MEDIUM: 1, HIGH: 2 }[value] ?? 3;
}

function boundaryRisk(row) {
  if (row.first_pct > 40 || row.middle_pct < 50 || row.last_pct > 50) return "HIGH";
  if (row.first_pct > 20 || row.middle_pct < 65 || row.last_pct > 35) return "MEDIUM";
  return "LOW";
}

function templateRisk(row) {
  const strongestNeighbor = Math.max(
    row.dominant_previous_pct,
    row.dominant_next_pct,
    row.dominant_previous_group_pct,
    row.dominant_next_group_pct,
  );
  if (
    strongestNeighbor >= 80
    || row.dominant_position_index_pct >= 80
    || row.first_or_after_assistant_pct >= 90
    || row.dominant_transcript_pct >= 80
  ) return "HIGH";
  if (
    strongestNeighbor >= 50
    || row.dominant_position_index_pct >= 60
    || row.first_or_after_assistant_pct >= 75
    || row.dominant_transcript_pct >= 40
  ) return "MEDIUM";
  return "LOW";
}

function durationRisk(median, corpusMedian) {
  const ratio = median / corpusMedian;
  if (ratio < 0.65 || ratio > 1.5) return "HIGH";
  if (ratio < 0.8 || ratio > 1.25) return "MEDIUM";
  return "LOW";
}

function splitBalanceRisk(row) {
  if (row.positive_utterances < 100) return "NOT_ASSESSED";
  const largestShare = Math.max(row.train_positives, row.validation_positives, row.test_positives)
    / row.positive_utterances;
  if (row.train_positives < 50 || row.validation_positives < 5 || row.test_positives < 5 || largestShare > 0.9) return "HIGH";
  if (row.validation_positives < 10 || row.test_positives < 10 || largestShare > 0.85) return "MEDIUM";
  return "LOW";
}

function prefixRisk(row) {
  const ratio = row.prefix_confusable_utterances / Math.max(row.positive_utterances, 1);
  if (row.prefix_confusable_utterances >= 50 || ratio >= 0.1) return "HIGH";
  if (row.prefix_confusable_utterances >= 10 || ratio >= 0.02) return "MEDIUM";
  return "LOW";
}

function selectionTier(row) {
  if (!row.content_word) return "COMPARATOR_ONLY";
  if (row.lemma_syllables < 2 || row.lemma_syllables > 4) return "ACOUSTIC_LENGTH_FAIL";
  const preferredGeometry = row.middle_pct >= 50 && row.first_pct <= 40 && row.context_diversity >= 0.8;
  if (
    row.positive_utterances >= 500
    && row.middle_pct >= 60
    && row.first_pct <= 30
    && row.context_diversity >= 0.9
  ) return "STRICT_PASS";
  if (row.positive_utterances >= 400 && preferredGeometry) return "PREFERRED_PASS";
  if (row.positive_utterances >= 300 && preferredGeometry) return "ALLOWED_300_PASS";
  if (row.positive_utterances >= 100) return "NEAR_MISS";
  return "LOW_COUNT";
}

function viabilityBand(row) {
  if (["STRICT_PASS", "PREFERRED_PASS", "ALLOWED_300_PASS"].includes(row.selection_tier)) return 0;
  const geometry = row.middle_pct >= 50 && row.first_pct <= 40 && row.context_diversity >= 0.8;
  const acousticLength = row.lemma_syllables >= 2 && row.lemma_syllables <= 4;
  if (row.content_word && acousticLength && geometry && row.positive_utterances >= 200) return 1;
  if (row.content_word && row.selection_tier === "ACOUSTIC_LENGTH_FAIL" && geometry && row.positive_utterances >= 300) return 2;
  if (row.content_word && acousticLength && geometry && row.positive_utterances >= 100) return 3;
  if (row.content_word && row.positive_utterances >= 100) return 4;
  if (row.content_word) return 5;
  return 6;
}

function topCounter(map, denominator, limit = 10) {
  return sortedCounter(map).slice(0, limit).map(([token, count]) => ({
    token,
    count,
    pct: denominator ? 100 * count / denominator : 0,
  }));
}

function analyzeFamily(spec, rows, vocabulary, corpusMedianDuration) {
  const declaredSet = new Set(spec.declaredForms);
  const observedForms = spec.declaredForms.filter((form) => vocabulary.has(form));
  const observedSet = new Set(observedForms);
  const formOccurrences = new Map();
  const formUtterances = new Map();
  const splitPositives = new Map(SPLITS.map((split) => [split, 0]));
  const positiveRowIndices = new Set();
  const durations = [];
  const transcripts = new Set();
  const positions = new Map([["first", 0], ["middle", 0], ["last", 0]]);
  const previousTokens = new Map();
  const nextTokens = new Map();
  const previousGroups = new Map();
  const nextGroups = new Map();
  const neighborContexts = new Map();
  const positionIndices = new Map();
  let occurrences = 0;
  let durationSeconds = 0;
  let firstOrAfterAssistant = 0;
  let multiOccurrencePositiveUtterances = 0;

  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const row = rows[rowIndex];
    let rowOccurrenceCount = 0;
    const rowForms = new Set();
    for (let index = 0; index < row.tokens.length; index += 1) {
      const token = row.tokens[index];
      if (!observedSet.has(token)) continue;
      rowOccurrenceCount += 1;
      rowForms.add(token);
      occurrences += 1;
      increment(formOccurrences, token);
      const position = index === 0 ? "first" : (index === row.tokens.length - 1 ? "last" : "middle");
      increment(positions, position);
      increment(positionIndices, index);
      const previous = index === 0 ? "<BOS>" : row.tokens[index - 1];
      const next = index === row.tokens.length - 1 ? "<EOS>" : row.tokens[index + 1];
      increment(previousTokens, previous);
      increment(nextTokens, next);
      increment(previousGroups, neighborGroup(previous));
      increment(nextGroups, neighborGroup(next));
      increment(neighborContexts, `${previous} | ${next}`);
      if (index === 0 || ASSISTANT_NAMES.has(previous)) firstOrAfterAssistant += 1;
    }
    if (rowOccurrenceCount === 0) continue;
    positiveRowIndices.add(rowIndex);
    increment(splitPositives, row.split);
    durationSeconds += row.duration;
    durations.push(row.duration);
    transcripts.add(row.transcript);
    if (rowOccurrenceCount > 1) multiOccurrencePositiveUtterances += 1;
    for (const form of rowForms) increment(formUtterances, form);
  }

  const positiveUtterances = positiveRowIndices.size;
  const negativeRowIndices = [];
  for (let index = 0; index < rows.length; index += 1) {
    if (!positiveRowIndices.has(index)) negativeRowIndices.push(index);
  }

  const negativeTokenOccurrences = new Map();
  const negativeTokenRows = new Map();
  const negativeTokenNoninitialRows = new Map();
  const negativeTokenPositions = new Map();
  for (const rowIndex of negativeRowIndices) {
    const local = new Map();
    for (let tokenIndex = 0; tokenIndex < rows[rowIndex].tokens.length; tokenIndex += 1) {
      const token = rows[rowIndex].tokens[tokenIndex];
      increment(local, token);
      if (!negativeTokenPositions.has(token)) negativeTokenPositions.set(token, new Map([["first", 0], ["middle", 0], ["last", 0]]));
      const position = tokenIndex === 0 ? "first" : (tokenIndex === rows[rowIndex].tokens.length - 1 ? "last" : "middle");
      increment(negativeTokenPositions.get(token), position);
      if (tokenIndex > 0) {
        if (!negativeTokenNoninitialRows.has(token)) negativeTokenNoninitialRows.set(token, new Set());
        negativeTokenNoninitialRows.get(token).add(rowIndex);
      }
    }
    for (const [token, count] of local.entries()) {
      increment(negativeTokenOccurrences, token, count);
      if (!negativeTokenRows.has(token)) negativeTokenRows.set(token, new Set());
      negativeTokenRows.get(token).add(rowIndex);
    }
  }

  const targetFormsForSimilarity = observedForms.filter((form) => form.length >= 4);
  const similarityForms = targetFormsForSimilarity.length ? targetFormsForSimilarity : observedForms;
  const closeForms = [];
  const prefixForms = [];
  const closeNegativeRows = new Set();
  const closeNegativeNoninitialRows = new Set();
  const prefixNegativeRows = new Set();
  let prefixConfusableCount = 0;

  for (const [token, tokenOccurrences] of negativeTokenOccurrences.entries()) {
    if (!RUSSIAN_TOKEN.test(token) || declaredSet.has(token)) continue;
    let bestSimilarity = 0;
    let closestTargetForm = "";
    let isPrefix = false;
    for (const form of similarityForms) {
      const value = similarity(form, token);
      if (value > bestSimilarity) {
        bestSimilarity = value;
        closestTargetForm = form;
      }
      if (almostPrefix(form, token)) isPrefix = true;
    }
    const tokenRows = negativeTokenRows.get(token) ?? new Set();
    if (isPrefix) {
      prefixConfusableCount += tokenOccurrences;
      for (const rowIndex of tokenRows) prefixNegativeRows.add(rowIndex);
      prefixForms.push({ token, occurrences: tokenOccurrences, utterances: tokenRows.size, closest_target_form: closestTargetForm, similarity: bestSimilarity });
    }
    const lengthRatio = Math.min(token.length, closestTargetForm.length || token.length) / Math.max(token.length, closestTargetForm.length || token.length);
    if (bestSimilarity >= 0.7 && lengthRatio >= 0.6) {
      for (const rowIndex of tokenRows) closeNegativeRows.add(rowIndex);
      for (const rowIndex of negativeTokenNoninitialRows.get(token) ?? []) closeNegativeNoninitialRows.add(rowIndex);
      const tokenPositions = negativeTokenPositions.get(token) ?? new Map();
      closeForms.push({
        token,
        occurrences: tokenOccurrences,
        utterances: tokenRows.size,
        closest_target_form: closestTargetForm,
        similarity: bestSimilarity,
        causal_prefix: isPrefix,
        first_pct: tokenOccurrences ? 100 * (tokenPositions.get("first") ?? 0) / tokenOccurrences : 0,
      });
    }
  }

  closeForms.sort((left, right) => right.similarity - left.similarity || right.utterances - left.utterances || left.token.localeCompare(right.token, "ru"));
  prefixForms.sort((left, right) => right.utterances - left.utterances || right.similarity - left.similarity || left.token.localeCompare(right.token, "ru"));

  const topPrevious = topCounter(previousTokens, occurrences, 10);
  const topNext = topCounter(nextTokens, occurrences, 10);
  const topPreviousGroups = topCounter(previousGroups, occurrences, 10);
  const topNextGroups = topCounter(nextGroups, occurrences, 10);
  const topNeighbors = topCounter(neighborContexts, occurrences, 10);
  const topPositions = topCounter(positionIndices, occurrences, 10);
  const transcriptCounts = new Map();
  for (const rowIndex of positiveRowIndices) increment(transcriptCounts, rows[rowIndex].transcript);
  const topTranscripts = topCounter(transcriptCounts, positiveUtterances, 10);

  const result = {
    lemma: spec.lemma,
    family_type: spec.familyType,
    content_word: spec.contentWord,
    lemma_syllables: syllables(spec.lemma),
    included_forms: spec.declaredForms.join("|"),
    observed_forms: observedForms.join("|"),
    counts_per_form: spec.declaredForms.map((form) => `${form}:${formOccurrences.get(form) ?? 0}`).join("|"),
    utterances_per_form: spec.declaredForms.map((form) => `${form}:${formUtterances.get(form) ?? 0}`).join("|"),
    declared_form_count: spec.declaredForms.length,
    distinct_forms: observedForms.length,
    positive_utterances: positiveUtterances,
    total_occurrences: occurrences,
    multi_occurrence_positive_utterances: multiOccurrencePositiveUtterances,
    negative_utterances: rows.length - positiveUtterances,
    positive_hours: durationSeconds / 3600,
    train_positives: splitPositives.get("train"),
    validation_positives: splitPositives.get("validation"),
    test_positives: splitPositives.get("test"),
    first_pct: occurrences ? 100 * positions.get("first") / occurrences : 0,
    middle_pct: occurrences ? 100 * positions.get("middle") / occurrences : 0,
    last_pct: occurrences ? 100 * positions.get("last") / occurrences : 0,
    unique_normalized_transcripts: transcripts.size,
    context_diversity: positiveUtterances ? transcripts.size / positiveUtterances : 0,
    median_utterance_duration_seconds: quantile(durations, 0.5),
    p10_utterance_duration_seconds: quantile(durations, 0.1),
    p90_utterance_duration_seconds: quantile(durations, 0.9),
    median_duration_vs_corpus_ratio: positiveUtterances ? quantile(durations, 0.5) / corpusMedianDuration : 0,
    first_or_after_assistant_pct: occurrences ? 100 * firstOrAfterAssistant / occurrences : 0,
    dominant_transcript: topTranscripts[0]?.token ?? "",
    dominant_transcript_pct: topTranscripts[0]?.pct ?? 0,
    dominant_previous_token: topPrevious[0]?.token ?? "",
    dominant_previous_pct: topPrevious[0]?.pct ?? 0,
    dominant_previous_group: topPreviousGroups[0]?.token ?? "",
    dominant_previous_group_pct: topPreviousGroups[0]?.pct ?? 0,
    dominant_next_token: topNext[0]?.token ?? "",
    dominant_next_pct: topNext[0]?.pct ?? 0,
    dominant_next_group: topNextGroups[0]?.token ?? "",
    dominant_next_group_pct: topNextGroups[0]?.pct ?? 0,
    dominant_neighbor_context: topNeighbors[0]?.token ?? "",
    dominant_neighbor_context_pct: topNeighbors[0]?.pct ?? 0,
    dominant_position_index: topPositions[0]?.token ?? "",
    dominant_position_index_pct: topPositions[0]?.pct ?? 0,
    top_previous_tokens: topPrevious.map((item) => `${item.token}:${item.count}`).join("|"),
    top_next_tokens: topNext.map((item) => `${item.token}:${item.count}`).join("|"),
    top_previous_groups: topPreviousGroups.map((item) => `${item.token}:${item.count}`).join("|"),
    top_next_groups: topNextGroups.map((item) => `${item.token}:${item.count}`).join("|"),
    close_negative_forms: closeForms.length,
    confusable_negative_utterances: closeNegativeRows.size,
    confusable_negative_noninitial_utterances: closeNegativeNoninitialRows.size,
    top_10_confusable_forms: closeForms.slice(0, 10).map((item) => `${item.token}:${item.utterances}@${item.similarity.toFixed(3)}#first=${item.first_pct.toFixed(1)}${item.causal_prefix ? "*" : ""}`).join("|"),
    prefix_confusable_count: prefixConfusableCount,
    prefix_confusable_utterances: prefixNegativeRows.size,
    top_prefix_confusables: prefixForms.slice(0, 10).map((item) => `${item.token}:${item.utterances}`).join("|"),
    morphology_method: "curated_explicit_inflection_catalogue",
    ambiguity: spec.ambiguity,
    notes: spec.notes,
  };
  result.boundary_risk = boundaryRisk(result);
  result.template_shortcut_risk = templateRisk(result);
  result.duration_shortcut_risk = durationRisk(result.median_utterance_duration_seconds || corpusMedianDuration, corpusMedianDuration);
  result.official_split_balance_risk = splitBalanceRisk(result);
  result.prefix_risk = prefixRisk(result);
  result.selection_tier = selectionTier(result);
  result.ranking_band = viabilityBand(result);

  // Internal reconciliation checks.
  if (result.train_positives + result.validation_positives + result.test_positives !== result.positive_utterances) {
    throw new Error(`${spec.lemma}: split positives do not reconcile`);
  }
  if ([...formOccurrences.values()].reduce((sum, value) => sum + value, 0) !== result.total_occurrences) {
    throw new Error(`${spec.lemma}: per-form occurrences do not reconcile`);
  }
  if ([...positions.values()].reduce((sum, value) => sum + value, 0) !== result.total_occurrences) {
    throw new Error(`${spec.lemma}: position counts do not reconcile`);
  }
  return { result, detail: { closeForms, prefixForms, topPrevious, topNext, topPreviousGroups, topNextGroups, topNeighbors, topPositions, topTranscripts } };
}

function rankingComparator(left, right) {
  return left.ranking_band - right.ranking_band
    || riskOrder(left.boundary_risk) - riskOrder(right.boundary_risk)
    || riskOrder(left.template_shortcut_risk) - riskOrder(right.template_shortcut_risk)
    || riskOrder(left.official_split_balance_risk) - riskOrder(right.official_split_balance_risk)
    || right.middle_pct - left.middle_pct
    || riskOrder(left.prefix_risk) - riskOrder(right.prefix_risk)
    || right.positive_utterances - left.positive_utterances
    || right.context_diversity - left.context_diversity
    || right.confusable_negative_utterances - left.confusable_negative_utterances
    || left.lemma.localeCompare(right.lemma, "ru");
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "boolean") return value ? "true" : "false";
  const text = String(value);
  if (/[",\r\n]/.test(text)) return `"${text.replaceAll('"', '""')}"`;
  return text;
}

// RFC 4180-compatible parser used only for a deterministic structural
// round-trip check.  Keeping the audit on Node's standard library makes the
// published analysis script runnable without project-local dependencies.
function parseCsv(text) {
  const parsed = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        cell += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        cell += character;
      }
    } else if (character === '"' && cell.length === 0) {
      quoted = true;
    } else if (character === ",") {
      row.push(cell);
      cell = "";
    } else if (character === "\n") {
      if (cell.endsWith("\r")) cell = cell.slice(0, -1);
      row.push(cell);
      parsed.push(row);
      row = [];
      cell = "";
    } else {
      cell += character;
    }
  }
  if (quoted) throw new Error("Unterminated quoted CSV cell");
  if (cell.length || row.length) {
    row.push(cell);
    parsed.push(row);
  }
  return parsed;
}

const { rows, qc } = await loadRows();
if (qc.total_rows !== Object.values(EXPECTED_ROWS).reduce((sum, value) => sum + value, 0)) {
  throw new Error("Unexpected total metadata row count");
}
const vocabulary = buildVocabulary(rows);
const corpusMedianDuration = quantile(rows.map((row) => row.duration), 0.5);

// No exact form may be assigned to two different lemma families.  This is a
// conservative guard against silent morphology ambiguity.
const formOwners = new Map();
for (const spec of FAMILY_SPECS) {
  for (const form of spec.declaredForms) {
    if (formOwners.has(form)) {
      throw new Error(`Form ${form} assigned to both ${formOwners.get(form)} and ${spec.lemma}`);
    }
    formOwners.set(form, spec.lemma);
  }
}

const unmappedHighFrequencyTokens = [...vocabulary.entries()]
  .filter(([token, stats]) => RUSSIAN_TOKEN.test(token) && !formOwners.has(token) && stats.utteranceRows.size >= 20)
  .map(([token, stats]) => ({ token, utterances: stats.utteranceRows.size, occurrences: stats.occurrences, syllables: syllables(token) }))
  .sort((left, right) => right.utterances - left.utterances || right.occurrences - left.occurrences || left.token.localeCompare(right.token, "ru"));

const analyzed = FAMILY_SPECS.map((spec) => analyzeFamily(spec, rows, vocabulary, corpusMedianDuration));
const records = analyzed.map((item) => item.result).sort(rankingComparator);
records.forEach((record, index) => { record.ranking = index + 1; });
const detailsByLemma = Object.fromEntries(analyzed.map((item) => [item.result.lemma, item.detail]));

const headers = [
  "ranking",
  "ranking_band",
  "selection_tier",
  "lemma",
  "family_type",
  "content_word",
  "lemma_syllables",
  "included_forms",
  "observed_forms",
  "counts_per_form",
  "utterances_per_form",
  "declared_form_count",
  "distinct_forms",
  "positive_utterances",
  "total_occurrences",
  "multi_occurrence_positive_utterances",
  "negative_utterances",
  "positive_hours",
  "train_positives",
  "validation_positives",
  "test_positives",
  "first_pct",
  "middle_pct",
  "last_pct",
  "unique_normalized_transcripts",
  "context_diversity",
  "median_utterance_duration_seconds",
  "p10_utterance_duration_seconds",
  "p90_utterance_duration_seconds",
  "median_duration_vs_corpus_ratio",
  "boundary_risk",
  "first_or_after_assistant_pct",
  "dominant_transcript",
  "dominant_transcript_pct",
  "dominant_previous_token",
  "dominant_previous_pct",
  "dominant_previous_group",
  "dominant_previous_group_pct",
  "dominant_next_token",
  "dominant_next_pct",
  "dominant_next_group",
  "dominant_next_group_pct",
  "dominant_neighbor_context",
  "dominant_neighbor_context_pct",
  "dominant_position_index",
  "dominant_position_index_pct",
  "top_previous_tokens",
  "top_next_tokens",
  "top_previous_groups",
  "top_next_groups",
  "template_shortcut_risk",
  "duration_shortcut_risk",
  "official_split_balance_risk",
  "close_negative_forms",
  "confusable_negative_utterances",
  "confusable_negative_noninitial_utterances",
  "top_10_confusable_forms",
  "prefix_confusable_count",
  "prefix_confusable_utterances",
  "top_prefix_confusables",
  "prefix_risk",
  "morphology_method",
  "ambiguity",
  "notes",
];

const roundedFields = new Map([
  ["positive_hours", 6],
  ["first_pct", 4], ["middle_pct", 4], ["last_pct", 4],
  ["context_diversity", 6],
  ["median_utterance_duration_seconds", 6], ["p10_utterance_duration_seconds", 6], ["p90_utterance_duration_seconds", 6],
  ["median_duration_vs_corpus_ratio", 6],
  ["first_or_after_assistant_pct", 4],
  ["dominant_transcript_pct", 4], ["dominant_previous_pct", 4], ["dominant_next_pct", 4],
  ["dominant_previous_group_pct", 4], ["dominant_next_group_pct", 4],
  ["dominant_neighbor_context_pct", 4], ["dominant_position_index_pct", 4],
]);
const matrix = [headers, ...records.map((record) => headers.map((header) => {
  const value = record[header] ?? "";
  return roundedFields.has(header) && typeof value === "number" ? round(value, roundedFields.get(header)) : value;
}))];

const csv = matrix.map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
fs.mkdirSync(path.dirname(outputCsv), { recursive: true });
fs.writeFileSync(outputCsv, csv, "utf8");

const roundTripValues = parseCsv(fs.readFileSync(outputCsv, "utf8"));
if (roundTripValues.length !== matrix.length || roundTripValues[0].length !== headers.length) {
  throw new Error(`CSV round-trip shape mismatch: ${roundTripValues.length}x${roundTripValues[0]?.length}`);
}
if (roundTripValues.some((row) => row.length !== headers.length)) {
  throw new Error("CSV round-trip contains a row with the wrong column count");
}
if (new Set(headers).size !== headers.length) throw new Error("Duplicate CSV headers");
if (records.some((record) => !record.lemma || record.positive_utterances < 0 || record.total_occurrences < record.positive_utterances)) {
  throw new Error("Invalid candidate record detected");
}

const top20 = records.filter((record) => record.content_word).slice(0, 20);
const analysis = {
  protocol: {
    source: SOURCE,
    revision: REVISION,
    scope: "farfield metadata only; no audio/model/custom holdout access",
    normalization: "NFKC lowercase; Unicode punctuation/symbols to spaces; whitespace collapse",
    morphology_method: "curated explicit normal inflection forms; ambiguous forms excluded instead of guessed",
    phonetic_method: "weighted Cyrillic grapheme approximation; not G2P",
    position_denominator: "target-family occurrences",
    positive_utterance_rule: "each utterance counted once if it contains one or more family forms",
    positive_hours_rule: "sum each positive utterance duration once",
    ranking: "lexicographic transparent components: viability band, boundary risk, template risk, official-split balance, middle%, prefix risk, positives, diversity, hard-negative exposure",
  },
  qc: {
    ...qc,
    vocabulary_tokens: vocabulary.size,
    family_specs: FAMILY_SPECS.length,
    csv_rows: records.length,
    csv_columns: headers.length,
    csv_sha256: sha256(outputCsv),
    round_trip_rows: roundTripValues.length - 1,
    round_trip_columns: roundTripValues[0].length,
    corpus_median_duration_seconds: corpusMedianDuration,
    deterministic_fields_only: true,
  },
  top20,
  records,
  unmapped_high_frequency_tokens: unmappedHighFrequencyTokens,
  details_by_lemma: detailsByLemma,
  csv_verification: {
    parser: "built_in_rfc4180_round_trip",
    header_names_unique: true,
    every_row_has_declared_column_count: true,
  },
};
fs.mkdirSync(path.dirname(outputAnalysis), { recursive: true });
fs.writeFileSync(outputAnalysis, `${JSON.stringify(analysis, null, 2)}\n`, "utf8");

process.stdout.write(`${JSON.stringify({
  output_csv: outputCsv,
  output_analysis: outputAnalysis,
  metadata_rows: rows.length,
  null_transcripts: qc.null_transcripts,
  vocabulary_tokens: vocabulary.size,
  families: records.length,
  top20: top20.map((row) => `${row.lemma}:${row.positive_utterances}:${row.selection_tier}`),
}, null, 2)}\n`);
