// What a rider at a station now and then says (T-5887), in a language of the station's country.
// These are speech in that place, the same whatever language the game is read in, so they stay out
// of messages/. Every phrase is optional and there is no fallback language: where there is no phrase
// nobody speaks, and countries whose language changes from city to city are left out.

import type { Mood } from "./faces";

interface Phrases {
  /** answering the phone; `PHONE_IN` where it differs by country */
  phone?: string;
  /** morning, day, evening */
  greet?: readonly [string | null, string | null, string | null];
  /** asking the way to a line, `{line}` its name: worded so it takes no article or ending */
  line?: string;
  /** arriving: happy */
  here?: string;
  quick?: string;
  /** arriving after a long wait */
  finally?: string;
  /** arriving on a crowded platform */
  packed?: string;
}

const PHRASES: Record<string, Phrases> = {
  en: { phone: "hello?", greet: ["good morning", "good day", "good evening"], line: "where is {line}?", here: "we're here!", quick: "that was quick", finally: "finally", packed: "so packed" }, // i18n-ignore
  ja: { phone: "もしもし？", greet: ["おはよう", "こんにちは", "こんばんは"], line: "{line}はどこ？", here: "着いた！", quick: "早い！", finally: "やっと着いた", packed: "混んでる…" }, // i18n-ignore
  ko: { phone: "여보세요?", greet: ["안녕하세요", "안녕하세요", "안녕하세요"], line: "{line} 어디예요?", here: "도착!", quick: "벌써?", finally: "드디어", packed: "사람 많다…" }, // i18n-ignore
  "zh-Hans": { phone: "喂？", greet: ["早上好", "你好", "晚上好"], line: "{line}在哪儿？", here: "到了！", quick: "真快", finally: "终于到了", packed: "好挤啊" }, // i18n-ignore
  "zh-TW": { phone: "喂？", greet: ["早安", "你好", "你好"], line: "{line}在哪裡？", here: "到了！", quick: "好快", finally: "終於到了", packed: "好擠喔" }, // i18n-ignore
  yue: { phone: "喂？", greet: ["早晨", "你好", "你好"], line: "{line}喺邊？", here: "到喇！", quick: "好快", finally: "等咗好耐", packed: "好逼呀" }, // i18n-ignore
  es: { greet: ["buenos días", "buenas tardes", "buenas noches"], line: "{line}, ¿por dónde?", here: "¡llegamos!", quick: "¡qué rápido!", finally: "por fin", packed: "cuánta gente" }, // i18n-ignore
  pt: { greet: ["bom dia", "boa tarde", "boa noite"], line: "{line}, é por onde?", here: "chegamos!", quick: "já?", finally: "finalmente", packed: "quanta gente" }, // i18n-ignore
  fr: { phone: "allô ?", greet: ["bonjour", "bonjour", "bonsoir"], line: "{line}, c'est par où ?", here: "on y est !", quick: "déjà ?", finally: "enfin", packed: "quel monde" }, // i18n-ignore
  de: { phone: "hallo?", greet: ["guten Morgen", "guten Tag", "guten Abend"], line: "{line}, wo lang?", here: "da sind wir!", quick: "schon da?", finally: "na endlich", packed: "so voll hier" }, // i18n-ignore
  it: { phone: "pronto?", greet: ["buongiorno", "salve", "buonasera"], line: "{line}, da che parte?", here: "eccoci!", quick: "di già?", finally: "finalmente", packed: "che folla" }, // i18n-ignore
  nl: { phone: "hallo?", greet: ["goedemorgen", "goedemiddag", "goedenavond"], line: "waar is {line}?", here: "we zijn er!", quick: "nu al?", finally: "eindelijk", packed: "wat druk" }, // i18n-ignore
  pl: { phone: "halo?", greet: ["dzień dobry", "dzień dobry", "dobry wieczór"], line: "gdzie jest {line}?", here: "jesteśmy!", quick: "już?", finally: "nareszcie", packed: "ale tłok" }, // i18n-ignore
  ru: { phone: "алло?", greet: ["доброе утро", "добрый день", "добрый вечер"], line: "где {line}?", here: "приехали!", quick: "уже?", finally: "наконец-то", packed: "ну и толпа" }, // i18n-ignore
  tr: { phone: "alo?", greet: ["günaydın", "iyi günler", "iyi akşamlar"], line: "{line} nerede?", here: "geldik!", quick: "ne çabuk", finally: "sonunda", packed: "çok kalabalık" }, // i18n-ignore
  ar: { phone: "ألو؟", greet: ["صباح الخير", "مرحبا", "مساء الخير"], here: "وصلنا!", finally: "أخيرًا", packed: "زحمة" }, // i18n-ignore
  id: { phone: "halo?", greet: ["selamat pagi", "halo", "selamat malam"], line: "{line} di mana?", here: "sampai!", quick: "cepat ya", finally: "akhirnya", packed: "penuh banget" }, // i18n-ignore
  th: { phone: "ฮัลโหล?", greet: ["สวัสดี", "สวัสดี", "สวัสดี"], line: "{line} อยู่ไหน?", here: "ถึงแล้ว!", quick: "เร็วจัง", packed: "คนเยอะจัง" }, // i18n-ignore
  vi: { phone: "a lô?", greet: [null, "xin chào", null], line: "{line} ở đâu?", here: "đến rồi!", quick: "nhanh quá", packed: "đông quá" }, // i18n-ignore
};

/** The phone word by country, for the languages where it differs; a country not here has none. */
const PHONE_IN: Record<string, string> = {
  ES: "¿diga?", MX: "¿bueno?", AR: "¿hola?", UY: "¿hola?", CO: "¿aló?", PE: "¿aló?", CL: "¿aló?", VE: "¿aló?", EC: "¿aló?", // i18n-ignore
  BR: "alô?", PT: "estou?", // i18n-ignore
};

/** Each language's countries. */
const SPOKEN_IN: Record<string, string> = {
  en: "US CA GB IE AU NZ SG", ja: "JP", ko: "KR", "zh-Hans": "CN", "zh-TW": "TW", yue: "HK MO",
  es: "ES MX AR CL CO PE UY EC BO PY VE CR PA GT CU DO", pt: "BR PT", fr: "FR", de: "DE AT", it: "IT",
  nl: "NL", pl: "PL", ru: "RU", tr: "TR", ar: "SA AE QA KW BH OM JO LB SY IQ EG LY TN DZ MA YE",
  id: "ID", th: "TH", vi: "VN",
};
const SPOKEN = new Map(Object.entries(SPOKEN_IN).flatMap(([lang, at]) => at.split(" ").map((c) => [c, lang] as const)));

const ARRIVING: Record<Mood, readonly ("here" | "quick" | "finally" | "packed")[]> = {
  happy: ["here", "quick"],
  tired: ["finally"],
  sad: ["packed"],
};

/** What a rider of `mood` might say at a station of `country` at local hour `hour`, `lines` the
 * names they could ask the way to; null for nothing. One of the kinds of remark there is a phrase
 * for, with equal chances, then one of its phrases. */
export function phraseFor(country: string | null, mood: Mood, hour: number, lines: readonly string[], rand: () => number): string | null {
  const lang = country ? SPOKEN.get(country) : undefined;
  if (!country || !lang) return null;
  const p = PHRASES[lang];
  const pick = <T>(a: readonly T[]) => a[Math.floor(rand() * a.length)];
  const phone = mood === "sad" ? undefined : PHONE_IN[country] ?? p.phone;
  const greeting = mood === "happy" && hour >= 5 ? p.greet?.[hour < 12 ? 0 : hour < 18 ? 1 : 2] : null;
  // the name keeps its own text direction inside the sentence
  const ask = lines.length ? p.line?.replace("{line}", () => `\u2068${pick(lines)}\u2069`) : undefined;
  const kinds = [ARRIVING[mood].flatMap((k) => p[k] ?? []), [phone], [greeting], [ask]]
    .map((kind) => kind.filter((s): s is string => !!s))
    .filter((kind) => kind.length);
  if (!kinds.length) return null;
  const said = pick(pick(kinds));
  // Arabic reads right to left on a canvas drawn left to right
  return lang === "ar" ? `\u2067${said}\u2069` : said;
}
