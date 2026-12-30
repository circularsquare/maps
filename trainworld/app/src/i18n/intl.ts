// Number, list, date and name formatting by language (T-2583). No signals or DOM, so a worker or a Node
// check may import it; the current language's versions are in ./index.ts.

/** The game's languages, as BCP 47 tags; `en` is the source and the fallback (docs/localization.md).
 * Traditional Chinese is Taiwan's (zh-TW: 捷運, 公車), Simplified the mainland's. */
export const LANGS = ["en", "ja", "zh-Hans", "zh-TW", "es", "pt", "de", "fr", "tr", "ru", "ko", "ca", "id", "it", "pl", "ar"] as const;
export type Lang = (typeof LANGS)[number];
export const isLang = (s: string): s is Lang => (LANGS as readonly string[]).includes(s);
export const isRtl = (lang: Lang): boolean => lang === "ar";

/** The languages a player is offered: the Language row's list, and what a first visit may pick from the
 * browser. A language joins once its translation is complete and reviewed (docs/localization.md
 * "Releasing a language"); `?lang=<code>` opens any language and lists all of `PICKER` (T-2636). */
export const OFFERED: readonly Lang[] = ["en", "ja", "zh-Hans", "zh-TW", "es", "pt", "de", "fr", "tr", "ru", "ko", "ca", "id", "it", "pl", "ar"];
/** The Language row's list when previewing, in this order. */
export const PICKER: readonly Lang[] = ["en", "ja", "zh-Hans", "zh-TW", "es", "pt", "de", "fr", "tr", "ru", "ko", "ca", "id", "it", "pl", "ar"];

/** Each language's name in itself, as the Language row lists it; never translated. */
export const LANG_NAMES: Record<Lang, string> = { en: "English", ja: "日本語", "zh-Hans": "简体中文", "zh-TW": "繁體中文 (台灣)", es: "Español", pt: "Português", de: "Deutsch", fr: "Français", tr: "Türkçe", ru: "Русский", ko: "한국어", ca: "Català", id: "Bahasa Indonesia", it: "Italiano", pl: "Polski", ar: "العربية" };

/** The game's language for a BCP 47 tag from the browser ("zh-HK" -> zh-TW, "zh-CN" -> zh-Hans), or null. page-start.js
 * copies the rule: it runs before any module. */
export function langOfTag(tag: string): Lang | null {
  const [base, ...rest] = tag.toLowerCase().split(/[-_]/);
  if (base === "zh") return rest.some((s) => s === "hant" || s === "tw" || s === "hk" || s === "mo") ? "zh-TW" : "zh-Hans";
  return base && isLang(base) ? base : null;
}

/** The first of the browser's languages that is offered, else English. An offered English ahead of
 * another language wins, as the player ranked it. */
export function langOfBrowser(tags: readonly string[], offered: readonly Lang[] = OFFERED): Lang {
  for (const tag of tags) {
    const l = langOfTag(tag);
    if (l && offered.includes(l)) return l;
  }
  return "en";
}

/** English dates and times as the browser's first English locale writes them (en-GB "6 Nov, 14:05"),
 * else en-US's (T-2655). */
const EN_DATES = (() => {
  const tags = typeof navigator !== "undefined" ? (navigator.languages ?? [navigator.language]) : [];
  try {
    return Intl.DateTimeFormat.supportedLocalesOf(tags.filter((t) => /^en(-|$)/i.test(t)))[0] ?? "en-US";
  } catch {
    return "en-US";
  }
})();

/** The Intl locale for a language. English numbers are en-US's, as the game always wrote them; English
 * lists are en-GB's, "a, b and c" with no comma before the "and". */
function locale(lang: Lang, purpose: "number" | "list" | "date"): string {
  if (lang === "en") return purpose === "list" ? "en-GB" : purpose === "date" ? EN_DATES : "en-US";
  return lang;
}

/** Whether a language puts spaces between words. Japanese and Chinese do not: the page adds the small
 * gap beside Latin letters and digits (docs/localization.md "Fonts"). */
const SPACED: Record<Lang, boolean> = { en: true, ja: false, "zh-Hans": false, "zh-TW": false, es: true, pt: true, de: true, fr: true, tr: true, ru: true, ko: true, ca: true, id: true, it: true, pl: true, ar: true };

/** A phrase a message puts straight after a word ("Trips per day{where}"): " in Osaka" in English,
 * "大阪" in Japanese; empty stays empty. */
export const formatSpaced = (lang: Lang, phrase: string): string => (phrase && SPACED[lang] ? " " + phrase : phrase);

/** Items in a row with no "and" before the last: "5 track, 2 stations", "線路5区間、2駅". */
export const formatSeries = (lang: Lang, items: string[]): string => items.join(lang === "ar" ? "، " : SPACED[lang] ? ", " : "、");

// one formatter per language and options: making one costs 5-10 µs (T-1165)
const cache = new Map<string, Intl.NumberFormat | Intl.ListFormat | Intl.DateTimeFormat | Intl.DisplayNames>();
function cached<T extends Intl.NumberFormat | Intl.ListFormat | Intl.DateTimeFormat | Intl.DisplayNames>(key: string, make: () => T): T {
  let f = cache.get(key) as T | undefined;
  if (!f) cache.set(key, (f = make()));
  return f;
}

export function numberFormat(lang: Lang, opts: Intl.NumberFormatOptions = {}): Intl.NumberFormat {
  const loc = locale(lang, "number");
  return cached(`n|${loc}|${JSON.stringify(opts)}`, () => new Intl.NumberFormat(loc, opts));
}

/** 1234567.4 -> "1,234,567.4" in English, "1.234.567,4" in German; up to 3 decimals unless `opts` says. */
export const formatNumber = (lang: Lang, n: number, opts?: Intl.NumberFormatOptions): string => numberFormat(lang, opts).format(n);

/** A figure in the language's own short form, to at most `sig` significant digits: 763000 -> "76.3万"
 * in Japanese, 1.15e9 -> "11.5亿" in Simplified Chinese (T-2672). English keeps the game's own "763k" and
 * "1.15B" (`game/format.ts`), so it never comes here. */
export const formatCompact = (lang: Lang, v: number, sig: number): string =>
  formatNumber(lang, v, { notation: "compact", maximumSignificantDigits: Math.min(21, Math.max(1, sig)) });

/** The short-number words of the languages that group digits by ten thousand (T-4917), largest first, each
 * 10^4 above the last: 12,400 -> "1.2万", 125,000,000 -> "1.25億". `game/format.ts` `shorten` builds the figure;
 * every other language keeps k and M through `formatCompact`. Korean's own 천 (thousand) is left out on purpose. */
const MYRIAD_UNITS: Partial<Record<Lang, [scale: number, unit: string][]>> = {
  ja: [[1e12, "兆"], [1e8, "億"], [1e4, "万"]],
  "zh-Hans": [[1e12, "万亿"], [1e8, "亿"], [1e4, "万"]],
  "zh-TW": [[1e12, "兆"], [1e8, "億"], [1e4, "萬"]],
  ko: [[1e12, "조"], [1e8, "억"], [1e4, "만"]],
};
export const myriadUnits = (lang: Lang) => MYRIAD_UNITS[lang];

/** Each language's hour, minute and second words for a short duration (T-2672, T-5568), each with the
 * space the language puts after the number, then the minute word standing alone where it differs
 * ("2分钟", against "4分8秒"). The words are the translators' own (`inspector.min` and the old
 * `playtime.*` messages); only the shape is shared. */
export const DURATION_UNITS: Record<Lang, [h: string, min: string, s: string, minAlone?: string]> = {
  en: ["h", "min", "s"],
  ja: ["時間", "分", "秒"],
  "zh-Hans": ["小时", "分", "秒", "分钟"],
  "zh-TW": ["小時", "分", "秒", "分鐘"],
  ko: ["시간", "분", "초"],
  es: [" h", " min", " s"],
  pt: [" h", " min", " s"],
  de: [" Std.", " Min", " Sek."],
  fr: [" h", " min", " s"],
  tr: [" sa", " dk", " sn"],
  ru: [" ч", " мин", " с"],
  ca: [" h", " min", " s"],
  id: [" jam", " mnt", " dtk"],
  it: [" h", " min", " s"],
  pl: [" godz.", " min", " s"],
  ar: [" ساعة", " دقيقة", " ثانية"],
};

/** Seconds as a short duration, in the same shape in every language: largest part first, a zero trailing
 * part left off, over a day still in hours, parts apart where the language spaces words. 42 -> "42s",
 * 83 -> "1min 23s", 2700 -> "45min", 3900 -> "1h 5min", 7200 -> "2h", 90600 -> "25h 10min" in English;
 * "1 Std. 5 Min" in German; "45分", "1時間5分" in Japanese. */
export function formatDuration(lang: Lang, s: number): string {
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, sec = s % 60;
  const [hw, mw, sw, alone = mw] = DURATION_UNITS[lang];
  const gap = SPACED[lang] ? " " : "";
  if (s >= 3600) return h + hw + (m ? gap + m + mw : "");
  if (s >= 60) return sec ? m + mw + gap + sec + sw : m + alone;
  return s + sw;
}

/** Whole minutes as a duration: 0 -> "0min", 45 -> "45min", 60 -> "1h", 134 -> "2h 14min". */
export function formatDurationMin(lang: Lang, minutes: number): string {
  const total = Math.round(minutes);
  if (total !== 0) return formatDuration(lang, total * 60);
  const [, mw, , alone = mw] = DURATION_UNITS[lang];
  return "0" + alone;
}

/** ["a", "b", "c"] -> "a, b and c", "a、b、c", "a、b和c"; `or` for "a, b or c". */
export const formatList = (lang: Lang, items: string[], type: "and" | "or" = "and"): string => listFormat(lang, type).format(items);

export function listFormat(lang: Lang, type: "and" | "or"): Intl.ListFormat {
  const loc = locale(lang, "list");
  return cached(`l|${loc}|${type}`, () => new Intl.ListFormat(loc, { type: type === "and" ? "conjunction" : "disjunction" }));
}

export function formatDate(lang: Lang, d: Date | number, opts: Intl.DateTimeFormatOptions = {}): string {
  const loc = locale(lang, "date");
  return cached(`d|${loc}|${JSON.stringify(opts)}`, () => new Intl.DateTimeFormat(loc, opts)).format(d);
}

/** Names Intl words longer than the game wants ("Palestinian Territories"), by code then language. */
const COUNTRY_NAMES: Record<string, Partial<Record<Lang, string>>> = {
  PS: { en: "Palestine", ja: "パレスチナ", "zh-Hans": "巴勒斯坦", "zh-TW": "巴勒斯坦", es: "Palestina", pt: "Palestina", tr: "Filistin", ru: "Палестина", de: "Palästina", fr: "Palestine", ko: "팔레스타인", ca: "Palestina", id: "Palestina", it: "Palestina", pl: "Palestyna", ar: "فلسطين" },
};

/** A country's name from its ISO code ("JP" -> "Japan", "日本"); the code itself if Intl has none. */
export function countryName(lang: Lang, code: string): string {
  const own = COUNTRY_NAMES[code]?.[lang];
  if (own) return own;
  const f = cached(`r|${lang}`, () => new Intl.DisplayNames([locale(lang, "date")], { type: "region" }));
  try {
    return f.of(code) ?? code;
  } catch {
    return code;
  }
}
