import { language } from "../i18n";

/** A heading with one place to break, the word boundary nearest its middle, so a narrow column makes two lines of
 * it and never more: [first line, the break, second line]. A number keeps its unit. */
export function twoLines(text = ""): [string, string, string] {
  let at = 0, best = text.length;
  for (const { index, isWordLike } of new Intl.Segmenter(language.value, { granularity: "word" }).segment(text)) {
    const before = text.slice(0, index);
    // Chinese and Japanese put no spaces between words
    const boundary = before.endsWith(" ") || (isWordLike && /^[\p{sc=Han}\p{sc=Hira}\p{sc=Kana}]/u.test(text.slice(index)));
    const longer = Math.max(before.trimEnd().length, text.length - index);
    if (index && boundary && !/[\d/-]\s*$/.test(before) && longer < best) [at, best] = [index, longer];
  }
  // a word joiner: a line may otherwise also break after a slash, a hyphen or a Chinese or Japanese comma
  const glue = (s: string) => s.replaceAll(" ", "\u00a0").replace(/[，、/-]/g, "$&\u2060");
  if (!at) return [glue(text), "", ""];
  const first = text.slice(0, at).trimEnd();
  return [glue(first), first.length < at ? " " : "\u200b", glue(text.slice(at))];
}
