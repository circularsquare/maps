// The page fonts (T-698, T-703, T-1524, T-5623), self-hosted in `public/fonts/` (SIL OFL), in the order `--font`
// names them (ui/style.css). Latin is Zen Maru Gothic TW, the map labels' font with every Vietnamese, Latin
// Extended-A and Romanian letter (pipeline/zenmaru_ext.py), so one font draws a whole Latin name. Nunito draws
// Cyrillic and the few Latin letters and signs that one lacks. Kana and kanji fall back to Zen Maru Gothic
// (T-1825: `ui/zenmaru.css`, imported by main.ts, woff2 slices by code point, so only the slices a page's text uses
// are fetched).

interface Face { family: string; file: string; weight: string; range?: string }

const nunito = (file: string, range: string): Face => ({ family: "Nunito", file, weight: "200 1000", range });
const FACES: Face[] = [
  { family: "Zen Maru Gothic TW", file: "ZenMaruGothicTW-400.woff2", weight: "400" },
  { family: "Zen Maru Gothic TW", file: "ZenMaruGothicTW-700.woff2", weight: "700" },
  nunito("Nunito-latin.woff2", "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD"),
  nunito("Nunito-cyrillic.woff2", "U+0301, U+0400-045F, U+0490-0491, U+04B0-04B1, U+2116"),
  nunito("Nunito-latin-ext.woff2", "U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C4, U+2113, U+2C60-2C7F, U+A720-A7FF"),
];

// A Zen Maru slice arriving late changes the width of text already measured on a canvas.
if (typeof document !== "undefined") document.fonts?.addEventListener?.("loadingdone", () => document.dispatchEvent(new Event("tw-fontchange")));

let loaded: Promise<void> | null = null;
/** Add the faces once; resolves when those the page's text needs have loaded. */
export function loadPageFonts(): Promise<void> {
  loaded ??= (async () => {
    try {
      if (typeof FontFace !== "undefined") {
        // Nunito's faces are fetched only when some text needs one of their letters
        for (const { family, file, weight, range } of FACES) {
          document.fonts.add(new FontFace(family, `url("${new URL(`fonts/${file}`, document.baseURI).href}") format("woff2")`, { weight, unicodeRange: range, display: "swap" }));
        }
      }
      await Promise.all(['14px "Zen Maru Gothic TW"', '700 14px "Zen Maru Gothic TW"'].map((f) => document.fonts?.load(f, "Aé")));
    } catch {
      // offline: the fallback stays
    }
  })();
  return loaded;
}
