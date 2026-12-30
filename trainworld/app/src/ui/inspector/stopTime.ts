import { DURATION_UNITS } from "../../i18n/intl";

const units = new Map<string, string>([["m", "m"]]);
for (const words of Object.values(DURATION_UNITS)) {
  words.forEach((word, i) => {
    if (word) units.set(word.trim().toLowerCase(), "hmsm"[i]);
  });
}

export type StopError = "long" | "short" | "invalid";

/** Bare seconds, minutes:seconds, or a duration such as 4m08s. */
function secondsOf(text: string) {
  const s = text.trim().toLowerCase().replace(/\s*([^\d\s:]+)/g, (_, word) => units.get(word) ?? "?");
  const clock = /^(\d+):([0-5]?\d)$/.exec(s);
  if (clock) return Number(clock[1]) * 60 + Number(clock[2]);
  const parts = /^(?:(\d+)h\s*)?(?:(\d+)m\s*)?(?:(\d+)s?)?$/.exec(s);
  return s && parts ? Number(parts[1] ?? 0) * 3600 + Number(parts[2] ?? 0) * 60 + Number(parts[3] ?? 0) : NaN;
}

export function stopEditor(normal: number, maximum: number, apply: (seconds: number) => void) {
  let pending = true;
  return (text: string, cancel = false): StopError | undefined => {
    if (!pending) return;
    pending = false;
    if (cancel) return;
    const seconds = secondsOf(text);
    if (seconds < normal) return "short";
    if (seconds > maximum) return "long";
    if (Number.isNaN(seconds)) return "invalid";
    apply(seconds);
    return;
  };
}
