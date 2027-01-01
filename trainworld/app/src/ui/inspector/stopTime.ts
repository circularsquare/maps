import { DURATION_UNITS } from "../../i18n/intl";
import type { LineTrip } from "./lineTrips";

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

/** The shortest and longest stand, seconds, at the end of `trips`, from when each arrives (`arrive`: seconds into a trip of
 * that profile) until its train leaves again; a train that goes out of service has no next departure. */
export function endStand(trips: readonly Pick<LineTrip, "p" | "dep" | "next">[], arrive: (p: number) => number): [number, number] | null {
  const stands = trips.map((x) => x.next - x.dep - arrive(x.p)).filter(Number.isFinite);
  return stands.length ? [Math.min(...stands), Math.max(...stands)] : null;
}

export function parseStopTime(text: string, normal: number, maximum: number): number | StopError {
  const seconds = secondsOf(text);
  if (seconds < normal) return "short";
  if (seconds > maximum) return "long";
  return Number.isNaN(seconds) ? "invalid" : seconds;
}
