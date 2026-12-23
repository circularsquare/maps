// T-678: the base map's tint by the time of day at the view's centre, from the sun the top bar's sky
// follows. One tint for the whole view, however many time zones it spans.

import { computed } from "@preact/signals";
import { clock } from "../game/clock";
import { viewCentre } from "../game/listScope";
import { CLOCK_UTC_OFFSET, viewShift } from "../game/localTime";
import { mixHex } from "../game/palette";
import { DAY_TINT, type DayTint } from "../game/shadeTable";
import { SUN_EDGES, sunElevation } from "../game/sun";
import type { Shade } from "../game/ui";

/** The sun's elevation where the player is looking, held between night and day and in half degrees, so
 * the base map is redrawn only at a step (at most 22 in a sunrise or sunset). */
export const sunStep = computed<number>(() => {
  const at = viewCentre.value;
  if (!at) return SUN_EDGES.day;
  const e = sunElevation(clock.local.value * 60, at[0], at[1], CLOCK_UTC_OFFSET + viewShift.value / 3600);
  return Math.min(SUN_EDGES.day, Math.max(SUN_EDGES.night, Math.round(e * 2) / 2));
});

/** The tint in a theme at a `sunStep` elevation. */
export function dayTint(shade: Shade, elevation: number): DayTint {
  const to = elevation < SUN_EDGES.glow ? "glow" : "day", from = to === "glow" ? "night" : "glow";
  const a = DAY_TINT[shade][from], b = DAY_TINT[shade][to];
  const f = (elevation - SUN_EDGES[from]) / (SUN_EDGES[to] - SUN_EDGES[from]);
  return { color: mixHex(a.color, b.color, f), opacity: a.opacity + (b.opacity - a.opacity) * f };
}
