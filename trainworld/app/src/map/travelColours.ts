// The isochrone map's colors and scale (docs/ui-demand-views.md "Isochrone map"). Pure: the drawing worker loads it.
export const travelMarks = [0, 30, 60, 120, 240, 480, 1440];
const scaleEnd = Math.log1p(travelMarks[travelMarks.length - 1] / 60);
export const travelLand = 0x14141c;
function travelFraction(time: number) {
  return Math.min(1, Math.log1p(Math.max(0, time) / 60) / scaleEnd);
}

export const travelPercent = (time: number) => travelFraction(time) * 100 + "%";
// [minutes, colour]: the map and the scale both run evenly between neighbours along the logarithmic scale.
// Red sits close to pink and orange so it stays narrow, and the tones past it are deeper than the early ones
// so that long and short trips can't be confused.
const ramp = ([[0, 0xfff6b0], [26, 0xa8e37d], [63, 0x8ac6fa], [115, 0xb893f7], [190, 0xf0609a], [240, 0xd7262b],
  [300, 0xee7b18], [390, 0xd9ac00], [480, 0x2e8b3c], [720, 0x1f66c7], [1020, 0x2746b0], [1440, 0x6a2496]] as const)
  .map(([minutes, colour]) => ({ minutes, colour, at: travelFraction(minutes) }));
export const travelGradient = "linear-gradient(to right, "
  + ramp.map(s => "#" + s.colour.toString(16) + " " + travelPercent(s.minutes)).join(",") + ")";

function mix(from: number, to: number, f: number) {
  const channel = (shift: number) => Math.round(((from >> shift) & 255) * (1 - f) + ((to >> shift) & 255) * f);
  return channel(16) << 16 | channel(8) << 8 | channel(0);
}

export function travelColour(time: number) {
  const at = travelFraction(time);
  let next = 1;
  while (ramp[next].at < at) next++;
  const lo = ramp[next - 1], hi = ramp[next];
  return mix(lo.colour, hi.colour, (at - lo.at) / (hi.at - lo.at));
}
/** A place that needs a car or plane is darker. */
export const travelWorldColour = (time: number) => mix(travelLand, travelColour(time), 0.6);

/** The light lines' white, on places the network reaches and on the darker ones. */
export const travelLineOpacity = { reached: 0.3, world: 0.18 };
/** The black of the line round the places the network or a walk reaches quicker than a car or plane does. */
export const travelEdgeOpacity = 0.54;
