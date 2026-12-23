// Track coloring by distance: the one scale, for the stroke shader and the tool note's color bar.

/** Metres along track, colour; farther track keeps the last colour. */
const STOPS: [number, string][] = [
  [0, "#fbe4ec"], [300, "#f2d03b"], [1000, "#f08c2a"], [3000, "#d9352b"],
  [10000, "#8c1d2a"], [30000, "#7d3fa6"], [100000, "#2f6dc8"], [600000, "#3a9e57"],
  [1500000, "#93d18f"], [3000000, "#d6e88c"],
];
/** Linear up to here, then logarithmic: a log scale all the way to zero would hide the pale start within one pixel. */
const LINEAR_M = STOPS[1][0];
/** A distance's place on the scale; `REACH_PLACE_GLSL` is the shader's twin. */
const place = (m: number) => m <= LINEAR_M ? m / LINEAR_M : 1 + Math.log(m / LINEAR_M);
export const REACH_PLACE_GLSL = `float reachPlace(float m) {
  float ratio = m / ${LINEAR_M.toFixed(1)};
  return ratio <= 1.0 ? ratio : 1.0 + log(ratio);
}`;
/** The stops by their place on the scale. */
export const REACH_RAMP = STOPS.map(([m, colour]): [number, string] => [place(m), colour]);

export const REACH_END_M = STOPS[STOPS.length - 1][0];
/** How far along the color bar a distance is, as a CSS percentage; farther than the end sits at the end. */
export const reachPercent = (m: number) => `${(100 * place(Math.min(m, REACH_END_M)) / place(REACH_END_M)).toFixed(2)}%`;
export const REACH_GRADIENT = `linear-gradient(to right, ${STOPS.map(([m, colour]) => `${colour} ${reachPercent(m)}`).join(", ")})`;
