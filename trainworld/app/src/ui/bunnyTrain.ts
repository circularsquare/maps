const INK = "#5b4a45", WHITE = "#fffdfb";

/** The drawing's frame, shared by every layer so they line up: x 0-100, y -5-64. */
const VIEW = "0 -5 100 69";
const layer = (drawing: string) => `<svg class="bt-l" viewBox="${VIEW}">${drawing}</svg>`;
function moving(cls: string, drawing: string, x?: number, y = 0) {
  const origin = x == null ? "" : ` style="transform-origin:${x}% ${((y + 5) / 69) * 100}%"`;
  return `<div class="bt-l ${cls}"${origin}>${layer(drawing)}</div>`;
}

const WHEEL_Y = 51;
/** A wheel at (x, WHEEL_Y): it turns about its centre. */
const wheel = (x: number) => moving("bt-wheel", `
  <g transform="translate(${x} ${WHEEL_Y})">
    <circle r="4.6" fill="${WHITE}" stroke="${INK}" stroke-width="1.8" />
    <path d="M-2.6 0H2.6M0 -2.6V2.6" stroke="${INK}" stroke-width="1.4" stroke-linecap="round" />
  </g>
`, x, WHEEL_Y);

const BOGIES = [24, 76];
/** A bogie's frame centred on x (its wheels are layers of their own). */
const bogieFrame = (x: number) => `<rect x="${x - 12}" y="46.5" width="24" height="4.5" rx="2.2" fill="${INK}" />`;

/** A door at x: a tall panel with a window in its upper half. */
const door = (x: number) => `<g>
  <rect x="${x}" y="27.5" width="8.5" height="19" rx="1.2" class="bt-body" stroke="${INK}" stroke-width="1.5" />
  <rect x="${x + 2}" y="29.5" width="4.5" height="7.5" rx="1" fill="${WHITE}" stroke="${INK}" stroke-width="1.2" />
</g>`;

const WINDOWS = [25, 36, 47, 58, 69];
const BUNNY_WINDOW = 58;
const GLASS = "#efe7e2";

/** A window at x: dim glass, a curtain drawn back to each side and tied. */
function trainWindow(x: number) {
  const a = x + 0.7, b = x + 7.3;
  return `<g>
    <rect x="${x}" y="28.5" width="8" height="8" rx="1.6" fill="${GLASS}" stroke="${INK}" stroke-width="1.4" />
    ${x === BUNNY_WINDOW ? `
          <circle cx="62" cy="34.4" r="2.4" fill="${WHITE}" stroke="${INK}" stroke-width=".9" />
          <circle cx="62.9" cy="33.5" r=".55" fill="${INK}" />
          <circle cx="64.2" cy="34.3" r=".5" fill="#e8909f" />
          <rect x="58.7" y="35.4" width="6.6" height="1.3" fill="${INK}" />
        ` : ""}
    <path class="bt-curtain" stroke="${INK}" stroke-width=".55" stroke-linejoin="round"
      d="M${a} 29.2H${a + 2}C${a + 2} 31 ${a + 1.2} 32 ${a + 1.2} 33.2C${a + 1.2} 34.2 ${a + 2} 35 ${a + 2.3} 35.8H${a}Z" />
    <path class="bt-curtain" stroke="${INK}" stroke-width=".55" stroke-linejoin="round"
      d="M${b} 29.2H${b - 2}C${b - 2} 31 ${b - 1.2} 32 ${b - 1.2} 33.2C${b - 1.2} 34.2 ${b - 2} 35 ${b - 2.3} 35.8H${b}Z" />
    <path d="M${a} 33.2h1.2M${b} 33.2h-1.2" stroke="${INK}" stroke-width=".8" stroke-linecap="round" />
  </g>`;
}

/** The ears' turning point, the middle of their foot (Chrome's fill-box of the two ellipses). */
const EARS_ORIGIN = [62.83, 31.68] as const;

/** A passenger car running right. The bunny looks out of the fourth window from behind its sill,
 * small and between the curtains, and only its ear tips show above the roof (seen edge on, the far
 * one a step behind); the track runs by under it.
 * T-3160: every moving part is a box of its own moved by a CSS transform, so the browser moves it
 * without painting: an animation inside one svg repainted the whole page every frame, and in Chrome
 * each repaint left garbage that piled up to about 250 MB through a long load. */
export const bunnyTrain = `
${layer(`<line x1="0" y1="56" x2="100" y2="56" class="bt-rail" stroke-width="2" />`)}
<div class="bt-l bt-clip">
  ${moving("bt-ties", `<line x1="-12" y1="60" x2="124" y2="60" class="bt-rail" stroke-width="3" stroke-dasharray="4 8" />`)}
</div>
<div class="bt-l bt-train">
  ${moving("bt-ears", `
    <g stroke="${INK}" stroke-width="1.6">
      <ellipse cx="61.5" cy="23.2" rx="2.3" ry="8" transform="rotate(-12 61.5 25)" fill="#e9e1dd" />
      <ellipse cx="64.7" cy="22.8" rx="2.5" ry="8.5" transform="rotate(-12 64.7 25)" fill="${WHITE}" />
    </g>
  `, ...EARS_ORIGIN)}
  ${layer(`
    <rect x="9" y="18.5" width="82" height="6" rx="3" class="bt-roof" stroke="${INK}" stroke-width="1.8" />
    <rect x="5" y="22.5" width="90" height="26" rx="4.5" class="bt-body" stroke="${INK}" stroke-width="2" />
    <rect x="6" y="40" width="88" height="2.6" fill="${WHITE}" opacity=".55" />
    ${WINDOWS.map(trainWindow).join("")}
    ${door(12)}
    ${door(79.5)}
    <circle cx="93" cy="43" r="1.9" fill="#ffe39a" stroke="${INK}" stroke-width="1.2" />
  `)}
</div>
${layer(BOGIES.map(bogieFrame).join(""))}
${BOGIES.flatMap((x) => [wheel(x - 6.5), wheel(x + 6.5)]).join("")}`;
