import { SHADES } from "../game/shadeTable";
import { simplifyLine, unitPerPxAt } from "./geo";
import { LOGO_BOX_TRIM_PX, LOGO_START, LOGO_ZOOM, logoNetwork, logoWidth } from "./logoNetwork";
import { boxHalfPxAtBoxZoom, PLATFORM_POINTS, stationRing } from "./stationGeometry";
import { linePx, lineRampPx } from "./strokeWidth";
import { lineAt, profileS, trainFrame } from "./trainEval";

/** Vite renders the menu's opening frame before the browser has scripts or a graphics context. */
export function pageLogo() {
  const net = logoNetwork();
  const { w, h, lines, lineColours, stations, stationLine, trips, ends } = net;
  const unit = unitPerPxAt(LOGO_ZOOM);
  const colour = (i: number) => "#" + Array.from(lineColours.subarray(i * 4, i * 4 + 3), c => c.toString(16).padStart(2, "0")).join("");
  // Subpixel detail in the renderer's sampled curves costs bytes on every page load.
  const path = (points: number[]) => "M" + simplifyLine(points, 0.25 * unit).map((n) => +(n / unit).toFixed(1)).join(" ");
  let tracks = "";
  for (let i = 0; i < lines.count;) {
    const id = lines.colour[i], points = [lines.seg[i * 4], lines.seg[i * 4 + 1]];
    while (i < lines.count && lines.colour[i] === id) {
      points.push(lines.seg[i * 4 + 2], lines.seg[i * 4 + 3]);
      i++;
    }
    tracks += `<path stroke="${colour(id)}" d="${path(points)}"/>`;
  }
  let stops = "";
  const ring = stationRing(LOGO_ZOOM);
  const half = boxHalfPxAtBoxZoom({ boxLinePx: lineRampPx(LOGO_ZOOM, 1, 1), boxRingPx: ring }) - LOGO_BOX_TRIM_PX;
  for (let i = 0; i < net.stationCount; i++) {
    const offsets = stationLine!.subarray(i * PLATFORM_POINTS * 2, (i + 1) * PLATFORM_POINTS * 2);
    stops += path(Array.from(offsets, (n, j) => n + stations[i * 3 + j % 2]));
  }
  // a browser without light-dark() keeps the plain stroke
  const light = SHADES.light.stationInk, dark = SHADES.dark.stationInk;
  let trains = "", cores = "";
  for (let i = 0; i < ends.length; i++) {
    const profile = trips[2 * i], elapsed = LOGO_START - trips[2 * i + 1];
    if (elapsed < 0 || LOGO_START >= ends[i]) continue;
    const { geo, d } = trainFrame(net, profile, profileS(net, profile, elapsed));
    const points = [-8, 0, 8].flatMap(dx => lineAt(net, geo, d + dx * unit).slice(0, 2));
    const pill = path(points);
    trains += `<path stroke="${colour(geo)}" d="${pill}"/>`;
    cores += pill;
  }
  return `<svg aria-hidden="true" viewBox="0 0 ${w} ${h}" style="width:${logoWidth(w)}" fill="none" stroke-linejoin="round">
    <g stroke-width="${linePx(LOGO_ZOOM, 1, 1)}" stroke-linecap="round">${tracks}</g>
    <defs><path id="logo-stops" d="${stops}"/></defs>
    <use href="#logo-stops" stroke="${light}" style="stroke:light-dark(${light},${dark})" stroke-width="${2 * half}"/>
    <use href="#logo-stops" stroke="white" stroke-width="${2 * (half - ring)}"/>
    <g stroke-width="9" stroke-linecap="round">${trains}<path stroke="white" stroke-width="5" d="${cores}"/></g>
  </svg>`;
}
