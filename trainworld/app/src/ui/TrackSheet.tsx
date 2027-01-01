// T-8618: the Track window, opened from the help panel: drawings of how trains use the player's track. The drawings
// and their figures are fixed examples; only the driving side, the theme and the units change them.

import { signal } from "@preact/signals";
import type { ComponentChildren } from "preact";
import { roughDistance, speed } from "../game/format";
import { SHADES } from "../game/shades";
import { defaultWayFor } from "../game/trackShare";
import { display, shade } from "../game/ui";
import { rightHand } from "../game/world";
import { t, tNumber } from "../i18n";
import { directionRgb } from "../map/directionColour";
import { mobileDevice } from "../workers/deviceMemory";
import { KIND } from "./EffectiveTimeSheet";
import { Modal } from "./Modal";

const trackOpen = signal(false);
export const openTrack = () => { trackOpen.value = true; };

const BLUE = "#2b7fd6", GREEN = "#12853f", ORANGE = "#ee6a2c";
/** Bare track, and the ground a drawing's casings are cut from: both follow the theme. */
const GREY = "var(--muted)", CASING = "var(--tk-ground)";

function Art({ w, h, label, children }: { w: number; h: number; label: string; children: ComponentChildren }) {
  return <svg class="tk-art" viewBox={`0 0 ${w} ${h}`} style={{ maxWidth: w * 1.25 + "px" }} role="img" aria-label={label}>
    <rect class="tk-ground" width={w} height={h} />
    {children}
  </svg>;
}

const Stroke = ({ d, colour, width }: { d: string; colour: string; width: number }) =>
  <path d={d} fill="none" style={{ stroke: colour, strokeWidth: width }} />;

/** A track or a line: its stroke on a casing. */
const Way = ({ d, colour = GREY, width = 2.4 }: { d: string; colour?: string; width?: number }) =>
  <><Stroke d={d} colour={CASING} width={width + 3.2} /><Stroke d={d} colour={colour} width={width} /></>;

/** Strokes that cross or meet: every casing first, so none cuts another. */
const Bundle = ({ ds, colour, width }: { ds: string[]; colour: string; width: number }) => <>
  {ds.map((d) => <Stroke key={d} d={d} colour={CASING} width={width + 3.2} />)}
  {ds.map((d) => <Stroke key={d} d={d} colour={colour} width={width} />)}
</>;

const Chevron = ({ x, y, turn = 0, colour = "#fff", size = 3.2 }: { x: number; y: number; turn?: number; colour?: string; size?: number }) =>
  <path class="tk-chevron" transform={`translate(${x} ${y}) rotate(${turn})`} d={`M${-size / 2} ${-size}L${size / 2} 0L${-size / 2} ${size}`} fill="none" style={{ stroke: colour }} />;

/** A station box across the tracks, with its platforms at the `y`s given. */
const Station = ({ x, y, w, h, platforms }: { x: number; y: number; w: number; h: number; platforms: number[] }) => <>
  <rect class="tk-box" x={x} y={y} width={w} height={h} />
  {platforms.map((py) => <rect key={py} class="tk-platform" x={x + 2} y={py} width={w - 4} height={9} />)}
</>;

const Stop = ({ x, y }: { x: number; y: number }) => <>
  <rect class="tk-box" x={x - 20} y={y - 9} width={40} height={18} />
  <circle cx={x} cy={y} r={5} fill={BLUE} />
</>;

/** Where trains turn, as the map marks a platform they turn at. */
const TurnSign = ({ x, y }: { x: number; y: number }) => <>
  <circle cx={x} cy={y} r={8} fill={BLUE} stroke="#16324f" stroke-width={1.3} />
  <path class="tk-chevron" d={`M${x - 4} ${y - 3.4}L${x - 0.4} ${y}L${x - 4} ${y + 3.4}M${x + 3.2} ${y - 4}V${y + 4}`} fill="none" stroke="#fff" />
</>;

/** A drawing of right-hand running, mirrored top to bottom (about `height / 2`) in a keep-left game. */
const Sided = ({ height, children }: { height: number; children: ComponentChildren }) =>
  <g transform={rightHand.value ? undefined : `translate(0 ${height}) scale(1 -1)`}>{children}</g>;

function Directions() {
  const shades = SHADES[shade.value];
  const css = (c: number[]) => `rgb(${c.map((v) => Math.round(v * 255)).join(", ")})`;
  const rows: [name: string, labelY: number, ys: number[]][] = [
    [t("toolBar.singleTrack"), 17, [28]],
    [t("toolBar.doubleTrack"), 56, [67, 78]],
    [t("trackSheet.quad"), 105, [114, 123, 132, 141]],
  ];
  return <Art w={250} h={150} label={t("trackSheet.directionsHead")}>
    {rows.map(([name, labelY, ys]) => <g key={name}>
      <text x={8} y={labelY}>{name}</text>
      {ys.map((y, slot) => {
        const way = ys.length === 1 ? 3 : defaultWayFor(slot, ys.length, rightHand.value, display.value.quadByDirection);
        const fill = css(directionRgb(shades, 1, 0, way, false));
        // toward the text colour, which is dark on the light theme and light on the dark one
        const ink = `color-mix(in srgb, ${fill} 40%, var(--text))`;
        return <g key={y}>
          <Way d={`M0 ${y}H250`} colour={fill} width={6} />
          {[45, 125, 205].map((x) => way === 3
            ? <g key={x}><Chevron x={x - 4} y={y} turn={180} colour={ink} /><Chevron x={x + 4} y={y} colour={ink} /></g>
            : <Chevron key={x} x={x} y={y} turn={way === 1 ? 0 : 180} colour={ink} />)}
        </g>;
      })}
    </g>)}
  </Art>;
}

/** The turning drawings' tracks: `U` above `L`, and the crossovers between them. */
const U = 72, L = 96, TURN_H = 150;
const X1 = `M38 ${L}C54 ${L} 72 ${U} 88 ${U}`, X2 = `M38 ${U}C54 ${U} 72 ${L} 88 ${L}`;

function Turn({ name, children }: { name: string; children: ComponentChildren }) {
  return <Art w={196} h={TURN_H} label={name}>
    <Sided height={U + L}>{children}</Sided>
    <text x={8} y={17}>{name}</text>
  </Art>;
}

function TurningBack() {
  const line = (d: string) => <Way d={d} colour={BLUE} width={5} />;
  const platforms = [U - 14, L + 5];
  const tracks = (end: number) => <><Way d={`M0 ${L}H${end}`} /><Way d={`M0 ${U}H${end}`} /></>;
  const ways = <><Chevron x={22} y={L} /><Chevron x={22} y={U} turn={180} /></>;
  return <div class="tk-turns">
    <Turn name={t("trackSheet.before")}>
      <Station x={98} y={U - 16} w={90} h={L - U + 32} platforms={platforms} />
      {tracks(188)}
      {line(`M0 ${L}H46C58 ${L} 66 ${U} 82 ${U}H180`)}
      {line(`M0 ${U}H180`)}
      {ways}
      <TurnSign x={143} y={U} />
    </Turn>
    <Turn name={t("trackSheet.past")}>
      <Station x={24} y={U - 16} w={86} h={L - U + 32} platforms={platforms} />
      {tracks(196)}
      {line(`M0 ${L}H178`)}
      {line(`M164 ${L}C150 ${L} 142 ${U} 126 ${U}H0`)}
      <Chevron x={67} y={L} />
      <Chevron x={67} y={U} turn={180} />
      <Stroke d={`M142 ${L + 12}H178C188 ${L + 12} 188 ${L + 24} 178 ${L + 24}H150`} colour={KIND.hassle.colour} width={1.6} />
      <Chevron x={149} y={L + 24} turn={180} colour={KIND.hassle.colour} />
    </Turn>
    <Turn name={t("trackSheet.terminal")}>
      <Station x={98} y={U - 16} w={90} h={L - U + 32} platforms={platforms} />
      {tracks(188)}
      <Bundle ds={[X1, X2, `M0 ${L}H180`, `M0 ${U}H180`]} colour={BLUE} width={5} />
      {ways}
      <TurnSign x={130} y={U} />
      <TurnSign x={156} y={L} />
    </Turn>
  </div>;
}

/** A long way round in the line's blue, and a shorter one that needs a reversal at a dead end. */
function QuickestDrawing() {
  const long = "M215 96H75C28 96 28 32 75 32H300";
  const purple = KIND.hassle.colour;
  return <Art w={470} h={126} label={t("trackSheet.quickHead")}>
    <Way d="M215 96H440" />
    <Way d="M390 96C350 96 345 32 300 32" />
    <Way d={long} colour={BLUE} width={6} />
    <Stop x={215} y={96} />
    <Stop x={285} y={32} />
    <path class="tk-end" d="M440 87V105" />
    <Stroke d="M330 108H426M426 84H402C388 84 376 78 369 67" colour={purple} width={1.6} />
    <Chevron x={427} y={108} colour={purple} />
    <Chevron x={368.5} y={66} turn={240} colour={purple} />
    <text x={462} y={122} text-anchor="end">{t("trackSheet.reverseHere")}</text>
  </Art>;
}

function PassingTracks() {
  const y = [34, 54, 72, 92];
  // drawn about a station at x 82 to 196, then moved to the middle of a wider picture
  const local = [
    `M-96 51.8H34C52 51.8 54 ${y[0]} 72 ${y[0]}H206C224 ${y[0]} 226 51.8 244 51.8H374`,
    `M-96 74.2H34C52 74.2 54 ${y[3]} 72 ${y[3]}H206C224 ${y[3]} 226 74.2 244 74.2H374`,
  ];
  const express = ["M-96 56.2H374", "M-96 69.8H374"];
  const train = (x: number, yy: number, colour: string) => <rect x={x} y={yy - 4.5} width={44} height={9} rx={4} fill={colour} stroke="#fff" stroke-width={1.5} />;
  const key = (name: string, colour: string) => <span><i style={{ background: colour }} />{name}</span>;
  return <><Art w={470} h={126} label={t("upgrades.passing")}>
    <Sided height={126}>
      <g transform="translate(96 0)">
        <Station x={82} y={16} w={114} h={94} platforms={[19, 98]} />
        {[...local, ...express].map((d) => <Stroke key={d} d={d} colour={CASING} width={7} />)}
        {local.map((d) => <Stroke key={d} d={d} colour={GREEN} width={4} />)}
        {express.map((d) => <Stroke key={d} d={d} colour={ORANGE} width={4} />)}
        {train(117, y[0], "#0b5c2b")}
        {train(128, 69.8, "#b3430f")}
        <Chevron x={184} y={69.8} size={2.4} />
        <Chevron x={104} y={56.2} turn={180} size={2.4} />
      </g>
    </Sided>
  </Art>
  <div class="et-key tk-key">{key(t("trackSheet.local"), GREEN)}{key(t("trackSheet.express"), ORANGE)}</div></>;
}

/** A quad station: one line runs through on a pair of tracks, and a new line's stop takes the other pair. */
function Platforms() {
  return <Art w={278} h={126} label={t("trackSheet.platformsHead")}>
    <Station x={82} y={16} w={114} h={94} platforms={[19, 58.5, 98]} />
    {[36, 54].map((y) => <Way key={y} d={`M0 ${y}H278`} colour={GREY} width={5} />)}
    {[72, 90].map((y) => <g key={y}>
      <Way d={`M0 ${y}H278`} colour={BLUE} width={5} />
      <circle cx={139} cy={y} r={6} fill={BLUE} stroke="#fff" stroke-width={2} />
    </g>)}
  </Art>;
}

function Waypoint() {
  return <Art w={278} h={130} label={t("trackSheet.waypointHead")}>
    <Way d="M40 92H238" />
    <Way d="M40 92C90 92 84 32 139 32S188 92 238 92" colour={BLUE} width={6} />
    <Stop x={40} y={92} />
    <Stop x={238} y={92} />
    <circle cx={139} cy={32} r={7.5} fill="#2b2b2b" />
    <circle cx={139} cy={32} r={6.3} fill="#fff" />
    <circle cx={139} cy={32} r={4.6} fill={BLUE} />
    <text x={139} y={56} text-anchor="middle">{t("lineInspector.waypoint")}</text>
    <text class="tk-muted" x={139} y={110} text-anchor="middle">{t("trackSheet.quicker")}</text>
  </Art>;
}

/** Trains per hour each way on train track. Double: 3600 / (70 + v / 0.6) with v in m/s (`SECTION_BASE_S`,
 * `SIGNAL_BRAKE`). Single: a train every 6 and every 10 minutes (docs/track-and-service.md "Resources and
 * utilisation"). */
const DOUBLE_TPH: [kmh: number, tph: number][] = [[80, 34], [160, 25]];
const SINGLE_TPH: [metres: number, tph: number][] = [[1000, 10], [5000, 6]];

function PerHour() {
  const rows: [string, number][] = [
    ...DOUBLE_TPH.map(([kmh, n]): [string, number] => [t("trackSheet.doubleAt", { speed: speed(kmh) }), n]),
    ...SINGLE_TPH.map(([m, n]): [string, number] => [t("trackSheet.singleOver", { distance: roughDistance(m) }), n]),
  ];
  const max = Math.max(...rows.map(([, n]) => n));
  return <div class="tk-tph">
    {rows.map(([name, n]) => <><span>{name}</span><span><i style={{ width: (100 * n) / max + "%", background: KIND.move.colour }} /></span><span class="et-num">{tNumber(n)}</span></>)}
  </div>;
}

export function TrackSheet() {
  return <Modal open={trackOpen.value} onClose={() => (trackOpen.value = false)} title={t("trackSheet.title")} cls="track-panel">
    <p class="tk-intro">{t("trackSheet.intro")}</p>
    <div class="tk-top">
      <section>
        <h3>{t("trackSheet.directionsHead")}</h3>
        <Directions />
        <p>{t("trackSheet.directions")}</p>
      </section>
      <section>
        <h3>{t("trackSheet.turnHead")}</h3>
        <TurningBack />
        <p>{t("trackSheet.turning", { setting: t("settingsTab.autoCrossovers") })} {t("endWhy.noTerminal", { vehicle: "train" })}</p>
      </section>
    </div>
    <div class="tk-halves">
      <section class="tk-wide">
        <h3>{t("trackSheet.quickHead")}</h3>
        <QuickestDrawing />
        <p>{t("trackSheet.quick")}</p>
      </section>
      <section>
        <h3>{t("upgrades.passing")}</h3>
        <PassingTracks />
        <p>{t("trackSheet.passing")}</p>
      </section>
    </div>
    <div class="tk-three">
      <section>
        <h3>{t("trackSheet.platformsHead")}</h3>
        <Platforms />
        <p>{t("trackSheet.platforms")}</p>
      </section>
      <section>
        <h3>{t("trackSheet.waypointHead")}</h3>
        <Waypoint />
        <p>{t("trackSheet.waypoints", { touch: mobileDevice(), waypoint: t("toolNotes.waypoint") })}</p>
      </section>
      <section>
        <h3>{t("trackSheet.tphHead")}</h3>
        <PerHour />
        <p>{t("trackSheet.sharing")}</p>
      </section>
    </div>
  </Modal>;
}
