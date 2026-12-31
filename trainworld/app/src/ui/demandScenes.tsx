// T-8511: the Demand window's line drawings, one per type of trip, each 72 by 48 standing on a ground line at 44, and
// the landscape they make along the distance axis. The Effective time window's trips use them too.

import type { JSX } from "preact";
import type { SheetRow } from "../game/demandSheet";

type Scene = SheetRow | "home";
const SCENE: Record<Scene, JSX.Element> = {
  school: <><path d="M10 44V26h52v18M24 26v-4l12-9 12 9v4M36 13V4h9l-2.5 2.5L45 9h-9" /><circle cx="36" cy="21.5" r="2.6" /><path d="M32 44v-9h8v9M15 31h5v5h-5zM24 31h4v5h-4zM44 31h4v5h-4zM52 31h5v5h-5z" /></>,
  errands: <><path d="M12 44V24M46 44V24M10 14h38l3 9H7z" /><path d="M7 23a3.7 3.7 0 007.3 0 3.7 3.7 0 007.4 0 3.7 3.7 0 007.3 0 3.7 3.7 0 007.4 0 3.7 3.7 0 007.3 0 3.7 3.7 0 007.3 0M17 31h11v8H17zM34 44V31h7v13" /><path d="M53 44l1-11h9l1 11zM56 33v-2a2.5 2.5 0 015 0v2" /></>,
  social: <><path d="M15 44V30M15 30a8 8 0 01-6-13 8 8 0 0112-6 7 7 0 013 13 8 8 0 01-9 6zM30 36h22M33 36v8M49 36v8" /><path d="M34 36v-7h5v7M39 30.5a2 2 0 010 4M44 36v-7h5v7" /><g transform="translate(59 41.5) scale(1.15)"><circle cx="0" cy="-7.6" r="1.9" /><path d="M0-5.4v4M0-1.4l-1.6 3.6M0-1.4l1.6 3.6M-2.2-3.4h4.4" /></g><circle cx="56" cy="11" r="4.5" /></>,
  medical: <><path d="M14 44V14h44v30M31 44v-9h10v9" /><path d="M33.5 17.5h5v3.5h3.5v5h-3.5v3.5h-5v-3.5H30v-5h3.5z" /><path d="M19 20h5v5h-5zM48 20h5v5h-5zM19 32h5v5h-5zM48 32h5v5h-5z" /></>,
  work: <><path d="M12 44V14h14v30M30 44V6h16v38M50 44V20h12v24" /><path d="M16 19h2M21 19h2M16 25h2M21 25h2M16 31h2M21 31h2M35 12h2M40 12h2M35 18h2M40 18h2M35 24h2M40 24h2M35 30h2M40 30h2M54 26h1M58 26h1M54 32h1M58 32h1M36 44v-6h4v6" /></>,
  attractions: <><circle cx="26" cy="22" r="15" /><circle cx="26" cy="22" r="2" /><path d="M26 7v30M11 22h30M15.4 11.4l21.2 21.2M36.6 11.4L15.4 32.6M26 24l-7 20M26 24l7 20" /><path d="M46 44V32h18v12M44 32l11-9 11 9M52 44v-6h6v6M55 23v-5l5 2-5 2" /></>,
  airport: <><path d="M8 44V30h18v14M14 30v-9h6v9M12 21h10l-1.5-6h-7zM12 36h4M18 36h4" /><path d="M34 29l5-2 -3-7 3-1 7 5.5 9-3.5c3-1 5 1.5 2 3l-20 8-4-1z" /><path d="M40 39h5M50 39h5M60 39h4" /></>,
  near: <><path d="M8 44V33l6-5 6 5v11M22 44V34l5-4 5 4v10M48 44V33l6-5 6 5v11" /><path d="M32 44c4-9 10-9 14 0M52 44v-5h4v5M12 44v-5h4v5" /><circle cx="40" cy="14" r="4" /></>,
  nearAbroad: <><path d="M8 44V32l7-6 7 6v12M13 44v-6h4v6M50 44V32l7-6 7 6v12M55 44v-6h4v6" /><path d="M36 6v5M36 15v5M36 24v5M36 33v5M36 41v3" /><path d="M26 22h-9l2-3-2-3h9M46 22h9l-2-3 2-3h-9M26 26V16M46 26V16" /></>,
  far: <><path d="M4 44l14-24 8 12 6-9 12 21M14.5 26l3.5 3 3-3.5" /><path d="M48 44V22h7v22M55 44V13h8v31M59 13V8M51 27h1M51 32h1M59 19h1M59 25h1M59 31h1" /><path d="M31 14h9a2.6 2.6 0 00-.6-5 3.6 3.6 0 00-6.6-.6A2.9 2.9 0 0031 14z" /></>,
  farAbroad: <><circle cx="36" cy="27" r="16" /><path d="M20 27h32M36 11c-9 6-9 26 0 32M36 11c9 6 9 26 0 32M23 18c7 4 19 4 26 0M23 36c7-4 19-4 26 0" /><path d="M10 18C16 6 34 1 52 6" stroke-dasharray="3 3" /><path d="M53 9.5l2-1-1.5-4 1.5-.5 3.5 3 4-1.5c1.8-.5 2.5.7 1 1.5l-9 3.6z" /></>,
  holidays: <><circle cx="54" cy="13" r="5" /><path d="M54 4v2M54 20v2M45 13h2M61 13h2M47.6 6.6l1.5 1.5M60.4 6.6l-1.5 1.5M47.6 19.4l1.5-1.5M60.4 19.4l-1.5-1.5" /><path d="M22 44c0-10 1-17 4-24M26 20c-4-5-10-5-13-1M26 20c-6-2-11 2-12 7M26 20c1-6 7-8 11-5M26 20c6-2 11 2 11 7" /><path d="M42 44V32h16v12M47 32v-3h6v3M46 32v12M54 32v12" /></>,
  home: <path d="M12 44V28l12-10 12 10v16M21 44V33h6v11M29 21v-5h3v7" />,
};

/** A type's drawing on its own colour. */
export const SceneTile = ({ row, colour }: { row: SheetRow; colour: string }) => (
  <svg class="ds-tile" viewBox="0 0 72 48" aria-hidden="true" style={{ background: colour, color: row === "holidays" ? "#4b403a" : "#fff" }}>
    {row !== "farAbroad" && <path d="M4 44h64" />}
    {SCENE[row]}
  </svg>
);

/** A drawing on its own, in the text's colour. */
export const SceneDrawing = ({ scene, cls }: { scene: Scene; cls: string }) => (
  <svg class={cls} viewBox="2 2 68 44" aria-hidden="true"><path d="M4 44h64" />{SCENE[scene]}</svg>
);

/** `scenes` side by side on one ground line, each centred at its place (`at`, 0 to 1) on an axis `width` long. */
export function Landscape({ scenes, width, scale, at, cls }: { scenes: [Scene, km: number][]; width: number; scale: number; at: (km: number) => number; cls: string }) {
  const ground = 46 * scale;
  return <svg class={"ds-land " + cls} viewBox={`0 0 ${width} ${ground + 1}`} aria-hidden="true">
    {scenes.map(([k, km]) => <g key={k} transform={`translate(${at(km) * width - (k === "home" ? 24 : 36) * scale} ${ground - 44 * scale}) scale(${scale})`}>{SCENE[k]}</g>)}
    <path d={`M-4 ${ground}H${width}`} />
  </svg>;
}
