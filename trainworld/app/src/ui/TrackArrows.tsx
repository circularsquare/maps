// T-6080: stacked track-direction arrows shared by the selection bar's TrackPicture and the track tool's WayPicker.
// Red points right (east/north in TrackPicture, forward in WayPicker), blue left, grey both ways.

export const ARROW_W = 36, ARROW_STEP = 8, ARROW_PAD = 4;
/** T-4848: an arrowhead's length and half its height, px, on a bold stroke and a thin one: under half ARROW_STEP, so
 * the heads of tracks side by side stay apart. */
const HEAD = { on: [5, 3], off: [4.5, 2.5] } as const;

export interface TrackArrowRow {
  key: string;
  /** 1 right (red), -1 left (blue), 0 both ways (grey) */
  dir: -1 | 0 | 1;
  /** bold stroke and larger arrowhead (picked track in TrackPicture) */
  bold?: boolean;
  /** row opacity (defaults to bold ? 1 : 0.55) */
  opacity?: number;
  label: string;
  tip?: string;
  pressed?: boolean;
  onClick?: (e: MouseEvent) => void;
  onContextMenu?: (e: MouseEvent) => void;
}

const colour = (h: -1 | 0 | 1) => (h === 0 ? "var(--none-grey)" : h > 0 ? "var(--dl-high)" : "var(--dl-low)");

export function TrackArrows({ rows }: { rows: readonly TrackArrowRow[] }) {
  const h = ARROW_PAD * 2 + ARROW_STEP * Math.max(0, rows.length - 1);
  return (
    <svg width={ARROW_W} height={h} viewBox={`0 0 ${ARROW_W} ${h}`}>
      {rows.map((r, i) => {
        const y = ARROW_PAD + ARROW_STEP * i, c = colour(r.dir);
        const [len, half] = r.bold ? HEAD.on : HEAD.off;
        const op = r.opacity ?? (r.bold ? 1 : 0.55);
        // the stroke runs into the head, its round end inside it
        const head = (to: 1 | -1) => { const tip = to > 0 ? ARROW_W - 1 : 1, base = tip - to * len; return `M${tip} ${y}L${base} ${y - half}L${base} ${y + half}Z`; };
        return (
          <g key={r.key} class="tp-track" role="button" aria-label={r.label} data-tip={r.tip}
            aria-pressed={r.pressed} onClick={r.onClick} onContextMenu={r.onContextMenu}>
            <rect x={0} y={y - ARROW_STEP / 2} width={ARROW_W} height={ARROW_STEP} fill="transparent" stroke="none" />
            <g opacity={op}>
              <line x1={r.dir <= 0 ? 1 + len : 2} x2={r.dir >= 0 ? ARROW_W - 1 - len : ARROW_W - 2} y1={y} y2={y}
                stroke={c} stroke-width={r.bold ? 4 : 2} stroke-linecap="round" />
              {r.dir >= 0 && <path d={head(1)} fill={c} stroke="none" />}
              {r.dir <= 0 && <path d={head(-1)} fill={c} stroke="none" />}
            </g>
          </g>
        );
      })}
    </svg>
  );
}
