// T-1813: a line group's bullet, an outlined pill lettered in one colour with the group's name.

import { useLayoutEffect, useRef } from "preact/hooks";
import { groupBullet } from "../game/lineGroups";
import { legibleOn } from "../game/palette";
import { today } from "../game/today";
import type { LineInput } from "../game/types";
import { shade, uiScale } from "../game/ui";
import { bulletEpoch, inkBox } from "../game/bullet";

interface PillJob {
  p: HTMLSpanElement;
  t: HTMLSpanElement;
  text: string;
  fontPx: number;
}
const pending = new Map<HTMLSpanElement, PillJob>();
let scheduled = false;

/** Batch all mounted group pills into one layout pass (write probes, read geometry, write tops) so
 * opening a list with many groups does not force 3 layouts per pill (T-1211). */
function flushPills() {
  scheduled = false;
  if (!pending.size) return;
  const jobs = [...pending.values()];
  pending.clear();
  const probes: { job: PillJob; box: { up: number; down: number }; probe: HTMLSpanElement }[] = [];
  for (const job of jobs) {
    if (!job.p.isConnected || !job.t.isConnected) continue;
    const box = inkBox(job.text, job.fontPx);
    if (!box) continue;
    job.t.style.top = "0px";
    const probe = document.createElement("span");
    probe.style.cssText = "display:inline-block;width:0;height:0;vertical-align:baseline";
    job.t.appendChild(probe);
    probes.push({ job, box, probe });
  }
  if (!probes.length) return;
  const tops: { job: PillJob; probe: HTMLSpanElement; top: string | null }[] = [];
  for (const { job, box, probe } of probes) {
    const oh = job.p.offsetHeight;
    if (!oh) { tops.push({ job, probe, top: null }); continue; }
    const base = probe.getBoundingClientRect().bottom;
    const r = job.p.getBoundingClientRect(), s = r.height / oh;
    const dy = (r.top + r.height / 2 + ((box.up - box.down) / 2) * s - base) / s;
    tops.push({ job, probe, top: Number.isFinite(dy) ? Math.round(dy * 4) / 4 + "px" : null });
  }
  for (const { job, probe, top } of tops) {
    probe.remove();
    if (top !== null) job.t.style.top = top;
  }
}

export function GroupPill({ ls, g, size = "", tip, onClick, look, gone }: {
  /** the group's lines at any depth, oldest first */
  ls: readonly LineInput[];
  /** the group */
  g: number;
  size?: "" | "lg";
  tip?: string;
  onClick?: (e: MouseEvent) => void;
  /** a colour being picked, shown before the edit lands */
  look?: { colour?: string };
  /** hidden but keeping its space (a station row's bullets past its "+") */
  gone?: boolean;
}) {
  const t = today.value;
  const b = groupBullet(ls, g, (id) => t.get(id)?.riders ?? 0);
  // T-1817: kept readable on the page's shade
  const c = legibleOn(look?.colour ?? b.colour, shade.value === "dark");
  // T-1835: the text's capitals (or, in other scripts, its ink) centred in the pill. Measured where the
  // pill is: the dock is zoomed, which rounds the line box, so the font's metrics alone land 1-2 px high.
  const epoch = bulletEpoch.value, scale = uiScale.value;
  const pill = useRef<HTMLSpanElement>(null), text = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const p = pill.current, el = text.current;
    if (!p || !el) return;
    pending.set(p, { p, t: el, text: b.text, fontPx: size === "lg" ? 16 : 12 });
    if (!scheduled) {
      scheduled = true;
      queueMicrotask(flushPills);
    }
    return () => { pending.delete(p); };
  }, [b.text, size, epoch, scale]);
  return (
    <span ref={pill} class={"group-pill " + size + (onClick ? " link" : "")} style={{ "--c": c, visibility: gone ? "hidden" : undefined }} data-tip={tip} onClick={onClick}>
      <span ref={text} class="group-pill-text">{b.text}</span>
    </span>
  );
}
