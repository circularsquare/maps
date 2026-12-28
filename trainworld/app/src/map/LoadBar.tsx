// The load bar, shared by the loading card and statuses (ui/) and the map's zone bars (map/zoneLoading.ts).

import { t, tNumber } from "../i18n";

export function loadBarTip(pct: number, step: string) {
  return t("loadingScreen.loaded", { pct: tNumber(pct), step });
}

/** T-243: a bar filling as the load goes, in place of a percentage; the percentage is its hover.
 * The fill jumps to each new value (no transition). */
export function LoadBar({ fraction, step, thin, tip, quiet }: { fraction: number; step: string; thin?: boolean; tip?: string; quiet?: boolean }) {
  const pct = Math.floor(fraction * 100);
  return <span class={"load-bar" + (thin ? " thin" : "") + (quiet ? " quiet" : "")} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}
    data-tip={quiet ? undefined : tip ?? loadBarTip(pct, step)}>
    <i class="load-fill" style={{ width: `${fraction * 100}%` }} />
  </span>;
}
