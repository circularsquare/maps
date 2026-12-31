// Parts the Lines and Stations tabs share: the scope toggle, the name filter, the distance column, the name order.

import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import type { Signal } from "@preact/signals";
import { signal } from "@preact/signals";
import { shortDistance } from "../game/format";
import { cityById, viewedZone } from "../game/cities";
import { listScope, scopeEmpty } from "../game/listScope";
import { normalise } from "../game/nameMatch";
import { natural } from "../game/placeLineOrder";
import { FindInput, SearchIcon } from "./FindInput";
import { composing } from "../game/keys";
import { Icon } from "./widgets";
import { t } from "../i18n";
import { tPlace } from "../i18n/places";

export { natural };

/** T-332: the viewed place or the whole world. Over dead space only the world is on offer. `tip`
 * adds a line to the place's hover (T-531). */
export function ScopeToggle({ tip }: { tip?: string }) {
  const zone = viewedZone.value;
  const name = zone ? tPlace(zone, cityById(zone).name) : null;
  const empty = scopeEmpty();
  const here = listScope.value === "here" && !!zone && !empty;
  const hereLabel = name ? t("listParts.only", { name }) : t("listParts.nothingHere");
  return (
    <div class="group scope">
      <button class={"btn icon" + (here ? " on" : "")} disabled={!zone} aria-label={hereLabel}
        data-tip={name ? (empty ? t("listParts.noLines", { name }) : hereLabel + (tip ? "\n" + tip : "")) : hereLabel}
        onClick={() => (listScope.value = "here")}>
        <Icon.pin />
      </button>
      <button class={"btn icon" + (here ? "" : " on")} data-tip={t("listParts.world")} aria-label={t("listParts.world")} onClick={() => (listScope.value = "world")}>
        <Icon.globe />
      </button>
    </div>
  );
}

/** What each list is filtered by, as typed. Kept while the tab is closed, so going back to a station
 * picked from a filtered list finds the list as it was. */
export const linesFind = signal(""), stationsFind = signal("");
export const linesFindOpen = signal(false), stationsFindOpen = signal(false);

/** Whether `name` holds the typed filter `q` (already `normalise`d), read as the search box reads names: case,
 * accents and punctuation aside ("alcala" finds "Alcalá"), spaces optional. */
export function nameHas(name: string, q: string): boolean {
  let n = normed.get(name);
  if (n === undefined) {
    if (normed.size > 50_000) normed.clear();
    normed.set(name, (n = normalise(name)));
  }
  return n.includes(q) || n.replace(/ /g, "").includes(q.replace(/ /g, ""));
}
/** names as `normalise` reads them, kept: a typed filter reads every row's name on each render */
const normed = new Map<string, string>();

/** Square search button in the list header; stays in place and lit while the filter box is open (T-5341), and
 * closes it (dropping the filter) when pressed again. */
export function ListFindButton({ open, text, on }: { open: Signal<boolean>; text: Signal<string>; on: boolean }) {
  return (
    <button class={"btn icon" + (on ? " on" : "")} aria-pressed={on} data-tip={t("listParts.find")} aria-label={t("listParts.find")}
      // keeps focus in the box: its blur would close an empty box before this click, which would then reopen it
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => {
        if (on) { text.value = ""; open.value = false; }
        else open.value = true;
      }}>
      <SearchIcon />
    </button>
  );
}

/** The box over a list that keeps the rows whose name holds what is typed, alongside the scope, the gear's
 * filters and the sort; Esc clears it or closes it when empty, as does leaving it empty. */
export function ListFind({ text, open }: { text: Signal<string>; open: Signal<boolean> }) {
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (open.peek() && !text.peek()) input.current?.focus();
  }, []);
  return (
    <FindInput inputRef={input} type="search" wrap="list-find" class="new-game-find" icon={<SearchIcon />} onClear={() => (text.value = "")} aria-label={t("listParts.find")}
      maxLength={60} spellcheck={false} value={text.value} onInput={(e) => (text.value = (e.currentTarget as HTMLInputElement).value)}
      onBlur={(e) => { if (!e.currentTarget.value) open.value = false; }}
      onKeyDown={(e) => {
        if (e.key !== "Escape" || composing(e)) return;
        e.stopPropagation();
        if (text.peek()) text.value = "";
        else open.value = false;
      }} />
  );
}

/** The name box in a list row (a title's is inspector/NameEdit.tsx): Enter or leaving it keeps a new name, Escape
 * drops it. */
export function ListNameEdit({ name, label, onRename, onClose }: {
  name: string;
  label: string;
  /** called with the trimmed new name when it is not empty and differs */
  onRename: (name: string) => void;
  onClose: () => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  // Escape takes the focused box off the page, which blurs it: that blur must not keep the name
  const dropped = useRef(false);
  useLayoutEffect(() => {
    input.current?.focus();
    input.current?.select();
  }, []);
  const stop = (e: Event) => e.stopPropagation();
  return (
    // `defaultValue`: the row is drawn again while the game runs, which must not undo what is typed
    <input class="name-edit grow" ref={input} defaultValue={name} aria-label={label} onClick={stop} onDblClick={stop} onPointerDown={stop}
      onBlur={(e) => {
        if (dropped.current) return;
        const n = e.currentTarget.value.trim();
        onClose();
        if (n && n !== name) onRename(n);
      }}
      onKeyDown={(e) => {
        if (composing(e)) return;
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape") {
          dropped.current = true;
          onClose();
        }
      }} />
  );
}

/** T-332: a row's distance from the center of the screen. */
export function Near({ m }: { m: number | undefined }) {
  return <span class="val muted w-near" data-tip={m !== undefined ? t("listParts.near", { distance: shortDistance(m) }) : undefined}>{m !== undefined ? shortDistance(m) : ""}</span>;
}

/** Rows with no distance (a line with no stops) sort last whichever way the column runs. */
export const byNear = (a: number | undefined, b: number | undefined, dir: number) =>
  a === undefined || b === undefined ? (a === undefined ? 1 : 0) - (b === undefined ? 1 : 0) : (a - b) * dir;

/** T-1200, T-7019: rows drawn at first, and more each time the list's end scrolls into view.
 * Mounting hundreds of rows in one task stalls a tab open or a scope change while panning. */
export const ROWS_FIRST = 50, ROWS_MORE = 160;

/** Current row batch limit for a scoped list tab, reset to `ROWS_FIRST` on every scope change.
 * Keyed by a generation counter rather than the scope value so an A -> B -> A pan never remounts
 * A's previously grown list in one task. */
export function useRowLimit(scope: string | null): [number, () => void] {
  const prev = useRef(scope);
  const gen = useRef(0);
  if (prev.current !== scope) {
    prev.current = scope;
    gen.current++;
  }
  const curGen = gen.current;
  const [state, setState] = useState({ gen: curGen, limit: ROWS_FIRST });
  const limit = state.gen === curGen ? state.limit : ROWS_FIRST;
  const more = () => setState((s) => ({
    gen: gen.current,
    limit: (s.gen === gen.current ? s.limit : ROWS_FIRST) + ROWS_MORE,
  }));
  return [limit, more];
}

/** An empty row at the list's end that calls `more` when it scrolls into view. */
export function MoreRows({ more }: { more: () => void }) {
  const ref = useRef<HTMLLIElement>(null);
  const call = useRef(more);
  call.current = more;
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) call.current(); }, { rootMargin: "400px 0px" }); // i18n-ignore (CSS)
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return <li ref={ref} class="rows-more" aria-hidden="true" />;
}
