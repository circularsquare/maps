// The search box at the map's upper left, under the station ridership row (T-148, T-1868): stations, lines, cities, towns and
// neighbourhoods by name (game/search.ts; towns from a worker, game/placeSearch.ts, T-4004, which loads
// the view's place lists on first focus). Most of the time it is a small magnifying glass (T-211); a click on it, "/", Ctrl+K or
// Ctrl+F opens the box
// and focuses it, the arrow keys move through the results, Enter picks, and Escape, a pick or
// leaving the box empty closes it again. Picking moves the camera there at once (no flight, like
// every other state change) and, with no build tool on, selects the station or line; with a tool
// on it only moves the camera, so a half-drawn route or a line being edited carries on there.

import { FindInput, SearchIcon } from "./FindInput";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { activeCity } from "../game/cities";
import { zoneAt } from "../game/zones";
import { realmOfPlace, showRealm, showZoneRealm } from "../game/realms";
import { findPlaces, placeResults } from "../game/placeSearch";
import { viewCentre } from "../game/listScope";
import { normalise, search, type SearchHit } from "../game/search";
import { ask, selection, tool } from "../game/ui";
import type { LineInput } from "../game/types";
import { world } from "../game/world";
import { sortLines } from "../game/placeLineOrder";
import { live } from "../map/live";
import { composing, keyIsTheirs } from "../game/keys";
import { locateLine, locateStation, playerMovedCamera } from "./locate";
import { goToCity } from "./Cities";
import { Chip } from "./widgets";
import { shapeOf } from "../game/lineShapeState";
import { language, t } from "../i18n";
import { tipKeys } from "./tip";

/** The zoom a town or neighbourhood opens at (T-177), by its OSM kind: a town whole, a
 * neighbourhood at street level. */
const PLACE_ZOOM: Record<string, number> = {
  city: 12, town: 12.5, borough: 12, suburb: 13, quarter: 14, village: 13.5, neighbourhood: 14.5, hamlet: 14,
};
/** The word a place's row uses for its OSM kind (search.placeKind picks the wording). */
const PLACE_KIND: Record<string, string> = {
  city: "city", town: "town", borough: "borough", suburb: "neighborhood", quarter: "neighborhood",
  village: "village", neighbourhood: "neighborhood", hamlet: "village",
};

/** Move the camera to a result and select it. */
export function goTo(hit: SearchHit) {
  const map = live.map;
  const selecting = tool.peek() === "select";
  playerMovedCamera();
  // T-975: a city or place picked in a realm not shown shows it
  if (hit.kind === "city") {
    showZoneRealm(hit.city.id);
    goToCity(hit.city);
    return;
  }
  if (hit.kind === "place") {
    showRealm(realmOfPlace(hit.lng, hit.lat));
    map?.jumpTo({ center: [hit.lng, hit.lat], zoom: PLACE_ZOOM[hit.place.kind] ?? 14 });
    activeCity.value = zoneAt(hit.lng, hit.lat);
    // as for a city: a station or bubble selection elsewhere would hold the focus there (main.ts)
    const k = selection.peek()?.kind;
    if (selecting && (k === "station" || k === "commuters")) selection.value = null;
    return;
  }
  if (hit.kind === "station") {
    locateStation(hit.lng, hit.lat);
    if (!selecting) return;
    // a name shared by several platforms of one complex selects the member with the most lines
    selection.value = { kind: "station", station: hit.target };
    return;
  }
  locateLine(hit.line.stops);
  if (selecting) selection.value = { kind: "line", line: hit.line.id };
}

/** How long the typing rests before the box searches, ms. */
const SEARCH_SETTLE_MS = 150;

export function Search() {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  // T-211: the box shows only while in use; otherwise a magnifying glass
  const [expanded, setExpanded] = useState(false);
  const [at, setAt] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  // a request to focus the box once it is drawn (it is not in the page while collapsed)
  const focusNext = useRef(false);
  // the query searched: typing settles first, as a big save's search takes a while
  const [searched, setSearched] = useState("");
  useEffect(() => {
    if (!query.trim()) {
      setSearched(query);
      return;
    }
    const timer = setTimeout(() => setSearched(query), SEARCH_SETTLE_MS);
    return () => clearTimeout(timer);
  }, [query]);
  const w = world.value; // results follow the network
  const found = placeResults.value; // and the worker's towns as they arrive (T-4004)
  const lang = language.value;
  const hits = useMemo(() => (open ? search(searched, found) : []), [open, searched, w?.save.stations, w?.save.lines, found, lang]);
  const settled = searched === query;
  // T-4004: towns arriving later keep the row the player moved to under the cursor
  const moved = useRef<string | null>(null);
  const kept = moved.current === null ? -1 : hits.findIndex((h) => hitKey(h) === moved.current);
  const cur = kept >= 0 ? kept : Math.min(at, Math.max(0, hits.length - 1));
  const moveTo = (i: number) => {
    moved.current = hits[i] ? hitKey(hits[i]) : null;
    setAt(i);
  };
  // the view's place lists load on first focus, an empty search
  useEffect(() => {
    const c = viewCentre.peek();
    if (open && c) findPlaces(searched, c[0], c[1]);
  }, [open, searched]);

  const expand = () => {
    if (input.current) {
      input.current.focus();
      input.current.select();
    } else {
      focusNext.current = true;
      setExpanded(true);
    }
  };
  useEffect(() => {
    if (!expanded || !focusNext.current) return;
    focusNext.current = false;
    input.current?.focus();
  }, [expanded]);

  // "/", Ctrl+K or Ctrl+F from anywhere but a text field or an open question (a select lets them
  // through, game/keys.ts). Ctrl+F is kept from the browser's find only then: in another text field
  // it is the browser's. In the box itself Ctrl+K and Ctrl+F select its text.
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const slash = e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey;
      const k = e.key.toLowerCase();
      const ctrl = (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (k === "k" || k === "f");
      if (!slash && !ctrl) return;
      if ((keyIsTheirs(e) && !(ctrl && e.target === input.current)) || ask.peek()) return;
      e.preventDefault();
      expand();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  const close = () => {
    setQuery("");
    setOpen(false);
    setAt(0);
    setExpanded(false);
    input.current?.blur();
  };
  const pick = (hit: SearchHit | undefined) => {
    if (!hit) return;
    close();
    goTo(hit);
  };
  const onKey = (e: KeyboardEvent) => {
    if (composing(e)) return;
    if (e.key === "Escape") {
      e.preventDefault();
      close();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!hits.length) return;
      const n = hits.length;
      moveTo((cur + (e.key === "ArrowDown" ? 1 : n - 1)) % n);
    } else if (e.key === "Enter") {
      e.preventDefault();
      // typed faster than the search settles: the text in the box, searched now
      pick(settled ? hits[cur] : search(query, placeResults.peek())[0]);
    }
  };

  // Collapsed: the magnifying glass only. Leaving an empty box collapses it (onBlur below); with
  // text in it the box stays, so the text is not lost.
  if (!expanded)
    return (
      <div class="map-search closed">
        <button class="btn icon search-open" data-guide="zoom" aria-label={t("search.find")} data-tip={tipKeys(t("search.findTip"))}
          onClick={expand}>
          <SearchIcon />
        </button>
      </div>
    );
  return (
    <div class="map-search">
      <FindInput inputRef={input} onClear={() => setQuery("")} type="text" value={query} placeholder={t("search.find")} aria-label={t("search.find")}
        autocomplete="off" spellcheck={false} role="combobox" aria-expanded={open && !!query.trim()}
        aria-controls="map-search-results" aria-activedescendant={hits.length ? `map-search-${cur}` : undefined}
        onInput={(e) => { setQuery(e.currentTarget.value); setOpen(true); moved.current = null; setAt(0); }}
        onFocus={() => setOpen(true)}
        onBlur={(e) => { setOpen(false); if (!e.currentTarget.value) setExpanded(false); }}
        onKeyDown={onKey} />
      {open && query.trim() && (
        <ul class="map-search-results" id="map-search-results" role="listbox">
          {hits.length === 0 && settled && found.done && found.q === normalise(searched) && <li class="muted none">{t("search.none")}</li>}
          {hits.map((hit, i) => (
            <li id={`map-search-${i}`} role="option" aria-selected={i === cur} class={i === cur ? "on" : ""}
              onMouseDown={(e) => e.preventDefault()} onMouseMove={() => i !== cur && moveTo(i)} onClick={() => pick(hit)}>
              <Row hit={hit} pickLine={(line) => pick({ kind: "line", line, name: line.name })} />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** What a result is, across searches: the row the cursor stays on. */
function hitKey(h: SearchHit): string {
  if (h.kind === "line") return "l" + h.line.id;
  if (h.kind === "city") return "c" + h.city.id;
  if (h.kind === "station") return "s" + h.target;
  return `p${h.place.city}|${h.name}|${h.lng}|${h.lat}`;
}

function Row({ hit, pickLine }: { hit: SearchHit; pickLine: (l: LineInput) => void }) {
  if (hit.kind === "line")
    return <>
      <Chip line={hit.line} size="sm" plain />
      <span class="grow">{hit.name}</span>
      <span class="muted small">{t("search.line")}</span>
    </>;
  if (hit.kind === "city")
    return <>
      <i class="search-mark city" />
      <span class="grow">{hit.name}{hit.matched && <><br /><span class="muted small">{t("search.matched", { name: hit.matched })}</span></>}</span>
      <span class="muted small">{t("search.city")}</span>
    </>;
  if (hit.kind === "place")
    return <>
      <i class="search-mark place" />
      <span class="grow">{hit.name}{hit.tag && <><br /><span class="muted small">{hit.tag}</span></>}</span>
      <span class="muted small">{t("search.placeKind", { kind: PLACE_KIND[hit.place.kind] ?? "other" })}</span>
    </>;
  return <>
    <i class="search-mark" />
    {/* a same-named result's tag goes on a line of its own, so a long name's ellipsis never hides it */}
    <span class={"grow" + (hit.built ? "" : " muted")}>{hit.name}{hit.tag && <><br /><span class="muted small">{hit.tag}</span></>}</span>
    {hit.lines.length ? <span class="bullets">{chips(hit.lines).map((l) => <Chip line={l} size="sm" pick={pickLine} />)}</span> : <span class="muted small">{t("search.station")}</span>}
  </>;
}

/** A station's line chips, one per look (same badge and colour), at most four, so the name keeps
 * its room. */
function chips(lines: LineInput[]): LineInput[] {
  return [...new Map(sortLines(lines).map((l) => [l.letter + l.colour + shapeOf(l.id), l])).values()].slice(0, 4);
}
