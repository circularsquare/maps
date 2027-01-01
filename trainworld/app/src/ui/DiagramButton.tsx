import type { JSX } from "preact";
import { computed } from "@preact/signals";
import { diagramBullets, diagramBusLayout, diagramModes, lineKinds, diagramProgress, diagramReady, diagramShown, diagramStopsByCity, diagramWater, diagramWidth, saveDiagramPicture, type DiagramMode, type PictureKind } from "../diagram/view";
import { WIDTH_MAX, WIDTH_MIN } from "../diagram/draw";
import { t, type MessageKey } from "../i18n";
import { tipKeys } from "./tip";
import { MODES as ALL_MODES, type ModeSpec } from "../game/modes";
import { world } from "../game/world";
import { BusyTag } from "./BusyTag";
import { ShareButton } from "./Community";
import { LoadBar } from "../map/LoadBar";
import { Check, Icon } from "./widgets";
import { useEffect, useRef, useState } from "preact/hooks";
import { diagramCities } from "../game/diagramCities";
import { NO_CITIES } from "../workers/saveFile";
import { cityById, isCity } from "../game/cities";
import { tPlace } from "../i18n/places";
import { realmName, zoneRealm } from "../game/realms";

/** T-2160: the network diagram in place of the map, and back (no key while it is a work in progress, T-2608). */
export function DiagramButton() {
  const on = diagramShown.value;
  const tip = on ? t("diagramButton.showMap") : t("diagramButton.showDiagram");
  return <button type="button" class={"btn icon map-diagram" + (on ? " on" : "")} data-tip={tipKeys(tip)} aria-label={tip} aria-pressed={on}
    onClick={() => (diagramShown.value = !on)}>
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
      <path d="M1.5 3.5l4-1.5 5 2 4-1.5v9.5l-4 1.5-5-2-4 1.5z" />
      <path d="M5.5 2v9.5M10.5 4v9.5" />
    </svg>
  </button>;
}

const MODES: { mode: DiagramMode; tip: MessageKey; icon: () => JSX.Element }[] =
  ALL_MODES.filter((m): m is ModeSpec & { diagram: NonNullable<ModeSpec["diagram"]> } => m.diagram !== undefined)
    .map((m) => ({ mode: m.diagram.mode, tip: m.diagram.tip, icon: Icon[m.icon] }));

/** T-3360: a toggle per kind of line the network has, when it has more than one kind */
function ModeButtons({ has }: { has: Set<DiagramMode> }) {
  const on = diagramModes.value;
  return <>{MODES.filter((m) => has.has(m.mode)).map(({ mode, tip, icon: I }) =>
    <button key={mode} type="button" class={"btn icon diagram-mode" + (on[mode] ? " on" : "")} data-tip={t(tip)} aria-label={t(tip)} aria-pressed={on[mode]}
      onClick={() => (diagramModes.value = { ...on, [mode]: !on[mode] })}><I /></button>)}</>;
}

/** A zone chosen before stays listed so it can be unticked. */
const listedCities = computed(() => {
  const out = new Set(diagramStopsByCity.value.keys());
  for (const c of diagramCities.value) if (c !== NO_CITIES) out.add(c);
  return [...out].sort((a, b) => cityName(a).localeCompare(cityName(b)));
});
const cityName = (z: string) => (isCity(z) ? tPlace(z, cityById(z).name) : z);

/** T-3826: the listed cities by realm (the map's regions), each alphabetical; cities in no realm after them, bare */
function byRealm(cities: string[]): { realms: { id: string; name: string; cities: string[] }[]; bare: string[] } {
  const groups = new Map<string, string[]>(), bare: string[] = [];
  for (const c of cities) {
    const r = isCity(c) ? zoneRealm(c) : null;
    if (r) groups.set(r, [...(groups.get(r) ?? []), c]);
    else bare.push(c);
  }
  const realms = [...groups].map(([id, cs]) => ({ id, name: realmName(id), cities: cs })).sort((a, b) => a.name.localeCompare(b.name));
  return { realms, bare };
}

/** a list under its button (`box` holds both), closed by a press elsewhere or Esc */
function useDropdown() {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    // Esc closes the list alone, not the diagram
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") (e.stopPropagation(), setOpen(false)); };
    document.addEventListener("pointerdown", away, true);
    document.addEventListener("keydown", esc, true);
    return () => { document.removeEventListener("pointerdown", away, true); document.removeEventListener("keydown", esc, true); };
  }, [open]);
  return { open, setOpen, box };
}

const PICTURES: PictureKind[] = ["png", "svg"];

function SavePicture() {
  const { open, setOpen, box } = useDropdown();
  return <div class="diagram-drop" ref={box}>
    <button type="button" class={"btn icon diagram-save" + (open ? " on" : "")} data-tip={t("diagramButton.savePicture")} aria-label={t("diagramButton.savePicture")} aria-expanded={open}
      onClick={() => setOpen(!open)}><Icon.download /></button>
    {open && <ul class="diagram-drop-list diagram-formats">
      {PICTURES.map((kind) => <li key={kind}><button type="button" class="btn text" onClick={() => (setOpen(false), saveDiagramPicture(kind))}>{kind.toUpperCase()}</button></li>)}
    </ul>}
  </div>;
}

/** T-3409, T-3826: the cities the diagram is of: a list under its button, every city first (the whole network), then each
 * region with a box (ticked when all its cities are, half lit when some are) and its cities under it when opened */
function CityChoice({ cities }: { cities: string[] }) {
  const { open, setOpen, box } = useDropdown();
  /** the regions opened; a list of one region opens on it */
  const [opened, setOpened] = useState<ReadonlySet<string>>(new Set());
  const saved = diagramCities.value;
  // an empty saved choice is the whole network, shown as every city ticked; [NO_CITIES] is nothing ticked and nothing drawn
  const chosen = saved.includes(NO_CITIES) ? [] : saved.length ? saved : cities;
  const set = (next: string[]) => {
    const u = [...new Set(next)].sort();
    // every city ticked is the whole network's layout, saved as the empty choice
    diagramCities.value = u.length === cities.length ? [] : u.length ? u : [NO_CITIES];
  };
  const allN = cities.filter((c) => chosen.includes(c)).length;
  const { realms, bare } = byRealm(cities);
  const city = (c: string, inRealm: boolean) => <li key={c} class={inRealm ? "in-realm" : undefined}>
    <Check checked={chosen.includes(c)} onChange={(on) => set(on ? [...chosen, c] : chosen.filter((x) => x !== c))}>{cityName(c)}</Check>
  </li>;
  return <div class="diagram-drop" ref={box}>
    <button type="button" class={"btn icon" + (open ? " on" : "")} data-tip={t("diagramButton.chooseCities")} aria-label={t("diagramButton.chooseCities")} aria-expanded={open}
      onClick={() => setOpen(!open)}><Icon.cities /></button>
    {open && <ul class="diagram-drop-list">
      <li><label class="check">
        <input type="checkbox" class={allN > 0 && allN < cities.length ? "some" : undefined} checked={allN === cities.length}
          onChange={() => set(allN === cities.length ? [] : cities)} />
        <span>{t("cities.all")}</span>
      </label></li>
      {realms.flatMap((r) => {
        // `opened` holds the regions flipped from how they start: open when the list has one region, else closed
        const n = r.cities.filter((c) => chosen.includes(c)).length, isOpen = opened.has(r.id) !== (realms.length === 1);
        const flip = () => { const next = new Set(opened); if (next.has(r.id)) next.delete(r.id); else next.add(r.id); setOpened(next); };
        return [
          <li key={"realm " + r.id} class="realm">
            <button type="button" class={"btn icon mini chevron" + (isOpen ? " open" : "")} aria-label={r.name} aria-expanded={isOpen} onClick={flip}><Icon.chevron /></button>
            <label class="check">
              <input type="checkbox" class={n > 0 && n < r.cities.length ? "some" : undefined} checked={n === r.cities.length}
                onChange={() => set(n === r.cities.length ? chosen.filter((c) => !r.cities.includes(c)) : [...chosen, ...r.cities])} />
              <span>{r.name}</span>
            </label>
          </li>,
          ...(isOpen ? r.cities.map((c) => city(c, true)) : []),
        ];
      })}
      {bare.map((c) => city(c, false))}
    </ul>}
  </div>;
}

/** T-2161, T-2163: the map's upper left while the diagram is up: the way back to the map (T-2416), the
 * save button, the first layout's loading bar (T-2235, as the demand status's) and the busy tag. */
export function DiagramTopLeft() {
  const share = diagramProgress.value, kinds = lineKinds(world.value);
  const cities = listedCities.value, showModes = kinds.size >= 2, showCities = cities.length >= 2 || diagramCities.value.length > 0;
  const canBusLayout = kinds.has("bus") && (kinds.has("train") || kinds.has("tram"));
  return <div class="map-top-left">
    <div class="map-top-row">
      <button type="button" class="btn icon diagram-exit" data-tip={tipKeys(t("diagramButton.showMap"))} aria-label={t("diagramButton.showMap")} onClick={() => (diagramShown.value = false)}><Icon.cross /></button>
      {showModes && <ModeButtons has={kinds} />}
      {showModes && showCities && <i class="diagram-rule" aria-hidden="true" />}
      {showCities && <CityChoice cities={cities} />}
      <button type="button" class={"btn icon diagram-water" + (diagramWater.value ? " on" : "")} data-tip={t("diagramButton.showWater")} aria-label={t("diagramButton.showWater")} aria-pressed={diagramWater.value} onClick={() => (diagramWater.value = !diagramWater.value)}><Icon.waves /></button>
      <button type="button" class={"btn icon diagram-bullets" + (diagramBullets.value ? " on" : "")} data-tip={t("diagramButton.showBullets")} aria-label={t("diagramButton.showBullets")} aria-pressed={diagramBullets.value} onClick={() => (diagramBullets.value = !diagramBullets.value)}><Icon.bullets /></button>
      {canBusLayout && <button type="button" class={"btn icon diagram-bus-layout" + (diagramBusLayout.value ? " on" : "")} data-tip={t("diagramButton.busLayout")} aria-label={t("diagramButton.busLayout")} aria-pressed={diagramBusLayout.value} onClick={() => (diagramBusLayout.value = !diagramBusLayout.value)}><Icon.busLayout /></button>}
      <label class="slider diagram-width" data-tip={t("diagramButton.lineWidth")}>
        <input type="range" min={WIDTH_MIN} max={WIDTH_MAX} step={0.01} value={diagramWidth.value} aria-label={t("diagramButton.lineWidth")}
          onInput={(e) => (diagramWidth.value = Number((e.target as HTMLInputElement).value))} />
      </label>
      {diagramReady.value && <SavePicture />}
      {diagramReady.value && <ShareButton />}
      {share !== null && <div class="status-tag" role="status">
        <span class="demand-busy">{t("diagramButton.calculating")}</span>
        <LoadBar fraction={share} step={t("diagramButton.calculating")} thin tip={`${Math.floor(share * 100)}%`} />
      </div>}
      <BusyTag />
    </div>
  </div>;
}
