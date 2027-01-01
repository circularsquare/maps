import { useLayoutEffect, useRef } from "preact/hooks";
import { cityById, type CityId } from "../game/cities";
import { allRegions, clickRegion, pickNames, REAL_REGIONS, widerNetwork } from "../game/realStarts";
import { shade, theme } from "../game/ui";
import { language, t, tCountry } from "../i18n";
import { tPlace } from "../i18n/places";
import { regionMap } from "../map/regionMap";
import { Modal } from "./Modal";
import { Icon } from "./widgets";
import "./achievements.css";

const available = new Set(REAL_REGIONS);

export function RealNetworks({ regions, start, onPick, onClose }: {
  regions: CityId[]; start: CityId | null; onPick: (ids: CityId[]) => void; onClose: () => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const marked = useRef<HTMLDivElement>(null);
  const map = useRef<ReturnType<typeof regionMap> | null>(null);
  const last = useRef<HTMLButtonElement>(null);
  const names = pickNames(regions);
  const wider = widerNetwork(regions);
  const markers = Array.from(available, id => ({ id, name: tPlace(id, cityById(id).name) }))
    .sort((a, b) => a.name.localeCompare(b.name, language.value));
  const markerKey = JSON.stringify(markers);
  const picked = new Set(regions);
  const tap = (id: CityId) => {
    const next = clickRegion(regions, id);
    if (next !== regions) onPick(next);
  };

  useLayoutEffect(() => {
    const opened = regionMap(canvas.current!, {
      colors: ["--region-land", "--real-available", "--accent"], marked: marked.current!, openOn: regions, around: start,
    });
    map.current = opened;
    return () => opened.destroy();
  }, [markerKey]);
  useLayoutEffect(() => {
    map.current?.update({
      level: city => picked.has(city.id) ? 2 : available.has(city.id) ? 1 : 0,
      tip: city => tPlace(city.id, city.name),
      tap,
    });
  }, [regions, theme.value, shade.value, markerKey]);
  useLayoutEffect(() => {
    last.current?.scrollIntoView({ block: "nearest" });
    // Removing the focused button leaves the body holding keys the start menu blocks.
    const box = canvas.current!.closest("dialog")!;
    if (!box.contains(document.activeElement)) box.querySelector<HTMLElement>("[autofocus]")!.focus();
  }, [regions]);

  return <Modal open onClose={onClose} title={t("newGame.realNetwork")} cls="real-networks">
    <div class="real-picks">
      <div class="real-actions">
        {wider && <button class="btn text" data-network={wider.id} onClick={() => onPick([...new Set([...regions, ...wider.regions])])}>
          {t("newGame.realWhole", { country: tCountry(wider.country!) })}
        </button>}
        {regions.length < available.size && <button class="btn text" data-all onClick={() => onPick(allRegions(regions, start))}>{t("newGame.realAll")}</button>}
        {!!regions.length && <button class="btn text" onClick={() => onPick([])}>{t("newGame.realClear")}</button>}
      </div>
      <div class="real-list">
        {names.map(({ name, regions: row }, i) => <button key={row[0]} class="btn text"
          ref={i === names.length - 1 ? last : undefined} aria-label={t("newGame.realRemove", { name })}
          onClick={() => onPick(regions.filter(id => !row.includes(id)))}>{name}<Icon.cross /></button>)}
      </div>
    </div>
    <div class="real-map">
      <canvas ref={canvas} data-tip="" />
      <div class="city-picks" data-shade={shade.value} ref={marked}>
        {markers.map(({ id, name }) => <button key={id} data-city={id} aria-label={name} aria-pressed={picked.has(id)}
          class={"city-pick" + (picked.has(id) ? "" : " off")} onClick={() => tap(id)}><span>{name}</span></button>)}
      </div>
    </div>
  </Modal>;
}
