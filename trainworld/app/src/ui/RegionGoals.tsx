import { useLayoutEffect, useRef, useState } from "preact/hooks";
import { goalsElsewhere, goalsShown } from "../game/otherGames";
import { pctWhole } from "../game/tripText";
import { shade, theme } from "../game/ui";
import { t, tNumber } from "../i18n";
import { tPlace } from "../i18n/places";
import { regionMap, shares } from "../map/regionMap";
import { Modal } from "./Modal";

export function RegionGoals({ onClose }: { onClose: () => void }) {
  const [others, setOthers] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const map = useRef<ReturnType<typeof regionMap> | null>(null);
  const goals = goalsShown(others);
  useLayoutEffect(() => {
    const opened = regionMap(canvas.current!, (city, share) => {
      const name = tPlace(city.id, city.name);
      return share ? name + "\n" + t("achievements.goalToast", { share: tNumber(share) }) : name;
    });
    map.current = opened;
    return () => opened.destroy();
  }, []);
  // Money updates include fresh records even when no goal changed.
  useLayoutEffect(() => map.current?.update(goals), [JSON.stringify(goals), theme.value, shade.value]);

  return <Modal open onClose={onClose} title={t("regionGoals.title")} cls="region-goals">
    <div class="region-key">
      <strong>{t("cityDetails.trainShare")}</strong>
      <div class="region-colors">
        {shares.map((share, i) => <span key={share}>
          <i style={{ background: `var(--goal-${i})` }} />{share ? pctWhole(share / 100) : t("regionGoals.none")}
        </span>)}
      </div>
      {!!Object.keys(goalsElsewhere.value).length && <label>
        <input type="checkbox" checked={others} onChange={e => setOthers(e.currentTarget.checked)} />
        {t("regionGoals.others")}
      </label>}
    </div>
    <canvas ref={canvas} data-tip="" />
  </Modal>;
}
