import { useLayoutEffect, useRef, useState } from "preact/hooks";
import { goalsElsewhere, goalsShown } from "../game/otherGames";
import { pctWhole } from "../game/tripText";
import { shade, theme } from "../game/ui";
import { t, tNumber } from "../i18n";
import { tPlace } from "../i18n/places";
import { GOAL_SHARES, regionStars } from "../game/goalRules";
import { regionMap } from "../map/regionMap";
import { Check } from "./widgets";
import { Modal } from "./Modal";
import { tipPoints } from "./tip";

const shares = [0, ...GOAL_SHARES];
const colors = shares.map((_, i) => `--goal-${i}`);
function tier(share = 0) {
  for (let i = shares.length - 1; i > 0; i--) if (share >= shares[i]) return i;
  return 0;
}

export function RegionGoals({ onClose }: { onClose: () => void }) {
  const [others, setOthers] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const map = useRef<ReturnType<typeof regionMap> | null>(null);
  const goals = goalsShown(others);
  useLayoutEffect(() => {
    const opened = regionMap(canvas.current!, { colors });
    map.current = opened;
    return () => opened.destroy();
  }, []);
  // Money updates include fresh records even when no goal changed.
  useLayoutEffect(() => map.current?.update({
    level: city => tier(goals[city.id]),
    tip: city => {
      const name = tPlace(city.id, city.name);
      const share = shares[tier(goals[city.id])];
      return share ? [name, t("achievements.goalToast", { share: tNumber(share) }), tipPoints(regionStars(city.id, share))].join("\n") : name;
    },
  }), [JSON.stringify(goals), theme.value, shade.value]);

  return <Modal open onClose={onClose} title={t("regionGoals.title")} cls="region-goals">
    <div class="region-key">
      <strong>{t("cityDetails.trainShare")}</strong>
      <div class="region-colors">
        {shares.map((share, i) => <span key={share}>
          <i style={{ background: `var(${colors[i]})` }} />{share ? pctWhole(share / 100) : t("regionGoals.none")}
        </span>)}
      </div>
      {!!Object.keys(goalsElsewhere.value).length && <Check checked={others} onChange={setOthers}>
        {t("regionGoals.others")}
      </Check>}
    </div>
    <canvas ref={canvas} data-tip="" />
  </Modal>;
}
