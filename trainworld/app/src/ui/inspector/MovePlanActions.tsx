// T-4864 M3: Construct / Discard controls and price preview for a pending MovePlan group,
// shared by TrackInspector, StationInspector, and JunctionInspector.

import { money } from "../../game/format";
import { quoteMoney, useConstructQuote } from "../../game/quotes";
import { edit, say } from "../../game/world";
import { t } from "../../i18n";
import { Actions } from "../widgets";

export function MovePlanActions({ root }: { root: number }) {
  const q = useConstructQuote("move", root);
  const construct = async () => {
    const a = await edit({ op: "constructMoveGroup", root }, false, false, "click");
    if (a.ok) say(t("movePlan.constructed", { price: money(a.charge * 1e6) }));
  };
  const discard = async () => {
    await edit({ op: "discardMoveGroup", root });
  };
  return (
    <Actions>
      <button class="btn text" onClick={() => void construct()}>
        {!q ? t("movePlan.construct") : t("movePlan.constructFor", { price: quoteMoney(q.total, q.estimate) })}
      </button>
      <button class="btn text" onClick={() => void discard()}>
        {t("movePlan.discard")}
      </button>
    </Actions>
  );
}
