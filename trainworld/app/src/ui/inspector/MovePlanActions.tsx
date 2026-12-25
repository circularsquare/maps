// T-4864 M3: Construct / Discard controls and price preview for a pending MovePlan group,
// shared by TrackInspector, StationInspector, and JunctionInspector.

import { money } from "../../game/format";
import { quoteMoney, useConstructQuote } from "../../game/quotes";
import { sayConstructed } from "../../game/lineActions";
import { edit } from "../../game/world";
import { t, tRich } from "../../i18n";
import { Price } from "../MoneyText";
import { Actions } from "../widgets";

export function MovePlanActions({ root }: { root: number }) {
  const q = useConstructQuote({ kind: "move", id: root });
  const construct = async () => {
    const a = await edit({ op: "constructMoveGroup", root }, false, false, "click");
    if (a.ok) sayConstructed(a, t("movePlan.constructed", { price: money(a.charge * 1e6) }));
  };
  const discard = async () => {
    await edit({ op: "discardMoveGroup", root });
  };
  return (
    <Actions>
      <button class="btn text" onClick={() => void construct()}>
        {!q ? t("movePlan.construct") : <span>{tRich("movePlan.constructFor", { price: <Price dollars={q.total}>{quoteMoney(q.total, q.estimate)}</Price> })}</span>}
      </button>
      <button class="btn text" onClick={() => void discard()}>
        {t("movePlan.discard")}
      </button>
    </Actions>
  );
}
