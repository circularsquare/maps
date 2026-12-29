import type { ComponentChildren } from "preact";
import { money } from "../../game/format";
import { quoteMoney, useConstructQuote } from "../../game/quotes";
import type { Vehicle } from "../../game/vehicle";
import { t } from "../../i18n";
import { Icon } from "../widgets";
import { Price } from "../MoneyText";

/** A planned line's Construct button, its price asked of the clock worker while the panel is open
 * (T-1171) and left off until the first answer. `vehicle`: what the line runs. */
function ConstructButton({ num, build, vehicle }: { num: number; build: () => void; vehicle: Vehicle }) {
  const q = useConstructQuote({ kind: "line", id: num });
  const price = q && quoteMoney(q.total, q.estimate);
  // a bus or ferry line owes no track, and crossovers bought along with vehicles are neither wording's price
  const owed = !q || q.build === 0 || vehicle === "bus" || vehicle === "boat" ? "constructButton.priced"
    : !q.crossovers ? "constructButton.track"
    : q.trains === 0 ? "constructButton.crossovers" : "constructButton.priced";
  const action = price ? t(owed, { price }) : t("constructButton.plain");
  const detail = !q ? t("constructButton.tipNone", { vehicle })
    : q.trains > 0 ? t("constructButton.tipBoth", { vehicle, build: money(q.build), trains: money(q.trains) })
    : t("constructButton.tipBuild", { vehicle, build: money(q.build) });
  const tip = action + "\n" + detail + (q?.estimate ? "\n" + t("quote.estimateTip") : "");
  return (
    // part of the title editor: building a new line leaves its naming open, the focus in the name box (T-3891)
    <button class="btn text line-construct" data-title-edit data-tip={tip} aria-label={action} onMouseDown={(e) => e.preventDefault()} onClick={build}>
      <Icon.wrench />{q && price && <Price dollars={q.total}>{price}</Price>}
    </button>
  );
}

/** The line under a line panel's title, with Construct at its end while there is something to build. The row is
 * as tall without the button, so nothing below moves when it comes or goes (T-5697). */
export function LineSub({ construct, flush, children }: { construct: Parameters<typeof ConstructButton>[0] | null; flush?: boolean; children: ComponentChildren }) {
  return (
    <div class="line-sub">
      <div class={"sub muted" + (flush ? " flush" : "")}>{children}</div>
      {construct && <ConstructButton {...construct} />}
    </div>
  );
}
