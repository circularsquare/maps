import type { ComponentChildren } from "preact";
import { money } from "../../game/format";
import { quoteMoney, useConstructQuote } from "../../game/quotes";
import { t } from "../../i18n";
import { Icon } from "../widgets";

type Kind = "line" | "tram" | "bus" | "boat";

/** A planned line's Construct button, its price asked of the clock worker while the panel is open
 * (T-1171) and left off until the first answer. `kind`: what the line runs. */
function ConstructButton({ num, build, kind }: { num: number; build: () => void; kind: Kind }) {
  const q = useConstructQuote("line", num);
  const price = q && quoteMoney(q.total, q.estimate);
  // a bus or ferry line owes no track, and crossovers bought along with vehicles are neither wording's price
  const owed = !q || q.build === 0 || kind === "bus" || kind === "boat" ? "constructButton.priced"
    : !q.crossovers ? "constructButton.track"
    : q.trains === 0 ? "constructButton.crossovers" : "constructButton.priced";
  const action = price ? t(owed, { price }) : t("constructButton.plain");
  const detail = !q ? t("constructButton.tipNone", { kind })
    : q.trains > 0 ? t("constructButton.tipBoth", { kind, build: money(q.build), trains: money(q.trains) })
    : t("constructButton.tipBuild", { kind, build: money(q.build) });
  const tip = action + "\n" + detail + (q?.estimate ? "\n" + t("quote.estimateTip") : "");
  return (
    // data-line-edit: a press here is not "a click away" from the title editor, which would close it, shift the
    // panel and eat the click; the press keeps focus in the name box (T-3891)
    <button class="btn text line-construct" data-line-edit data-tip={tip} aria-label={action} onMouseDown={(e) => e.preventDefault()} onClick={build}>
      <Icon.wrench />{price}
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
