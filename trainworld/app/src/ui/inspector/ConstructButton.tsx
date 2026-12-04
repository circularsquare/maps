import { money } from "../../game/format";
import { useLineQuote } from "../../game/quotes";
import { t } from "../../i18n";

/** A planned line's Construct button with its price, asked of the clock worker while the panel is
 * open (T-1171); the price is left off until the first answer. `kind`: what the line runs. */
export function ConstructButton({ num, build, kind }: { num: number; build: () => void; kind: "line" | "tram" | "bus" | "boat" }) {
  const q = useLineQuote(num);
  const tip = !q ? t("constructButton.tipNone", { kind })
    : q.trains > 0 ? t("constructButton.tipBoth", { kind, build: money(q.build), trains: money(q.trains) })
    : t("constructButton.tipBuild", { kind, build: money(q.build) });
  return (
    // data-line-edit: a press here is not "a click away" from the title editor, which would close it, shift the
    // panel and eat the click; the press keeps focus in the name box (T-3891)
    <button class="btn text" data-line-edit data-tip={tip} onMouseDown={(e) => e.preventDefault()} onClick={build}>
      {!q ? t("constructButton.plain")
        : t(q.crossovers && q.build > 0 && q.trains === 0 ? "constructButton.crossovers" : "constructButton.priced", { price: money(q.build + q.trains) })}
    </button>
  );
}
