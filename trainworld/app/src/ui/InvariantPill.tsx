// T-5477: a loud red pill in the map's corner while a runtime invariant of the track model is broken (dev builds, 8800,
// `?invariants=1` only: game/runtimeInvariants.ts). Its text is for Anita and agents, never players, so it is not
// translated.

import { locateStation } from "./locate";
import { useState } from "preact/hooks";
import { dismissInvariants, invariantBreaks, invariantsReport } from "../game/runtimeInvariants";

// (inline: dev-only, and style.css is past the line limit)
const PILL = { position: "absolute", left: "8px", bottom: "60px", zIndex: 9, zoom: "var(--ui, 1)", display: "flex", alignItems: "center", gap: "6px",
  maxWidth: "calc(100% - 16px)", padding: "4px 4px 4px 10px", borderRadius: "10px", background: "#d0021b", color: "#fff", fontSize: "12px" } as const;
const WHERE = { display: "block", textAlign: "left", width: "100%", border: 0, padding: 0, background: "transparent", color: "inherit", font: "inherit", lineHeight: "20px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } as const;
const BTN = { flex: "none", padding: "1px 8px" } as const;

export function InvariantPill() {
  const [copied, setCopied] = useState(false);
  const breaks = invariantBreaks.value;
  if (!breaks.length) return null;
  const copy = () => {
    void navigator.clipboard.writeText(invariantsReport()).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }, () => {});
  };
  return <div class="invariant-pill" role="alert" style={PILL}>
    <div style={{ minWidth: 0, maxHeight: "120px", overflowY: "auto" }}>
      {breaks.map(({ inv, cause, opening, count, examples }) => {
        const { size, at, line, name, node, detail } = examples[0];
        const where = [line != null ? `line ${line}${name ? ` "${name}"` : ""}` : "", node != null ? `node ${node}` : ""].filter(Boolean).join(", "); // i18n-ignore: dev only
        const worst = [size && `${size.value.toFixed(2)} ${size.unit}`, where || detail].filter(Boolean).join(", ");
        const label = <><b>{inv}</b>{cause && " " + cause}, {opening ? "since opening" : "after an edit"}: {count} {count === 1 ? "place" : "places"}, worst {worst}</>; // i18n-ignore: dev only
        return at ? <button style={{ ...WHERE, cursor: "pointer" }} title={detail} onClick={() => locateStation(...at)}>{label}</button>
          : <div style={WHERE} title={detail}>{label}</div>;
      })}
    </div>
    <button class="btn" style={BTN} onClick={copy}>{copied ? "Copied" : "Copy"}</button>{/* i18n-ignore: dev only */}
    <button class="btn" style={BTN} onClick={dismissInvariants}>Dismiss</button>{/* i18n-ignore: dev only */}
  </div>;
}
