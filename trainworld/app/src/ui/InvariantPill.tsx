// T-5477: a loud red pill in the map's corner while a runtime invariant of the track model is broken (dev builds, 8800,
// `?invariants=1` only: game/runtimeInvariants.ts). Its text is for Anita and agents, never players, so it is not
// translated.

import { useState } from "preact/hooks";
import { dismissInvariants, invariantBreaks, invariantsReport } from "../game/runtimeInvariants";

// (inline: dev-only, and style.css is past the line limit)
const PILL = { position: "absolute", left: "8px", bottom: "60px", zIndex: 9, zoom: "var(--ui, 1)", display: "flex", alignItems: "center", gap: "6px",
  maxWidth: "calc(100% - 16px)", padding: "4px 4px 4px 10px", borderRadius: "999px", background: "#d0021b", color: "#fff", fontSize: "12px" } as const;
const WHERE = { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } as const;
const BTN = { flex: "none", padding: "1px 8px" } as const;

export function InvariantPill() {
  const [copied, setCopied] = useState(false);
  const breaks = invariantBreaks.value;
  if (!breaks.length) return null;
  const b = breaks[0];
  const where = [b.line != null ? `line ${b.line}${b.name ? ` "${b.name}"` : ""}` : "", b.node != null ? `node ${b.node}` : ""].filter(Boolean).join(", "); // i18n-ignore: dev only
  const copy = () => {
    void navigator.clipboard.writeText(invariantsReport()).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }, () => {});
  };
  return <div class="invariant-pill" role="alert" title={b.detail} style={PILL}>
    <b>{b.inv}</b>
    <span style={WHERE}>{where || b.detail}</span>
    {breaks.length > 1 && <span>+{breaks.length - 1}</span>}
    {b.count > 1 && <span>x{b.count}</span>}
    <button class="btn" style={BTN} onClick={copy}>{copied ? "Copied" : "Copy"}</button>{/* i18n-ignore: dev only */}
    <button class="btn" style={BTN} onClick={dismissInvariants}>Dismiss</button>{/* i18n-ignore: dev only */}
  </div>;
}
