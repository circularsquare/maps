// T-3413: discreet lineage tooltip text for Copy marks on save and Community cards.
import { t } from "../i18n";
import type { ShareLineage } from "./community";
import type { SaveSlot } from "../workers/saveFile";

const stripCtrl = (s?: string) => s?.replace(/[\u0000-\u001f]/g, "").trim() || undefined;

/** Lineage parts (immediate parent, then distinct original author if 2+ hops); empty when unattributed. */
function lineageParts(by?: string, title?: string, origBy?: string): string[] {
  const b = stripCtrl(by), tl = stripCtrl(title), ob = stripCtrl(origBy);
  const parts: string[] = [];
  if (tl && b) parts.push(t("savesPanel.copiedFromBy", { title: tl, name: b }));
  else if (b) parts.push(t("savesPanel.copiedFrom", { name: b }));
  else if (tl) parts.push(t("savesPanel.copiedFromTitle", { title: tl }));
  if (ob && ob !== b) parts.push(t("savesPanel.originallyBy", { name: ob }));
  return parts;
}

/** Hover text for the Copy mark on a saved game card (Saves panel and Start menu). */
export function slotCopyTip(slot: Pick<SaveSlot, "copyBy" | "copyTitle" | "origBy">): string {
  const parts = lineageParts(slot.copyBy, slot.copyTitle, slot.origBy);
  return parts.length ? [...parts, t("savesPanel.copyMarkTip")].join(" · ") : t("savesPanel.copyMarkTip");
}

/** Hover text for the Copy mark on a Community card or detail header; undefined when unattributed. */
export function shareCopyTip(lineage?: ShareLineage): string | undefined {
  if (!lineage) return undefined;
  const src = lineage.parent ?? lineage.root;
  const origBy = lineage.parent ? lineage.root.name : undefined;
  const parts = lineageParts(src.name || undefined, src.title || undefined, origBy || undefined);
  return parts.length ? parts.join(" · ") : undefined;
}
