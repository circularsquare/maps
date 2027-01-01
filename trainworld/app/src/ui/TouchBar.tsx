// The touch control bar (T-1260; docs/ui-building.md "Building by touch"): big buttons to confirm,
// take back and stop what a build tool is placing on a touch screen, in the note row under the map
// (ui/ToolNotes.tsx). map/toolTouch.ts says what it offers.

import { touchActions, touchCtl } from "../map/touch";
import { Icon } from "./widgets";
import { t } from "../i18n";

export function TouchBar() {
  const ctl = touchCtl.value;
  if (!ctl) return null;
  return (
    <div class="touch-bar">
      {ctl.confirm !== null && (
        <button class="btn icon tb ok" disabled={!ctl.confirm} data-tip={ctl.confirmTip} aria-label={ctl.confirmTip} onClick={() => touchActions.confirm()}><Icon.check /></button>
      )}
      {ctl.back && <button class="btn icon tb back" data-tip={t("touchBar.undo")} aria-label={t("touchBar.undo")} onClick={() => touchActions.back()}><Icon.undo /></button>}
      <button class="btn icon tb stop" data-tip={ctl.stopTip} aria-label={ctl.stopTip} onClick={() => touchActions.stop()}><Icon.cross /></button>
    </div>
  );
}
