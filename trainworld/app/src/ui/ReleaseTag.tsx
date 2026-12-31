import { t } from "../i18n";
import { compareRelease, runningRelease } from "../game/release";

/** `plain`: the version alone, not marked as older or newer than this game's */
export function ReleaseTag({ release: r, plain }: { release?: string; plain?: boolean }) {
  if (!r) return null;
  const c = plain ? 0 : compareRelease(r, runningRelease());
  const [cls, tip] = !c ? [undefined, undefined] : c < 0 ? ["save-release-older", t("savesPanel.releaseOlder")] : ["save-release-newer", t("savesPanel.releaseNewer")];
  return <span class="save-release"> · <span class={cls} data-tip={tip}>{r}</span></span>;
}
