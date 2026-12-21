import { t } from "../i18n";
import { compareRelease, runningRelease } from "../game/release";

export function ReleaseTag({ release: r }: { release?: string }) {
  if (!r) return null;
  const c = compareRelease(r, runningRelease());
  const [cls, tip] = !c ? [undefined, undefined] : c < 0 ? ["save-release-older", t("savesPanel.releaseOlder")] : ["save-release-newer", t("savesPanel.releaseNewer")];
  return <span class="save-release"> · <span class={cls} data-tip={tip}>{r}</span></span>;
}
