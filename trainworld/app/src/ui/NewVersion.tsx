// T-2962, T-4074: the notice at the top centre of the map when a file of this page did not arrive
// (game/staleBuild.ts). "There's a new version" with Save and reload shows only when the server really has another
// version. Any other such file is a failed connection: the game says so and that the player can go on, and offers
// no reload, which without a connection ends on the browser's error page. Reload writes the autosave first.

import { effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { buildChanged, staleBuild } from "../game/staleBuild";
import { reloadIntoGame } from "../workers/clockClient";
import { Icon } from "./widgets";

export const fileNotice = signal<"new" | "lost" | null>(null);

// here and not in game/staleBuild.ts, whose source is part of the key of players' kept trip results
effect(() => {
  if (!staleBuild.value || fileNotice.peek() === "new") return;
  const check = buildChanged();
  const limit = new Promise<false>((done) => setTimeout(done, 10_000, false));
  void Promise.race([check, limit]).then((changed) => {
    if (changed || fileNotice.peek() === "new") return;
    fileNotice.value = "lost";
    staleBuild.value = false; // so the next missing file asks again, and the notices that wait on it show
  });
  // an answer that comes after the limit still counts
  void check.then((changed) => {
    if (!changed) return;
    fileNotice.value = "new";
    staleBuild.value = true;
  });
});

export function NewVersion() {
  const which = fileNotice.value;
  if (!which) return null;
  const lost = which === "lost";
  return <div class="demand-stopped-note new-version-note" role={lost ? "status" : "alert"}>
    <div class="dsn-row">
      <span>{t(lost ? "newVersion.lost" : "newVersion.note")}</span>
      {lost
        ? <button class="btn icon" aria-label={t("modal.close")} onClick={() => { fileNotice.value = null; }}><Icon.cross /></button>
        : <button class="btn" onClick={() => reloadIntoGame(undefined, true)}>{t("newVersion.reload")}</button>}
    </div>
  </div>;
}
