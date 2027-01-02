import { useRef, useState } from "preact/hooks";
import { MAX_NAME, MAX_PAGE_KB, ModError, oneLine, readPage, stopLoops } from "../game/modPage";
import { can, install, mods, setMod, showMods, writeFailed, type Mod } from "../game/mods";
import { ask } from "../game/ui";
import { t } from "../i18n";
import { ModIssue } from "./ModPanels";
import { SettingsSection } from "./SettingsSection";
import { Check, Icon } from "./widgets";

function Bin({ name, remove }: { name: string; remove: () => void }) {
  const label = t("mods.remove", { name });
  return <button class="btn icon mini" aria-label={label} data-tip={label} onClick={remove}><Icon.bin /></button>;
}

function Row({ mod }: { mod: Mod }) {
  const { name, on } = mod;
  const remove = () => {
    ask.value = { text: t("mods.removeAsk", { name }), yes: t("newGame.removeMod"), no: t("toolNotes.cancel"), run: () => setMod(mod, "remove") };
  };
  return <div class="mod-row">
    <Check checked={on} onChange={value => setMod(mod, value)}><bdi>{name}</bdi></Check>
    <Bin name={name} remove={remove} />
    <div class="muted small">
      {t("mods.reads")}
      {can(mod.page).length > 0 && <div>{t("mods.renames")}</div>}
    </div>
    {!on && mods.value.starting[mod.id] && <ModIssue name={name} text={t("mods.died")} />}
  </div>;
}

export function ModsSection() {
  const picker = useRef<HTMLInputElement>(null);
  const [errors, setErrors] = useState<{ name: string; text: string }[]>([]);
  const dismiss = (name: string) => setErrors(rows => rows.filter(row => row.name !== name));
  const reject = (name: string, text: string) => {
    dismiss(name);
    setErrors(rows => [...rows, { name, text }]);
  };
  const [busy, setBusy] = useState(false);
  if (!showMods) return null;
  const open = async (input: HTMLInputElement) => {
    const file = input.files?.[0];
    if (!file || busy) return;
    input.value = "";
    setBusy(true);
    writeFailed.value = "";
    let name = oneLine(file.name, MAX_NAME);
    try {
      const result = file.size > MAX_PAGE_KB * 1024 ? "size" : readPage(await file.text());
      if (typeof result === "string") {
        reject(name, result === "size" ? t("newGame.modSize", { size: MAX_PAGE_KB + " KB" }) : t("mods.none"));
        return;
      }
      name = result.name || name;
      await stopLoops(result.page);
      dismiss(name);
      const item = { name, page: result.page };
      if (install(item)) {
        ask.value = { text: t("mods.replaceAsk", { name }), yes: t("mods.replaceYes"), no: t("toolNotes.cancel"), run: () => { install(item, true); } };
      }
    } catch (e) {
      reject(name, e instanceof ModError ? t("mods.syntax", { line: String(e.line), error: e.message }) : t("newGame.modRead"));
    } finally { setBusy(false); }
  };
  return <SettingsSection title="mods.title">
    <div>
      <input hidden type="file" accept=".html,.htm,.txt" ref={picker} onChange={e => void open(e.currentTarget)} />
      <button class="btn text" disabled={busy} onClick={() => picker.current?.click()}><Icon.puzzle />{t("mods.open")}</button>
      {writeFailed.value && <ModIssue name={writeFailed.value} text={t("mods.full")} />}
    </div>
    {mods.value.list.map(mod => <Row key={mod.id} mod={mod} />)}
    {errors.map(error => <div class="mod-row mod-rejected" key={error.name}>
      <ModIssue {...error} />
      <Bin name={error.name} remove={() => dismiss(error.name)} />
    </div>)}
  </SettingsSection>;
}
