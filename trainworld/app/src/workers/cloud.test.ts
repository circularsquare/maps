// docs/ui-windows.md "Card actions"
import { setLanguage, t } from "../i18n";
import { whySentence, whyText, WHY_OFFLINE, WHY_TOO_BIG, WHY_UNREACHABLE } from "./cloud";

const limit = whyText(WHY_TOO_BIG);
if (!limit.includes("6 MB") || whySentence(WHY_TOO_BIG) !== limit)
  throw new Error("The card and the two hovers must show the same account limit");

await setLanguage("de");
if (whySentence(WHY_UNREACHABLE) !== t("cloud.unreachable") + "." || whySentence(WHY_UNREACHABLE).includes(WHY_UNREACHABLE))
  throw new Error("Translate the stored reason before inserting it into a hover");

await setLanguage("ja");
if (whySentence(WHY_OFFLINE) !== t("cloud.offline"))
  throw new Error("Keep the translated sentence ending");
