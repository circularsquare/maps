import type { Shade, Theme } from "./ui.ts";

export const UI_SCALE = { initial: 0.9, since: 3, min: 0.8, max: 1.2 };

// Keep this self-contained: Vite also puts the function in page-start.js before any module runs.
export function pageColours(saved: { theme?: string; shade?: string }) {
  const themes: Theme[] = ["pink", "blue", "green"];
  // Names used before 2026-10-09, so a remembered choice survives the rename.
  const old: Record<string, Theme> = { cream: "pink", sky: "blue", matcha: "green" };
  const name = saved.theme || "";
  const theme = themes.find((t) => t === (old[name] || name)) || "pink";
  const shade: Shade = saved.shade === "dark" ? "dark" : "light";
  return { themes, theme, shade };
}
