// docs/architecture.md "Real networks"
import { letterOf } from "./lineLetter";
import cases from "./line-letter.tsv?raw";

for (const row of cases.trimEnd().split(/\r?\n/)) {
  const [name, expected] = row.split("\t");
  const actual = letterOf(name);
  if (actual !== expected) throw new Error(`${name} gave ${actual}, expected ${expected}`);
}
