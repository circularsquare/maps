interface Row {
  place: number;
  country?: string;
  near?: [number, number][];
}

// The sim overwrites an unordered pair in registry order. Keep its last value,
// including pairs present on only one side. Both layouts must give the same corridor key.
export function oneNear(text: string, cities: readonly { id: string }[]) {
  const rows = JSON.parse(text) as Record<string, Row | undefined>;
  const later = new Map<number, Set<number>>();
  for (let i = cities.length - 1; i >= 0; --i) {
    const row = rows[cities[i].id];
    if (!row?.near) continue;
    row.near = row.near.filter(([other]) => !later.get(other)?.has(row.place));
    later.set(row.place, new Set(row.near.map(([other]) => other)));
  }
  return rows;
}
