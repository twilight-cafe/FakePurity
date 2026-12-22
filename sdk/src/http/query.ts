export type QueryPrimitive = string | number | boolean;
export type QueryValue = QueryPrimitive | null | undefined | readonly QueryPrimitive[];

export function buildQuery(params: Record<string, QueryValue>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null) continue;
    if (Array.isArray(value)) {
      for (const item of value) search.append(key, String(item));
      continue;
    }
    if (typeof value === 'boolean') {
      search.append(key, value ? '1' : '0');
      continue;
    }
    search.append(key, String(value));
  }
  const encoded = search.toString();
  return encoded.length === 0 ? '' : `?${encoded}`;
}
