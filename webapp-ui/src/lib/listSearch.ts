/** Local display filter only; does not change records or research eligibility. */
export function matchesListSearch(values: (string | undefined | null)[], query: string): boolean {
  const term = query.trim().toLocaleLowerCase()
  return !term || values.some(value => (value || '').toLocaleLowerCase().includes(term))
}
