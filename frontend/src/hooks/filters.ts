import { useSearchParams } from 'react-router-dom'

/** Filtrlar URL'da: havola ulashganda shu ko'rinish ochiladi. */
export function useUrlFilters<K extends string>(keys: readonly K[]) {
  const [params, setParams] = useSearchParams()
  const values = Object.fromEntries(keys.map((k) => [k, params.get(k) ?? ''])) as Record<K, string>
  const set = (k: K | 'offset', v: string) => {
    const n = new URLSearchParams(params)
    if (v) n.set(k, v)
    else n.delete(k)
    if (k !== 'offset') n.delete('offset')
    setParams(n, { replace: true })
  }
  const offset = Number(params.get('offset') ?? 0) || 0
  const query = () => {
    const q = new URLSearchParams()
    for (const k of keys) if (values[k]) q.set(k, values[k])
    if (offset) q.set('offset', String(offset))
    return q
  }
  return { values, set, offset, query }
}

/** "2026-11-29" -> kun boshi; `end` bo'lsa keyingi kun boshi (oraliq oxiri kiritilgan kun bilan). */
export function dayParam(d: string, end = false) {
  if (!d) return ''
  const t = new Date(`${d}T00:00:00`)
  if (end) t.setDate(t.getDate() + 1)
  return t.toISOString()
}
