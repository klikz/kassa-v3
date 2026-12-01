import { useQuery } from '@tanstack/react-query'
import { api, type Page } from '@/api/client'
import { dayParam, useUrlFilters } from '@/hooks/filters'
import { fmtDate } from '@/lib/utils'
import { Pager } from '@/components/Pager'
import { Card, Empty, ErrorState, Input, Loading, PageHeader, Select } from '@/components/ui'

interface AuditRow { id: number; at: string; username: string; action: string; entity: string; entity_id: string | null; details: Record<string, unknown> | null; ip: string | null }
const LIMIT = 50
const KEYS = ['username', 'action', 'q', 'from', 'to'] as const

export default function Audit() {
  const f = useUrlFilters(KEYS)
  const q = f.query()
  if (q.get('from')) q.set('from', dayParam(f.values.from))
  if (q.get('to')) q.set('to', dayParam(f.values.to, true))
  q.set('limit', String(LIMIT))
  const list = useQuery({ queryKey: ['audit', q.toString()], queryFn: () => api<Page<AuditRow> & { actions: string[] }>(`/api/audit?${q}`) })
  return (
    <>
      <PageHeader title="Amallar jurnali" description="Kim, qachon, nimani o'zgartirdi. Har bir o'zgartiruvchi amal shu yerga yoziladi." />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Input className="w-40" placeholder="Foydalanuvchi" defaultValue={f.values.username} onChange={(e) => f.set('username', e.target.value.trim())} />
        <Select className="w-56" value={f.values.action} onChange={(e) => f.set('action', e.target.value)}>
          <option value="">Barcha amallar</option>
          {list.data?.actions.map((a) => <option key={a} value={a}>{a}</option>)}
        </Select>
        <Input className="w-44" placeholder="Obyekt yoki ID" defaultValue={f.values.q} onChange={(e) => f.set('q', e.target.value.trim())} />
        <Input type="date" className="w-40" aria-label="Boshlanish sanasi" value={f.values.from} onChange={(e) => f.set('from', e.target.value)} />
        <span className="text-zinc-400">—</span>
        <Input type="date" className="w-40" aria-label="Tugash sanasi" value={f.values.to} onChange={(e) => f.set('to', e.target.value)} />
      </div>
      <Card className="flex flex-1 flex-col overflow-x-auto">
        {list.isPending ? <Loading /> : list.isError ? <ErrorState error={list.error} onRetry={() => list.refetch()} /> : list.data.items.length === 0 ? <Empty title="Yozuv yo'q" /> : (
          <>
            <table className="w-full text-sm">
              <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
                <tr>
                  <th className="px-4 py-2 font-medium">Vaqt</th>
                  <th className="px-4 py-2 font-medium">Kim</th>
                  <th className="px-4 py-2 font-medium">Amal</th>
                  <th className="px-4 py-2 font-medium">Obyekt</th>
                  <th className="px-4 py-2 font-medium">Tafsilot</th>
                </tr>
              </thead>
              <tbody>
                {list.data.items.map((a) => (
                  <tr key={a.id} className="border-b border-zinc-100 align-top last:border-0 dark:border-zinc-800">
                    <td className="whitespace-nowrap px-4 py-2 text-zinc-500">{fmtDate(a.at)}</td>
                    <td className="px-4 py-2">{a.username || '—'}{a.ip && <div className="text-xs text-zinc-500">{a.ip}</div>}</td>
                    <td className="px-4 py-2 font-mono text-xs">{a.action}</td>
                    <td className="px-4 py-2">{a.entity}{a.entity_id ? ` #${a.entity_id}` : ''}</td>
                    <td className="max-w-md px-4 py-2">
                      {a.details && <code className="block break-all text-xs text-zinc-600 dark:text-zinc-400">{JSON.stringify(a.details)}</code>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Pager total={list.data.total} offset={f.offset} limit={LIMIT} onChange={(o) => f.set('offset', o ? String(o) : '')} />
          </>
        )}
      </Card>
    </>
  )
}
