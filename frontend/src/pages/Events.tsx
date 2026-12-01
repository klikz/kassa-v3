import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, eventStatusLabel, eventTypeLabel, type EventRow, type EventType, type Page } from '@/api/client'
import { dayParam, useUrlFilters } from '@/hooks/filters'
import { fmtDate } from '@/lib/utils'
import { Pager } from '@/components/Pager'
import { Badge, Card, Empty, ErrorState, Input, Loading, PageHeader, Select } from '@/components/ui'

const LIMIT = 50
const KEYS = ['type', 'status', 'reviewed', 'session_id', 'person_id', 'camera_id', 'from', 'to'] as const

export function StatusBadge({ e }: { e: Pick<EventRow, 'status' | 'review'> }) {
  const tone = e.status === 'rejected' ? 'red' : e.status === 'pending' ? 'amber' : e.status === 'changed' ? 'blue' : 'green'
  return <Badge tone={tone}>{eventStatusLabel[e.status]}</Badge>
}

export default function Events() {
  const f = useUrlFilters(KEYS)
  const q = f.query()
  if (q.get('from')) q.set('from', dayParam(f.values.from))
  if (q.get('to')) q.set('to', dayParam(f.values.to, true))
  q.set('limit', String(LIMIT))
  const list = useQuery({ queryKey: ['events', q.toString()], queryFn: () => api<Page<EventRow>>(`/api/events?${q}`), refetchInterval: 10000 })
  return (
    <>
      <PageHeader title="Hodisalar" description="Stoldan olish, qo'l kontakti, ishdan tashqari vaqt va boshqalar. Har birini to'g'ri yoki noto'g'ri deb belgilang: aniqlik hisoboti shundan." />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Select className="w-52" value={f.values.type} onChange={(e) => f.set('type', e.target.value)}>
          <option value="">Barcha turlar</option>
          {(Object.keys(eventTypeLabel) as EventType[]).map((t) => <option key={t} value={t}>{eventTypeLabel[t]}</option>)}
        </Select>
        <Select className="w-40" value={f.values.status} onChange={(e) => f.set('status', e.target.value)}>
          <option value="">Barcha holatlar</option>
          {Object.entries(eventStatusLabel).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </Select>
        <Select className="w-44" value={f.values.reviewed} onChange={(e) => f.set('reviewed', e.target.value)}>
          <option value="">Belgilangan va belgilanmagan</option>
          <option value="false">Belgilanmagan</option>
          <option value="true">Belgilangan</option>
        </Select>
        <Input type="date" className="w-40" aria-label="Boshlanish sanasi" value={f.values.from} onChange={(e) => f.set('from', e.target.value)} />
        <span className="text-zinc-400">—</span>
        <Input type="date" className="w-40" aria-label="Tugash sanasi" value={f.values.to} onChange={(e) => f.set('to', e.target.value)} />
        {f.values.session_id && <Badge tone="blue">S{f.values.session_id} <button className="ml-1" onClick={() => f.set('session_id', '')}>×</button></Badge>}
        {f.values.camera_id && <Badge tone="blue">{f.values.camera_id} <button className="ml-1" onClick={() => f.set('camera_id', '')}>×</button></Badge>}
      </div>
      <Card className="flex flex-1 flex-col overflow-x-auto">
        {list.isPending ? <Loading /> : list.isError ? <ErrorState error={list.error} onRetry={() => list.refetch()} /> : list.data.items.length === 0 ? (
          <Empty title="Hodisa yo'q" />
        ) : (
          <>
            <table className="w-full text-sm">
              <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
                <tr>
                  <th className="px-4 py-2 font-medium">Vaqt</th>
                  <th className="px-4 py-2 font-medium">Hodisa</th>
                  <th className="px-4 py-2 font-medium">Kim</th>
                  <th className="px-4 py-2 font-medium">Sessiya</th>
                  <th className="px-4 py-2 font-medium">Kamera</th>
                  <th className="px-4 py-2 font-medium">Ishonch</th>
                  <th className="px-4 py-2 font-medium">Holat</th>
                  <th className="px-4 py-2 font-medium">Belgi</th>
                </tr>
              </thead>
              <tbody>
                {list.data.items.map((e) => (
                  <tr key={e.id} className="border-b border-zinc-100 last:border-0 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-800/50">
                    <td className="px-4 py-2 text-zinc-500">{fmtDate(e.at)}</td>
                    <td className="px-4 py-2"><Link className="font-medium hover:underline" to={`/events/${e.id}`}>{eventTypeLabel[e.type]}</Link>{e.silent && <span className="ml-1 text-xs text-zinc-500">(ovozsiz)</span>}</td>
                    <td className="px-4 py-2">{e.person_name ?? <span className="text-zinc-500">—</span>}</td>
                    <td className="px-4 py-2">{e.session_id ? <Link className="hover:underline" to={`/sessions/${e.session_id}`}>S{e.session_id}</Link> : '—'}</td>
                    <td className="px-4 py-2 text-zinc-500">{e.camera_id ?? '—'}</td>
                    <td className="px-4 py-2">{e.confidence ? `${Math.round(e.confidence * 100)}%` : '—'}</td>
                    <td className="px-4 py-2"><StatusBadge e={e} /></td>
                    <td className="px-4 py-2">{e.review ? (e.review.correct ? <Badge tone="green">To'g'ri</Badge> : <Badge tone="red">Noto'g'ri</Badge>) : <span className="text-zinc-400">—</span>}</td>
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
