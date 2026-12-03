import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, closeReasonLabel, fmtDuration, methodLabel, personPath, type Page, type SessionRow } from '@/api/client'
import { dayParam, useUrlFilters } from '@/hooks/filters'
import { fmtDate } from '@/lib/utils'
import { Pager } from '@/components/Pager'
import { SessionPhoto } from '@/components/SessionPhoto'
import { Badge, Card, Empty, ErrorState, Input, Loading, PageHeader, Select } from '@/components/ui'

const LIMIT = 50
const KEYS = ['status', 'till', 'ambiguous', 'faceless', 'from', 'to', 'person_id'] as const

export default function Sessions() {
  const f = useUrlFilters(KEYS)
  const q = f.query()
  if (q.get('from')) q.set('from', dayParam(f.values.from))
  if (q.get('to')) q.set('to', dayParam(f.values.to, true))
  q.set('limit', String(LIMIT))
  const list = useQuery({ queryKey: ['sessions', q.toString()], queryFn: () => api<Page<SessionRow>>(`/api/sessions?${q}`), refetchInterval: 10000 })
  return (
    <>
      <PageHeader title="Sessiyalar" description="Hodisali tashriflar: qachon boshlandi, kim deb tanildi, qaysi usul bilan bog'landi." />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Select className="w-40" value={f.values.status} onChange={(e) => f.set('status', e.target.value)}>
          <option value="">Hammasi</option>
          <option value="open">Ochiq</option>
          <option value="closed">Yopilgan</option>
        </Select>
        <Input className="w-28" inputMode="numeric" placeholder="Kassa №" aria-label="Kassa raqami" value={f.values.till} onChange={(e) => f.set('till', e.target.value.replace(/\D/g, ''))} />
        <Select className="w-44" value={f.values.ambiguous} onChange={(e) => f.set('ambiguous', e.target.value)}>
          <option value="">Noaniq ham, aniq ham</option>
          <option value="true">Faqat noaniq</option>
          <option value="false">Faqat aniq</option>
        </Select>
        <Select className="w-40" value={f.values.faceless} onChange={(e) => f.set('faceless', e.target.value)}>
          <option value="">Yuzli va yuzsiz</option>
          <option value="true">Yuzsiz</option>
          <option value="false">Yuz bo'yicha tanilgan</option>
        </Select>
        <Input type="date" className="w-40" aria-label="Boshlanish sanasi" value={f.values.from} onChange={(e) => f.set('from', e.target.value)} />
        <span className="text-zinc-400">—</span>
        <Input type="date" className="w-40" aria-label="Tugash sanasi" value={f.values.to} onChange={(e) => f.set('to', e.target.value)} />
        {f.values.person_id && <Badge tone="blue">Shaxs #{f.values.person_id} <button className="ml-1" onClick={() => f.set('person_id', '')}>×</button></Badge>}
      </div>
      <Card className="flex flex-1 flex-col overflow-x-auto">
        {list.isPending ? <Loading /> : list.isError ? <ErrorState error={list.error} onRetry={() => list.refetch()} /> : list.data.items.length === 0 ? (
          <Empty title="Sessiya yo'q">Sessiya odam kassada oldi-berdi qilganda, stolda hodisa bo'lganda yoki ish vaqtidan tashqari ko'ringanda ochiladi. Kameralar polga kalibrovka qilingan bo'lishi kerak.</Empty>
        ) : (
          <>
            <table className="w-full text-sm">
              <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
                <tr>
                  <th className="px-4 py-2 font-medium">#</th>
                  <th className="px-4 py-2 font-medium">Kim</th>
                  <th className="px-4 py-2 font-medium">Kassa</th>
                  <th className="px-4 py-2 font-medium">Boshlandi</th>
                  <th className="px-4 py-2 font-medium">Davomiyligi</th>
                  <th className="px-4 py-2 font-medium">Usullar</th>
                  <th className="px-4 py-2 font-medium">Hodisalar</th>
                  <th className="px-4 py-2 font-medium">Holat</th>
                </tr>
              </thead>
              <tbody>
                {list.data.items.map((s) => (
                  <tr key={s.id} className="border-b border-zinc-100 last:border-0 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-800/50">
                    <td className="px-4 py-2"><Link className="font-medium hover:underline" to={`/sessions/${s.id}`}>S{s.id}</Link></td>
                    <td className="px-4 py-2">
                      <div className="flex items-center gap-3">
                        <SessionPhoto session={s} />
                        {s.person_id && s.person_role ? <Link className="hover:underline" to={personPath({ id: s.person_id, role: s.person_role })}>{s.person_name}</Link> : <span className="text-zinc-500">Yuzsiz</span>}
                      </div>
                    </td>
                    <td className="px-4 py-2">{s.till != null ? `${s.till}-kassa` : '—'}{s.cashier_name && <span className="block text-xs text-zinc-500">{s.cashier_name}</span>}</td>
                    <td className="px-4 py-2 text-zinc-500">{fmtDate(s.started_at)}</td>
                    <td className="px-4 py-2">{s.ended_at ? fmtDuration(s.duration_s) : <Badge tone="green">Davom etmoqda</Badge>}</td>
                    <td className="px-4 py-2"><span className="flex flex-wrap gap-1">{s.methods.map((m) => <Badge key={m} tone={m === 'NOANIQ' ? 'amber' : 'zinc'}>{methodLabel[m] ?? m}</Badge>)}</span></td>
                    <td className="px-4 py-2">{s.event_count}</td>
                    <td className="px-4 py-2">
                      <span className="flex flex-wrap gap-1">
                        {s.ambiguous && <Badge tone="amber">Noaniq</Badge>}
                        {s.status === 'closed' && <span className="text-xs text-zinc-500">{closeReasonLabel[s.close_reason ?? ''] ?? s.close_reason}</span>}
                      </span>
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
