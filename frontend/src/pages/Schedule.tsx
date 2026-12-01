import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Plus, Save, Trash2 } from 'lucide-react'
import { api } from '@/api/client'
import { Alert, Badge, Button, Card, ErrorState, Input, Label, Loading, PageHeader } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'

interface IntervalIO { weekday: number; start: string; end: string }
interface Holiday { id: number; day: string; name: string; is_workday: boolean; start: string | null; end: string | null }
interface ScheduleOut { weekly: IntervalIO[]; holidays: Holiday[]; now_is_work_time: boolean }

const DAYS = ['Dushanba', 'Seshanba', 'Chorshanba', 'Payshanba', 'Juma', 'Shanba', 'Yakshanba']
const hm = (t: string | null) => (t ? t.slice(0, 5) : '')

export default function Schedule() {
  const q = useQuery({ queryKey: ['schedule'], queryFn: () => api<ScheduleOut>('/api/schedule') })
  if (q.isPending) return <Loading />
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  return <Editor key={JSON.stringify(q.data.weekly)} data={q.data} />
}

function Editor({ data }: { data: ScheduleOut }) {
  const qc = useQueryClient()
  const isAdmin = useIsAdmin()
  const [weekly, setWeekly] = useState<IntervalIO[]>(data.weekly.map((i) => ({ ...i, start: hm(i.start), end: hm(i.end) })))
  const [dirty, setDirty] = useState(false)
  const [hol, setHol] = useState({ day: '', name: '', is_workday: false, start: '', end: '' })
  const set = (fn: (w: IntervalIO[]) => IntervalIO[]) => { setWeekly(fn); setDirty(true) }

  const save = useMutation({
    mutationFn: () => api<ScheduleOut>('/api/schedule/weekly', { method: 'PUT', json: weekly }),
    onSuccess: (d) => { qc.setQueryData(['schedule'], d); setDirty(false) },
  })
  const addHol = useMutation({
    mutationFn: () => api('/api/schedule/holidays', { json: { ...hol, start: hol.start || null, end: hol.end || null } }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['schedule'] }); setHol({ day: '', name: '', is_workday: false, start: '', end: '' }) },
  })
  const delHol = useMutation({
    mutationFn: (id: number) => api(`/api/schedule/holidays/${id}`, { method: 'DELETE' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['schedule'] }),
  })

  return (
    <>
      <PageHeader
        title="Ish jadvali"
        description="Jadvaldan tashqarida xonada odam aniqlansa yoziladi va xodim deb tanilmasa Telegramga ogohlantirish yuboriladi"
        actions={<Badge tone={data.now_is_work_time ? 'green' : 'amber'}>{data.now_is_work_time ? 'Hozir ish vaqti' : 'Hozir ishdan tashqari'}</Badge>}
      />
      <fieldset disabled={!isAdmin} className="contents">
        <div className="grid flex-1 gap-4 lg:grid-cols-2">
          <Card className="space-y-3 p-4">
            <div className="font-medium">Hafta kunlari</div>
            {DAYS.map((name, d) => {
              const rows = weekly.map((w, i) => ({ w, i })).filter(({ w }) => w.weekday === d)
              return (
                <div key={d} className="flex flex-wrap items-center gap-2 border-b border-zinc-100 pb-2 last:border-0 dark:border-zinc-800">
                  <div className="w-28 text-sm">{name}</div>
                  <div className="flex flex-1 flex-col gap-1">
                    {rows.length === 0 && <span className="text-xs text-zinc-500">Dam olish</span>}
                    {rows.map(({ w, i }) => (
                      <div key={i} className="flex items-center gap-1">
                        <Input type="time" className="h-8 w-28" value={w.start} onChange={(e) => set((ws) => ws.map((x, k) => (k === i ? { ...x, start: e.target.value } : x)))} />
                        <span>–</span>
                        <Input type="time" className="h-8 w-28" value={w.end} onChange={(e) => set((ws) => ws.map((x, k) => (k === i ? { ...x, end: e.target.value } : x)))} />
                        <Button variant="ghost" className="h-8 px-2" onClick={() => set((ws) => ws.filter((_, k) => k !== i))}><Trash2 className="size-4" /></Button>
                      </div>
                    ))}
                  </div>
                  <Button variant="ghost" className="h-8 px-2" title="Oraliq qo'shish" onClick={() => set((ws) => [...ws, { weekday: d, start: '09:00', end: '18:00' }])}><Plus className="size-4" /></Button>
                </div>
              )
            })}
            {save.isError && <Alert tone="red">{save.error.message}</Alert>}
            <Button onClick={() => save.mutate()} loading={save.isPending} disabled={!dirty}><Save className="size-4" /> Saqlash</Button>
          </Card>
          <Card className="space-y-3 p-4">
            <div className="font-medium">Bayramlar va ko'chirilgan ish kunlari</div>
            <div className="grid grid-cols-2 gap-2">
              <label className="block"><Label>Sana</Label><Input type="date" value={hol.day} onChange={(e) => setHol({ ...hol, day: e.target.value })} /></label>
              <label className="block"><Label>Nomi</Label><Input value={hol.name} onChange={(e) => setHol({ ...hol, name: e.target.value })} /></label>
              <label className="col-span-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={hol.is_workday} onChange={(e) => setHol({ ...hol, is_workday: e.target.checked })} /> Ish kuni (dam olish kuniga ko'chirilgan)</label>
              {hol.is_workday && (
                <>
                  <label className="block"><Label>Boshlanishi</Label><Input type="time" value={hol.start} onChange={(e) => setHol({ ...hol, start: e.target.value })} /></label>
                  <label className="block"><Label>Tugashi</Label><Input type="time" value={hol.end} onChange={(e) => setHol({ ...hol, end: e.target.value })} /></label>
                </>
              )}
            </div>
            {addHol.isError && <Alert tone="red">{addHol.error.message}</Alert>}
            <Button variant="secondary" disabled={!hol.day} loading={addHol.isPending} onClick={() => addHol.mutate()}><Plus className="size-4" /> Qo'shish</Button>
            <div className="divide-y divide-zinc-100 dark:divide-zinc-800">
              {data.holidays.length === 0 && <p className="py-2 text-sm text-zinc-500">Hali kiritilmagan</p>}
              {data.holidays.map((h) => (
                <div key={h.id} className="flex items-center justify-between py-2 text-sm">
                  <span>
                    {h.day} {h.name && <span className="text-zinc-500">· {h.name}</span>}{' '}
                    {h.is_workday ? <Badge tone="blue">ish kuni {hm(h.start)}–{hm(h.end)}</Badge> : <Badge tone="amber">dam olish</Badge>}
                  </span>
                  <Button variant="ghost" className="h-8 px-2" onClick={() => delHol.mutate(h.id)}><Trash2 className="size-4" /></Button>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </fieldset>
    </>
  )
}
