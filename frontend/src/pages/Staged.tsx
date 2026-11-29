import { useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Play, Scissors, Square, X } from 'lucide-react'
import { api } from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, ErrorState, Input, Loading, PageHeader } from '@/components/ui'

interface Scenario { id: string; name: string; group: string; label: string; hint: string; target: number; done: number }
interface Take { id: number; scenario: string; started_at: string; ended_at: string | null; duration_s: number | null; note: string; valid: boolean; clips: Record<string, string> | null }

function Elapsed({ since }: { since: string }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 250); return () => clearInterval(t) }, [])
  return <span className="tabular-nums">{((now - new Date(since).getTime()) / 1000).toFixed(1)} s</span>
}

export default function Staged() {
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const sc = useQuery({ queryKey: ['staged', 'scenarios'], queryFn: () => api<Scenario[]>('/api/staged/scenarios') })
  const takes = useQuery({ queryKey: ['staged', 'takes'], queryFn: () => api<Take[]>('/api/staged/takes?limit=30') })
  const [note, setNote] = useState('')
  const refresh = () => qc.invalidateQueries({ queryKey: ['staged'] })
  const start = useMutation({ mutationFn: (scenario: string) => api<Take>('/api/staged/start', { json: { scenario, note } }), onSuccess: refresh })
  const stop = useMutation({ mutationFn: (id: number) => api<Take>(`/api/staged/${id}/stop`, { method: 'POST' }), onSuccess: refresh })
  const invalid = useMutation({ mutationFn: (id: number) => api(`/api/staged/${id}`, { method: 'PATCH', json: { valid: false } }), onSuccess: refresh })
  const exp = useMutation({ mutationFn: (id: number) => api(`/api/staged/${id}/export`, { method: 'POST' }), onSuccess: refresh })
  if (sc.isPending || takes.isPending) return <Loading />
  if (sc.isError) return <ErrorState error={sc.error} onRetry={() => sc.refetch()} />
  if (takes.isError) return <ErrorState error={takes.error} onRetry={() => takes.refetch()} />
  const running = takes.data.find((t) => !t.ended_at)
  const name = Object.fromEntries(sc.data.map((s) => [s.id, s.name]))
  const groups = [...new Set(sc.data.map((s) => s.group))]
  const err = start.error ?? stop.error ?? exp.error
  return (
    <>
      <PageHeader title="Sahnalashtirilgan yozuvlar" description="Ssenariyni boshlang, harakat tugagach to'xtating: vaqt oralig'i belgilanadi va kameralar yozuvidan klip kesiladi. Maqsad har sinfga 200+ namuna." />
      {running && (
        <Card className="mb-4 flex flex-wrap items-center justify-between gap-3 border-red-300 p-4 dark:border-red-800">
          <div><Badge tone="red">Yozilmoqda</Badge> <b className="ml-2">{name[running.scenario]}</b> · <Elapsed since={running.started_at} /></div>
          {isAdmin && <Button onClick={() => stop.mutate(running.id)} loading={stop.isPending}><Square className="size-4" /> To'xtatish</Button>}
        </Card>
      )}
      {err && <Alert tone="red">{err.message}</Alert>}
      {isAdmin && (
        <div className="mb-3 max-w-md"><Input placeholder="Izoh (ixtiyoriy): kim ishtirok etdi, nima uzatildi..." value={note} onChange={(e) => setNote(e.target.value)} /></div>
      )}
      <div className="grid gap-4 lg:grid-cols-3">
        {groups.map((g) => (
          <Card key={g} className="p-4">
            <h2 className="mb-3 text-sm font-semibold capitalize">{g === "qo'l" ? "Qo'l harakatlari" : g === 'stol' ? 'Stol' : 'Sessiyalar'}</h2>
            <ul className="space-y-2">
              {sc.data.filter((s) => s.group === g).map((s) => (
                <li key={s.id} className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-sm font-medium">{s.name}</div>
                    <div className="truncate text-xs text-zinc-500" title={s.hint}>{s.hint}</div>
                    <div className="mt-1 h-1.5 w-full rounded bg-zinc-100 dark:bg-zinc-800">
                      <div className="h-1.5 rounded bg-sky-600" style={{ width: `${Math.min(100, (s.done / s.target) * 100)}%` }} />
                    </div>
                    <div className="text-[11px] text-zinc-500 tabular-nums">{s.done} / {s.target}</div>
                  </div>
                  {isAdmin && (
                    <Button variant="secondary" disabled={!!running} onClick={() => start.mutate(s.id)} title="Boshlash">
                      <Play className="size-4" />
                    </Button>
                  )}
                </li>
              ))}
            </ul>
          </Card>
        ))}
      </div>
      <Card className="mt-4 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
            <tr><th className="px-4 py-2">#</th><th className="px-4 py-2">Ssenariy</th><th className="px-4 py-2">Vaqt</th><th className="px-4 py-2">Davomiyligi</th><th className="px-4 py-2">Kliplar</th><th className="px-4 py-2" /></tr>
          </thead>
          <tbody>
            {takes.data.map((t) => (
              <tr key={t.id} className={`border-b border-zinc-100 last:border-0 dark:border-zinc-800 ${t.valid ? '' : 'opacity-50 line-through'}`}>
                <td className="px-4 py-2">{t.id}</td>
                <td className="px-4 py-2">{name[t.scenario] ?? t.scenario}{t.note && <div className="text-xs text-zinc-500">{t.note}</div>}</td>
                <td className="px-4 py-2 text-zinc-500">{fmtDate(t.started_at)}</td>
                <td className="px-4 py-2">{t.duration_s != null ? `${t.duration_s.toFixed(1)} s` : '—'}</td>
                <td className="px-4 py-2">
                  {t.clips ? Object.keys(t.clips).map((cam) => <a key={cam} className="mr-2 text-sky-600 hover:underline" href={`/api/staged/${t.id}/clip/${cam}`} target="_blank" rel="noreferrer">{cam}</a>) : <span className="text-zinc-400">—</span>}
                </td>
                <td className="px-4 py-2">
                  {isAdmin && t.ended_at && t.valid && (
                    <span className="flex gap-1">
                      <Button variant="ghost" title="Klip kesish" onClick={() => exp.mutate(t.id)} loading={exp.isPending && exp.variables === t.id}><Scissors className="size-4" /></Button>
                      <Button variant="ghost" title="Xato yozuv" onClick={() => invalid.mutate(t.id)}><X className="size-4" /></Button>
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </>
  )
}
