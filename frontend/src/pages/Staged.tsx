import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Download, Eye, Play, Scissors, Square, X } from 'lucide-react'
import { api } from '@/api/client'
import { LiveStream } from '@/components/LiveStream'
import { VideoReview } from '@/components/VideoReview'
import { useSearchParams } from 'react-router-dom'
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

interface Camera { id: string; name: string }
interface LiveState { now: number; cameras: Record<string, { status: { updated: number } | null }> }

// to'xtatilgandan keyin kliplar shu muddat ichida o'zi kesiladi; undan keyin kutilmaydi
const CLIP_WAIT_MS = 60_000
// `now` - so'rov vaqti: muddat o'tganda ham sahifa qayta chiziladi
const preparing = (t: Take, now: number) => t.valid && !t.clips && !!t.ended_at && now - new Date(t.ended_at).getTime() < CLIP_WAIT_MS

function Preview({ running, title, action }: { running?: Take; title?: string; action?: ReactNode }) {
  const cams = useQuery({ queryKey: ['live-cameras'], queryFn: () => api<Camera[]>('/api/live/cameras') })
  const live = useQuery({ queryKey: ['live-state'], queryFn: () => api<LiveState>('/api/live/state'), refetchInterval: 2000 })
  const offline = (id: string) => {
    if (!live.data) return false
    const st = live.data.cameras[id]?.status
    return !st || live.data.now - st.updated >= 10
  }
  return (
    <Card className={`mb-4 p-4 ${running ? 'border-red-500 ring-2 ring-red-500 dark:border-red-500' : ''}`}>
      <div className="mb-3 flex min-h-9 flex-wrap items-center justify-between gap-3">
        {running
          ? <div><Badge tone="red">● Yozilmoqda</Badge> <b className="ml-2">{title}</b> · <Elapsed since={running.started_at} /></div>
          : <div className="text-sm text-zinc-500">Jonli ko'rinish. Ssenariy yonidagi ▶ tugmasi yozuvni boshlaydi.</div>}
        {action}
      </div>
      {cams.isError && <Alert tone="red">{cams.error.message}</Alert>}
      <div className="grid gap-3 md:grid-cols-3">
        {cams.data?.map((c) => (
          <div key={c.id}>
            <div className="mb-1 flex items-center justify-between text-xs text-zinc-500">
              <span>{c.name}</span>
              {offline(c.id) && <Badge tone="red">Tahlil yo'q (preview uchun vision kerak)</Badge>}
            </div>
            <LiveStream camId={c.id} />
          </div>
        ))}
      </div>
    </Card>
  )
}

function Clips({ take, waiting }: { take: Take; waiting: boolean }) {
  if (!take.clips) {
    return <p className="text-sm text-zinc-500">{waiting ? 'Klip tayyorlanmoqda...' : "Klip yo'q. Qaychi tugmasi bilan qayta urinib ko'ring."}</p>
  }
  return (
    <div className="grid gap-3 md:grid-cols-3">
      {Object.entries(take.clips).map(([cam, file]) => {
        const url = `/api/staged/${take.id}/clip/${cam}`
        return (
          <div key={cam}>
            <div className="mb-1 flex items-center justify-between text-xs text-zinc-500">
              <span>{cam}</span>
              <a className="inline-flex items-center gap-1 text-sky-600 hover:underline" href={url} download={file}><Download className="size-3" /> asl klip</a>
            </div>
            <video controls muted playsInline preload="metadata" className="aspect-video w-full rounded-md bg-zinc-900" src={`${url}/preview`} />
          </div>
        )
      })}
    </div>
  )
}

export default function Staged() {
  const [params, setParams] = useSearchParams()
  const manual = params.get('tab') === 'manual'
  return (
    <>
      <PageHeader title="Sahnalashtirilgan yozuvlar" description={manual
        ? "Ssenariyni boshlang, harakat tugagach to'xtating: kameralar yozuvidan klip o'zi kesiladi va shu sahifada ko'rinadi. Maqsad har sinfga 200+ namuna."
        : "Stol va qo'l hodisalarining videolari o'zi yig'iladi. Videoni ko'rib bitta tugmani bosing: keyingisi ochiladi."} />
      <div className="mb-4 flex gap-1 border-b border-zinc-200 dark:border-zinc-800">
        {[['', 'Avtomatik videolar'], ['manual', "Qo'lda yozish"]].map(([k, l]) => (
          <button key={k} type="button" onClick={() => setParams(k ? { tab: k } : {}, { replace: true })}
            className={`-mb-px border-b-2 px-3 py-2 text-sm ${(manual ? 'manual' : '') === k ? 'border-zinc-900 font-medium dark:border-zinc-100' : 'border-transparent text-zinc-500'}`}>
            {l}
          </button>
        ))}
      </div>
      {manual ? <ManualTakes /> : <VideoReview />}
    </>
  )
}

function ManualTakes() {
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const sc = useQuery({ queryKey: ['staged', 'scenarios'], queryFn: () => api<Scenario[]>('/api/staged/scenarios') })
  const takes = useQuery({
    queryKey: ['staged', 'takes'], queryFn: () => api<Take[]>('/api/staged/takes?limit=30'),
    refetchInterval: (q) => (q.state.data?.some((t) => preparing(t, q.state.dataUpdatedAt)) ? 1500 : false),
  })
  const [note, setNote] = useState('')
  const [open, setOpen] = useState<number | null>(null)
  const refresh = () => qc.invalidateQueries({ queryKey: ['staged'] })
  const start = useMutation({ mutationFn: (scenario: string) => api<Take>('/api/staged/start', { json: { scenario, note } }), onSuccess: refresh })
  const stop = useMutation({ mutationFn: (id: number) => api<Take>(`/api/staged/${id}/stop`, { method: 'POST' }), onSuccess: (t) => { setOpen(t.id); return refresh() } })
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
      <Preview running={running} title={running && name[running.scenario]}
        action={running && isAdmin && <Button variant="danger" onClick={() => stop.mutate(running.id)} loading={stop.isPending}><Square className="size-4" /> To'xtatish</Button>} />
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
      <Card className="mt-4 flex-1 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
            <tr><th className="px-4 py-2">#</th><th className="px-4 py-2">Ssenariy</th><th className="px-4 py-2">Vaqt</th><th className="px-4 py-2">Davomiyligi</th><th className="px-4 py-2">Kliplar</th><th className="px-4 py-2" /></tr>
          </thead>
          <tbody>
            {takes.data.map((t) => (
              <Fragment key={t.id}>
                <tr className={`border-b border-zinc-100 last:border-0 dark:border-zinc-800 ${t.valid ? '' : 'opacity-50 line-through'}`}>
                  <td className="px-4 py-2">{t.id}</td>
                  <td className="px-4 py-2">{name[t.scenario] ?? t.scenario}{t.note && <div className="text-xs text-zinc-500">{t.note}</div>}</td>
                  <td className="px-4 py-2 text-zinc-500">{fmtDate(t.started_at)}</td>
                  <td className="px-4 py-2">{t.duration_s != null ? `${t.duration_s.toFixed(1)} s` : '—'}</td>
                  <td className="px-4 py-2">
                    {t.clips || preparing(t, takes.dataUpdatedAt)
                      ? <Button variant="secondary" onClick={() => setOpen(open === t.id ? null : t.id)} loading={preparing(t, takes.dataUpdatedAt)}><Eye className="size-4" /> {open === t.id ? 'Yopish' : "Ko'rish"}</Button>
                      : <span className="text-zinc-400">—</span>}
                  </td>
                  <td className="px-4 py-2">
                    {isAdmin && t.ended_at && t.valid && (
                      <span className="flex gap-1">
                        <Button variant="ghost" title="Klipni qayta kesish" onClick={() => { setOpen(t.id); exp.mutate(t.id) }} loading={exp.isPending && exp.variables === t.id}><Scissors className="size-4" /></Button>
                        <Button variant="ghost" title="Xato yozuv" onClick={() => invalid.mutate(t.id)}><X className="size-4" /></Button>
                      </span>
                    )}
                  </td>
                </tr>
                {open === t.id && (
                  <tr className="border-b border-zinc-100 dark:border-zinc-800">
                    <td colSpan={6} className="px-4 py-3"><Clips take={t} waiting={preparing(t, takes.dataUpdatedAt)} /></td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      </Card>
    </>
  )
}
