import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, cameraRoleLabel, eventStatusLabel, eventTypeLabel, type CameraRole, type EventStatus, type EventType } from '@/api/client'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Card, ErrorState, Loading, PageHeader } from '@/components/ui'

interface Dash {
  now: string
  sessions_today: number
  open_sessions: number
  ambiguous_today: number
  unreviewed_events: number
  events_today: Partial<Record<EventType, number>>
  sessions_by_hour: number[]
  cameras: { id: string; name: string; role: CameraRole; enabled: boolean; analysing: boolean; fps: number | null; persons: number | null; problems: EventType[] }[]
  recent_events: { id: number; type: EventType; at: string; camera_id: string | null; session_id: number | null; status: EventStatus }[]
  system: {
    gpu: { temp_c: number | null; util_pct: number | null; mem_used_mb: number | null; mem_total_mb: number | null; power_w: number | null; name: string }[]
    disk: { total_gb: number; free_gb: number; free_ratio: number }
    warnings: string[]
  }
}

function Stat({ label, value, to, tone }: { label: string; value: number; to: string; tone?: 'amber' }) {
  return (
    <Link to={to}>
      <Card className="p-4 transition hover:border-zinc-400">
        <div className="text-xs text-zinc-500">{label}</div>
        <div className={`mt-1 text-3xl font-semibold tabular-nums ${tone === 'amber' && value > 0 ? 'text-amber-600' : ''}`}>{value}</div>
      </Card>
    </Link>
  )
}

/** Bugungi sessiyalar soat bo'yicha: bitta qator, bitta rang, ustiga borilganda qiymat. */
function HourChart({ data, nowHour }: { data: number[]; nowHour: number }) {
  const max = Math.max(1, ...data)
  return (
    <div>
      <div className="flex h-36 items-end gap-0.5 border-b border-zinc-200 dark:border-zinc-700" role="img"
        aria-label={`Bugungi sessiyalar soat bo'yicha, jami ${data.reduce((a, b) => a + b, 0)}`}>
        {data.map((v, h) => (
          <div key={h} className="group relative flex h-full flex-1 items-end" title={`${String(h).padStart(2, '0')}:00 — ${v} ta sessiya`}>
            <div className={`w-full rounded-t ${h > nowHour ? 'bg-transparent' : 'bg-sky-600 dark:bg-sky-500'}`}
              style={{ height: v ? `${(v / max) * 100}%` : 0 }} />
            <div className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 hidden -translate-x-1/2 whitespace-nowrap rounded bg-zinc-900 px-2 py-1 text-xs text-white group-hover:block dark:bg-zinc-100 dark:text-zinc-900">
              {String(h).padStart(2, '0')}:00 · {v}
            </div>
          </div>
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-zinc-500">
        {[0, 6, 12, 18, 23].map((h) => <span key={h}>{String(h).padStart(2, '0')}:00</span>)}
      </div>
    </div>
  )
}

export default function Dashboard() {
  const q = useQuery({ queryKey: ['dashboard'], queryFn: () => api<Dash>('/api/dashboard'), refetchInterval: 15000 })
  if (q.isPending) return <Loading />
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  const d = q.data
  const events = Object.entries(d.events_today).filter(([t]) => t !== 'session_open' && t !== 'session_close') as [EventType, number][]
  return (
    <>
      <PageHeader title="Boshqaruv paneli" description={`Bugun, ${new Date(d.now).toLocaleDateString('uz-UZ')}`} />
      {d.system.warnings.map((w) => <Alert key={w} tone="red">{w}</Alert>)}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Ochiq sessiyalar" value={d.open_sessions} to="/sessions?status=open" />
        <Stat label="Bugungi sessiyalar" value={d.sessions_today} to="/sessions" />
        <Stat label="Noaniq sessiyalar (bugun)" value={d.ambiguous_today} to="/sessions?ambiguous=true" tone="amber" />
        <Stat label="Belgilanmagan hodisalar (7 kun)" value={d.unreviewed_events} to="/events?reviewed=false" tone="amber" />
      </div>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card className="p-5 lg:col-span-2">
          <h2 className="mb-3 text-sm font-semibold">Bugungi sessiyalar, soat bo'yicha</h2>
          <HourChart data={d.sessions_by_hour} nowHour={new Date(d.now).getHours()} />
        </Card>
        <Card className="p-5">
          <h2 className="mb-3 text-sm font-semibold">Kameralar</h2>
          <ul className="space-y-2 text-sm">
            {d.cameras.map((c) => (
              <li key={c.id} className="flex items-start justify-between gap-2">
                <Link className="hover:underline" to={`/live/${c.id}`}>{c.name} <span className="text-zinc-500">({cameraRoleLabel[c.role]})</span></Link>
                <span className="flex flex-wrap justify-end gap-1">
                  {!c.enabled ? <Badge>O'chiq</Badge> : c.analysing ? <Badge tone="green">{c.fps?.toFixed(0)} kadr/s</Badge> : <Badge tone="red">Tahlil yo'q</Badge>}
                  {c.problems.map((p) => <Badge key={p} tone="red">{eventTypeLabel[p]}</Badge>)}
                </span>
              </li>
            ))}
          </ul>
          <h2 className="mt-4 mb-2 text-sm font-semibold">Server</h2>
          <ul className="space-y-1 text-sm text-zinc-600 dark:text-zinc-400">
            {d.system.gpu.map((g) => (
              <li key={g.name}>
                {g.name}: {g.temp_c?.toFixed(0)}°C, yuklama {g.util_pct?.toFixed(0)}%, xotira {((g.mem_used_mb ?? 0) / 1024).toFixed(1)}/{((g.mem_total_mb ?? 0) / 1024).toFixed(0)} GB, {g.power_w?.toFixed(0)} W
              </li>
            ))}
            {d.system.gpu.length === 0 && <li>GPU ma'lumoti yo'q (tahlil jarayoni ishlamayapti)</li>}
            <li>Disk: {d.system.disk.free_gb} GB bo'sh / {d.system.disk.total_gb} GB ({Math.round(d.system.disk.free_ratio * 100)}%)</li>
          </ul>
        </Card>
      </div>
      <div className="mt-4 grid flex-1 gap-4 lg:grid-cols-3">
        <Card className="p-5">
          <h2 className="mb-3 text-sm font-semibold">Bugungi hodisalar</h2>
          {events.length === 0 ? <p className="text-sm text-zinc-500">Hodisa yo'q.</p> : (
            <table className="w-full text-sm">
              <tbody>
                {events.sort((a, b) => b[1] - a[1]).map(([t, n]) => (
                  <tr key={t} className="border-b border-zinc-100 last:border-0 dark:border-zinc-800">
                    <td className="py-1.5"><Link className="hover:underline" to={`/events?type=${t}`}>{eventTypeLabel[t]}</Link></td>
                    <td className="py-1.5 text-right tabular-nums">{n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
        <Card className="p-5 lg:col-span-2">
          <h2 className="mb-3 text-sm font-semibold">Oxirgi hodisalar</h2>
          {d.recent_events.length === 0 ? <p className="text-sm text-zinc-500">Hodisa yo'q.</p> : (
            <ul className="divide-y divide-zinc-100 text-sm dark:divide-zinc-800">
              {d.recent_events.map((e) => (
                <li key={e.id} className="flex items-center justify-between py-1.5">
                  <Link className="hover:underline" to={`/events/${e.id}`}>{eventTypeLabel[e.type]}{e.camera_id ? ` · ${e.camera_id}` : ''}</Link>
                  <span className="flex items-center gap-2 text-zinc-500">{eventStatusLabel[e.status]} · {fmtDate(e.at)}</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </>
  )
}
