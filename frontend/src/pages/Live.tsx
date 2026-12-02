import { lazy, Suspense } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Maximize2 } from 'lucide-react'
import { api, cameraRoleLabel, eventTypeLabel, type CameraRole, type EventType, type Floorplan } from '@/api/client'

interface Camera { id: string; name: string; role: CameraRole; till: number | null }
import { LiveStream as Stream } from '@/components/LiveStream'
import { isDark, useWidth } from '@/hooks/ui'
import { Badge, Card, Empty, ErrorState, Loading, PageHeader } from '@/components/ui'

const PlanCanvas = lazy(() => import('@/components/PlanCanvas'))

interface LivePerson { name?: string; method?: string; conf?: number; person_id?: number }
interface LiveTrack {
  id: number
  box: number[]
  seen: boolean
  waiting?: boolean
  person?: LivePerson
  session?: { id: number | null; method: string; conf: number; ambiguous: boolean }
  floor?: { gid: number; x: number; y: number }
  app?: { upper: string; lower: string; n: number }
}
interface LiveCamera {
  status: { fps: number; lag_ms: number; persons: number; connected: boolean; updated: number } | null
  size: [number, number] | null
  ts: number | null
  tracks: LiveTrack[]
  problems: EventType[]
}
interface LiveState {
  now: number
  cameras: Record<string, LiveCamera>
  floor: { ts: number; tracks: { gid: number; x: number; y: number; person_id: number | null; cameras: Record<string, number> }[] } | null
}

// vision/live.py dagi ranglar bilan bir xil
const METHOD_TONE: Record<string, 'green' | 'blue' | 'zinc' | 'amber'> = {
  YUZ: 'green', KIYIM: 'blue', SESSIYA: 'blue', POL: 'blue', TANA: 'blue', KUZATUV: 'zinc', JOY: 'zinc', "QO'LDA": 'amber', NOANIQ: 'amber',
}
const METHOD_COLOR: Record<string, string> = {
  YUZ: '#28b450', KIYIM: '#1e8ce6', SESSIYA: '#3c96aa', POL: '#28aac8', TANA: '#5a78dc', KUZATUV: '#a1a1aa', JOY: '#dc78c8', "QO'LDA": '#e6c83c', NOANIQ: '#ffaa00',
}

function useLive() {
  return useQuery({
    queryKey: ['live-state'],
    queryFn: () => api<LiveState>('/api/live/state'),
    refetchInterval: 500,
    refetchIntervalInBackground: false,
  })
}

function online(c: LiveCamera | undefined, now: number) {
  return !!c?.status && now - c.status.updated < 10
}

export default function Live() {
  const { cameraId } = useParams()
  const cams = useQuery({ queryKey: ['live-cameras'], queryFn: () => api<Camera[]>('/api/live/cameras') })
  const live = useLive()
  if (cams.isPending) return <Loading />
  if (cams.isError) return <ErrorState error={cams.error} onRetry={() => cams.refetch()} />
  const enabled = cams.data
  if (cameraId) {
    const cam = enabled.find((c) => c.id === cameraId)
    if (!cam) return <Empty title="Kamera topilmadi" />
    return <Single cam={cam} state={live.data} />
  }
  return (
    <>
      <PageHeader title="Jonli kuzatuv" description="Ramka rangi tanish usulini bildiradi: yashil YUZ, ko'k KIYIM, kulrang KUZATUV, sariq NOANIQ. S12 — sessiya raqami." />
      {live.isError && <ErrorState error={live.error} onRetry={() => live.refetch()} />}
      <div className="grid flex-1 gap-4 xl:grid-cols-[minmax(0,1fr)_22rem]">
        {/* kameralar va chizma teng kataklarda */}
        <div className="grid auto-rows-fr gap-4 md:grid-cols-2">
          {enabled.map((c) => <CameraTile key={c.id} cam={c} state={live.data} />)}
          <PlanLive state={live.data} />
        </div>
        <People state={live.data} />
      </div>
    </>
  )
}

function CamStatus({ c, now }: { c: LiveCamera | undefined; now: number }) {
  if (!online(c, now)) return <Badge tone="red">Tahlil yo'q</Badge>
  const st = c!.status!
  return (
    <span className="flex flex-wrap items-center gap-1">
      {c!.problems?.map((p) => <Badge key={p} tone="red">{eventTypeLabel[p] ?? p}</Badge>)}
      <Badge tone={st.connected ? 'green' : 'red'}>{st.fps.toFixed(0)} kadr/s</Badge>
      <Badge>{st.persons} odam</Badge>
    </span>
  )
}

function CameraTile({ cam, state }: { cam: Camera; state?: LiveState }) {
  const c = state?.cameras[cam.id]
  return (
    <Card className="flex flex-col p-3">
      <div className="mb-2 flex items-center justify-between text-sm">
        <Link to={`/live/${cam.id}`} className="flex items-center gap-1 font-medium hover:underline">
          {cam.name} <span className="text-zinc-500">({cameraRoleLabel[cam.role]})</span> <Maximize2 className="size-3.5" />
        </Link>
        <CamStatus c={c} now={state?.now ?? 0} />
      </div>
      <Stream camId={cam.id} className="aspect-auto min-h-48 flex-1 basis-0" />
    </Card>
  )
}

function Single({ cam, state }: { cam: Camera; state?: LiveState }) {
  const c = state?.cameras[cam.id]
  return (
    <>
      <Link to="/live" className="self-start mb-2 inline-flex items-center gap-1 text-sm text-zinc-500 hover:underline"><ArrowLeft className="size-4" /> Barcha kameralar</Link>
      <PageHeader title={cam.name} description={cameraRoleLabel[cam.role]} actions={<CamStatus c={c} now={state?.now ?? 0} />} />
      <div className="grid flex-1 gap-4 xl:grid-cols-4">
        <Card className="p-3 xl:col-span-3"><Stream camId={cam.id} className="xl:aspect-auto xl:h-full xl:max-h-[calc(100svh-12rem)] xl:min-h-80" /></Card>
        <People state={state} only={cam.id} />
      </div>
    </>
  )
}

function Label({ t }: { t: LiveTrack }) {
  // YUZ foizi faqat shu trekning yuzi tanilganda; sessiyadan olingani SESSIYA
  const own = t.person?.method
  const method = own ?? (t.session?.method === 'YUZ' ? 'SESSIYA' : t.session?.method)
  const conf = t.person?.method ? t.person.conf : t.session?.conf
  return (
    <span className="flex flex-wrap items-center gap-1">
      {t.waiting && <Badge>Kutmoqda</Badge>}
      {method && <Badge tone={METHOD_TONE[method] ?? 'zinc'}>{method} {Math.round((conf ?? 0) * 100)}%</Badge>}
      {t.session?.id && <Link className="text-xs text-sky-600 hover:underline" to={`/sessions/${t.session.id}`}>S{t.session.id}{t.session.ambiguous ? '?' : ''}</Link>}
      {t.app && (
        <span className="flex gap-0.5" title="Ustki va pastki kiyim rangi">
          <i className="inline-block size-3 rounded-sm border border-zinc-300" style={{ background: t.app.upper }} />
          {t.app.lower && <i className="inline-block size-3 rounded-sm border border-zinc-300" style={{ background: t.app.lower }} />}
        </span>
      )}
    </span>
  )
}

function People({ state, only }: { state?: LiveState; only?: string }) {
  const rows = Object.entries(state?.cameras ?? {})
    .filter(([id, c]) => (!only || id === only) && online(c, state!.now))
    .flatMap(([id, c]) => c.tracks.map((t) => ({ cam: id, t })))
  return (
    <Card className={only ? 'h-fit p-4' : 'p-4'}>
      <h2 className="mb-2 text-sm font-semibold">Hozir ko'rinayotganlar ({rows.length})</h2>
      {rows.length === 0 ? (
        <p className="text-sm text-zinc-500">Hech kim yo'q.</p>
      ) : (
        <ul className="space-y-2 text-sm">
          {rows.map(({ cam, t }) => (
            <li key={`${cam}-${t.id}`} className="flex items-start justify-between gap-2">
              <div>
                <div className="font-medium">
                  {(t.person?.person_id ?? 0) > 0 ? <Link className="hover:underline" to={`/persons/${t.person!.person_id}`}>{t.person!.name}</Link> : `Noma'lum #${t.id}`}
                </div>
                {!only && <div className="text-xs text-zinc-500">{cam}</div>}
              </div>
              <Label t={t} />
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

function PlanLive({ state }: { state?: LiveState }) {
  const fp = useQuery({ queryKey: ['floorplan'], queryFn: () => api<Floorplan>('/api/floorplan') })
  const { ref, w } = useWidth<HTMLDivElement>()
  // chizma kamera katagi bo'yiga (16:9) sig'adi
  const room = fp.data?.data.room
  const planW = room ? Math.min(w, Math.floor((w * 9 * room.width) / (16 * room.height))) : w
  const fresh = state?.floor && state.now - state.floor.ts < 5 ? state.floor.tracks : []
  // umumiy trek -> sessiya va usul (kamera treklaridan)
  const info = new Map<number, LiveTrack>()
  for (const c of Object.values(state?.cameras ?? {})) for (const t of c.tracks) if (t.floor) info.set(t.floor.gid, t)
  const markers = fresh.map((g) => {
    const t = info.get(g.gid)
    const method = t?.person?.method ?? t?.session?.method ?? ''
    return { pt: [g.x, g.y] as [number, number], label: String(t?.session?.id ?? ''), color: METHOD_COLOR[method] ?? '#71717a' }
  })
  return (
    <Card className="flex flex-col p-3">
      <h2 className="mb-2 text-sm font-semibold">Xona chizmasi</h2>
      <div ref={ref} className="flex flex-1 items-center justify-center">
        {fp.data && w > 0 ? (
          <Suspense fallback={<Loading />}>
            <PlanCanvas data={fp.data.data} width={planW} markers={markers} dark={isDark()} />
          </Suspense>
        ) : (
          <Loading />
        )}
      </div>
      {!state?.floor && <p className="mt-2 text-xs text-zinc-500">Kameralar polga kalibrovka qilinmaguncha odamlar chizmada ko'rinmaydi.</p>}
    </Card>
  )
}
