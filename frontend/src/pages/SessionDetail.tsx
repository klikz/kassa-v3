import { useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft } from 'lucide-react'
import {
  api, closeReasonLabel, eventNote, eventTypeLabel, fmtDuration, HAND_TYPES, LABEL_CODES, methodLabel, personPath, personRoleLabel,
  type EventRow, type SessionDetailT, type SessionVideoT,
} from '@/api/client'
import { SessionPhoto } from '@/components/SessionPhoto'
import { useIsAdmin } from '@/hooks/auth'
import { useCapture } from '@/hooks/capture'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Card, ErrorState, Loading, Modal, PageHeader } from '@/components/ui'

const btn = 'rounded border px-2 py-0.5 text-xs hover:bg-zinc-100 disabled:opacity-50 dark:hover:bg-zinc-800'
const clock = (at: string) => new Date(at).toLocaleTimeString('uz', { hour12: false })

function Labels({ e, sid }: { e: EventRow; sid: number }) {
  const qc = useQueryClient()
  const save = useMutation({
    mutationFn: (code: string) => api(`/api/events/${e.id}/label`, { json: { code } }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['session', String(sid)] }),
  })
  const chosen = e.status === 'rejected' ? null : e.type
  return (
    <div className="mt-1 flex flex-wrap items-center gap-1">
      {LABEL_CODES.map((l) => {
        const on = l.type ? chosen === l.type : e.status === 'rejected'
        return <button key={l.code} disabled={save.isPending} onClick={() => save.mutate(l.code)} className={`${btn} ${on ? 'border-emerald-500 bg-emerald-50 dark:bg-emerald-950' : ''}`}>{l.label}</button>
      })}
      {save.isError && <span className="text-xs text-red-600">{save.error.message}</span>}
    </div>
  )
}

function Missed({ sid, at }: { sid: number; at: () => string | null }) {
  const qc = useQueryClient()
  const add = useMutation({
    mutationFn: (code: string) => {
      const t = at()
      if (!t) throw new Error("Avval videoda kerakli joyga o'ting")
      return api(`/api/sessions/${sid}/missed`, { json: { at: t, code } })
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ['session', String(sid)] }),
  })
  return (
    <div>
      <div className="mb-1 text-xs text-zinc-500">Video shu joyida tizim topolmagan uchrashuv:</div>
      <div className="flex flex-wrap gap-1">
        {LABEL_CODES.filter((l) => l.type).map((l) => <button key={l.code} disabled={add.isPending} onClick={() => add.mutate(l.code)} className={btn}>{l.label}</button>)}
      </div>
      {add.isError && <div className="text-xs text-red-600">{add.error.message}</div>}
    </div>
  )
}

// Hodisa rasmlari: har kameradan (kassir va mijoz yuziga qaragan) bittadan; eski hodisalarda bitta rasm
const SIDES = [['cashier', 'Kassir kamerasi'], ['customer', 'Mijoz kamerasi']] as const
type Shot = { src: string; label: string }

function eventShots(e: EventRow): Shot[] {
  const images = (e.data?.images ?? {}) as Record<string, { camera?: string }>
  const shots = SIDES.filter(([side]) => images[side]).map(([side, label]) => ({
    src: `/api/events/${e.id}/image/${side}`, label: images[side].camera ? `${label} · ${images[side].camera}` : label,
  }))
  if (shots.length) return shots
  return e.has_image ? [{ src: `/api/events/${e.id}/image`, label: e.camera_id ?? '' }] : []
}

function EventPhotos({ s, videoOff }: { s: SessionDetailT; videoOff: boolean }) {
  const shots = s.events.map((e) => ({ e, shots: eventShots(e) })).filter((x) => x.shots.length > 0)
  const [open, setOpen] = useState<EventRow | null>(null)
  if (!videoOff && shots.length === 0) return null
  return (
    <Card className="p-5 lg:col-span-3">
      <h2 className="mb-1 font-semibold">Hodisa rasmlari</h2>
      {videoOff && <p className="mb-3 text-xs text-zinc-500">Sessiyalar videosini saqlash o'chirilgan (Sozlamalar): hodisalardan faqat rasm qoladi.</p>}
      {shots.length === 0 ? <p className="text-sm text-zinc-500">Bu sessiyada rasmli hodisa yo'q.</p> : (
        <div className="mt-2 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {shots.map(({ e, shots: pics }) => (
            <button key={e.id} type="button" onClick={() => setOpen(e)} className="text-left">
              <div className={`grid gap-1 ${pics.length > 1 ? 'grid-cols-2' : ''}`}>
                {pics.map((p) => (
                  <figure key={p.src}>
                    <img src={p.src} alt="" loading="lazy" className="aspect-video w-full rounded bg-zinc-100 object-cover dark:bg-zinc-800" />
                    <figcaption className="truncate text-[11px] text-zinc-500">{p.label}</figcaption>
                  </figure>
                ))}
              </div>
              <div className="mt-1 text-xs"><span className="text-zinc-500">{clock(e.at)}</span> {eventTypeLabel[e.type]}</div>
            </button>
          ))}
        </div>
      )}
      {open && (
        <Modal open onClose={() => setOpen(null)} title={`${eventTypeLabel[open.type]} · ${clock(open.at)}`}>
          <div className={`grid gap-3 ${eventShots(open).length > 1 ? 'md:grid-cols-2' : ''}`}>
            {eventShots(open).map((p) => (
              <figure key={p.src}>
                <img src={p.src} alt="" className="w-full rounded bg-zinc-100 object-contain dark:bg-zinc-800" />
                <figcaption className="mt-1 text-xs text-zinc-500">{p.label}</figcaption>
              </figure>
            ))}
          </div>
          <div className="mt-3 flex justify-end"><Link className="text-sm text-sky-600 hover:underline" to={`/events/${open.id}`}>Hodisani ochish</Link></div>
        </Modal>
      )}
    </Card>
  )
}

function VideoCard({ s }: { s: SessionDetailT }) {
  const cap = useCapture()
  const vq = useQuery({ queryKey: ['session-videos', s.id], queryFn: () => api<SessionVideoT[]>(`/api/sessions/${s.id}/videos`), refetchInterval: 15000 })
  const [sel, setSel] = useState<string | null>(null)
  const ref = useRef<HTMLVideoElement>(null)
  const isAdmin = useIsAdmin()
  const vids = vq.data ?? []
  const cur = vids.find((v) => v.name === sel) ?? vids[0]
  // video boshlangan vaqti ma'lum bo'lsa hodisaga o'tish mumkin; uzun sessiya bir necha faylga bo'linadi
  const t0 = cur?.start ? new Date(cur.start).getTime() : null
  const jump = (at: string) => {
    const t = new Date(at).getTime()
    const own = vids.filter((v) => v.camera_id === cur?.camera_id && v.start && new Date(v.start).getTime() <= t)
    const target = own.length ? own.reduce((a, b) => (new Date(a.start!).getTime() > new Date(b.start!).getTime() ? a : b)) : cur
    if (!target?.start) return
    const at0 = Math.max(0, (t - new Date(target.start).getTime()) / 1000 - 3)
    const go = () => {
      const v = ref.current
      if (!v) return
      v.currentTime = at0
      void v.play()
    }
    if (target.name === cur?.name) go()
    else { setSel(target.name); setTimeout(go, 300) }
  }
  const now = () => (t0 !== null && ref.current ? new Date(t0 + ref.current.currentTime * 1000).toISOString() : null)
  const rate = (r: number) => { if (ref.current) ref.current.playbackRate = r }
  // eski videosi bor sessiyada video ko'rinaveradi
  if (cap && !cap.session_video && !vq.isPending && vids.length === 0) return <EventPhotos s={s} videoOff />
  return (
    <>
    <Card className="p-5 lg:col-span-3">
      <h2 className="mb-3 font-semibold">Videolar</h2>
      {vq.isPending ? <p className="text-sm text-zinc-500">Yuklanmoqda…</p> : !cur ? (
        <p className="text-sm text-zinc-500">Bu sessiya uchun video hali tayyor emas (sessiya tugagach tayyorlanadi).</p>
      ) : (
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <video ref={ref} key={cur.name} src={`/api/sessions/${s.id}/videos/${cur.name}`} controls preload="metadata" className="aspect-video w-full rounded bg-black" />
            <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
              {[0.5, 1, 2, 4].map((r) => <button key={r} onClick={() => rate(r)} className="rounded border px-2 py-0.5 hover:bg-zinc-100 dark:hover:bg-zinc-800">{r}x</button>)}
              <span className="text-zinc-500">Tezlik</span>
            </div>
          </div>
          <div className="space-y-4 text-sm">
            <div>
              <div className="mb-1 text-xs text-zinc-500">Kamera</div>
              <div className="flex flex-wrap gap-1">
                {vids.map((v) => (
                  <button key={v.name} onClick={() => setSel(v.name)}
                    className={`rounded border px-2 py-1 ${v.name === cur.name ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900' : 'hover:bg-zinc-100 dark:hover:bg-zinc-800'}`}>
                    {v.camera_id}{vids.filter((x) => x.camera_id === v.camera_id).length > 1 ? ` (${v.part + 1})` : ''}
                  </button>
                ))}
              </div>
            </div>
            {t0 !== null && s.events.length > 0 && (
              <div>
                <div className="mb-1 text-xs text-zinc-500">Hodisaga o'tish</div>
                <div className="flex flex-col gap-1">
                  {s.events.map((e) => (
                    <button key={e.id} onClick={() => jump(e.at)} className="rounded border px-2 py-1 text-left hover:bg-zinc-100 dark:hover:bg-zinc-800">
                      <span className="text-zinc-500">{clock(e.at)}</span> {eventTypeLabel[e.type]}
                      {eventNote(e) && <span className="block text-xs text-zinc-500">{eventNote(e)}</span>}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {t0 !== null && isAdmin && s.ended_at && <Missed sid={s.id} at={now} />}
          </div>
        </div>
      )}
    </Card>
    <EventPhotos s={s} videoOff={false} />
    </>
  )
}

interface Item { at: string; kind: 'link' | 'event' | 'track'; node: React.ReactNode }

export default function SessionDetail() {
  const { id } = useParams()
  const isAdmin = useIsAdmin()
  const q = useQuery({ queryKey: ['session', id], queryFn: () => api<SessionDetailT>(`/api/sessions/${id}`), refetchInterval: 10000 })
  if (q.isPending) return <Loading />
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  const s = q.data
  const items: Item[] = [
    ...s.links.map((lk) => ({
      at: lk.at, kind: 'link' as const,
      node: (
        <div className={lk.superseded ? 'opacity-60' : ''}>
          <span className="flex flex-wrap items-center gap-1">
            {lk.methods.map((m) => <Badge key={m} tone={m === 'YUZ' ? 'green' : m === 'KIYIM' ? 'blue' : m === 'NOANIQ' ? 'amber' : 'zinc'}>{methodLabel[m] ?? m}</Badge>)}
            <span>{Math.round(lk.confidence * 100)}% ishonch bilan bog'landi</span>
            {lk.camera_id && <span className="text-zinc-500">({Object.keys(lk.evidence?.cameras ?? { [lk.camera_id]: 0 }).join(', ')})</span>}
            {lk.by_user && <span className="text-zinc-500">· {lk.by_user}</span>}
          </span>
          {lk.superseded && <div className="text-xs text-red-600">Bekor qilingan{lk.unlinked_reason ? `: ${lk.unlinked_reason}` : ''}</div>}
          {lk.candidates && lk.candidates.length > 1 && (
            <div className="text-xs text-zinc-500">
              Nomzodlar: {lk.candidates.map((c, i) => {
                const sid = c.session_id as number | null
                const parts = [c.app != null ? `kiyim ${Math.round(Number(c.app) * 100)}%` : '', c.loc != null ? `joy ${Math.round(Number(c.loc) * 100)}%` : ''].filter(Boolean).join(', ')
                return <span key={i}>{i > 0 && '; '}{sid ? <Link className="hover:underline" to={`/sessions/${sid}`}>S{sid}</Link> : '?'} {parts}</span>
              })}
            </div>
          )}
        </div>
      ),
    })),
    ...s.events.map((e) => ({
      at: e.at, kind: 'event' as const,
      node: (
        <div className={e.status === 'rejected' ? 'opacity-60' : ''}>
          <Link className="font-medium hover:underline" to={`/events/${e.id}`}>{eventTypeLabel[e.type]}</Link>
          <span className="ml-1 text-xs text-zinc-500">{eventNote(e) || e.camera_id}</span>
          {isAdmin && HAND_TYPES.includes(e.type) && <Labels e={e} sid={s.id} />}
        </div>
      ),
    })),
    ...s.tracks.map((t) => ({
      at: t.started_at, kind: 'track' as const,
      node: <span className="text-zinc-500">{t.camera_id} kamerasida ko'rindi (trek {t.local_id}){t.ended_at ? `, ${fmtDate(t.ended_at)} gacha` : ''}</span>,
    })),
  ].sort((a, b) => a.at.localeCompare(b.at))

  return (
    <>
      <Link to="/sessions" className="self-start mb-2 inline-flex items-center gap-1 text-sm text-zinc-500 hover:underline"><ArrowLeft className="size-4" /> Sessiyalar</Link>
      <PageHeader
        title={`Sessiya S${s.id}`}
        description={`${fmtDate(s.started_at)}${s.ended_at ? ` — ${fmtDate(s.ended_at)} (${fmtDuration(s.duration_s)})` : ' — davom etmoqda'}`}
      />
      {s.ambiguous && <Alert>Noaniq sessiya: kimligi yoki boshqa sessiya bilan bog'lanishi ishonchli emas. Nomzodlar vaqt chizig'ida.</Alert>}
      <div className="grid flex-1 gap-4 lg:grid-cols-3">
        <VideoCard s={s} />
        <Card className="p-5 lg:col-span-2">
          <h2 className="mb-3 font-semibold">Vaqt chizig'i</h2>
          <ol className="relative space-y-3 border-l border-zinc-200 pl-4 text-sm dark:border-zinc-800">
            {items.map((it, i) => (
              <li key={i}>
                <span className={`absolute -left-1.5 mt-1 size-3 rounded-full ${it.kind === 'event' ? 'bg-red-500' : it.kind === 'link' ? 'bg-sky-500' : 'bg-zinc-300'}`} />
                <div className="text-xs text-zinc-500">{fmtDate(it.at)}</div>
                {it.node}
              </li>
            ))}
            {s.ended_at && (
              <li>
                <span className="absolute -left-1.5 mt-1 size-3 rounded-full bg-zinc-500" />
                <div className="text-xs text-zinc-500">{fmtDate(s.ended_at)}</div>
                Sessiya yopildi: {closeReasonLabel[s.close_reason ?? ''] ?? s.close_reason}
              </li>
            )}
          </ol>
        </Card>
        <div className="space-y-4">
          <Card className="space-y-2 p-5 text-sm">
            <h2 className="font-semibold">Kim</h2>
            <SessionPhoto session={s} />
            {s.person_id && s.person_role ? (
              <div><Link className="font-medium hover:underline" to={personPath({ id: s.person_id, role: s.person_role })}>{s.person_name}</Link> <span className="text-zinc-500">({personRoleLabel[s.person_role]})</span></div>
            ) : <div className="text-zinc-500">Yuzi ko'rinmagan (yuzsiz sessiya)</div>}
            {s.till != null && <div>Kassa: <b>{s.till}-kassa</b></div>}
            {s.cashier_id && <div>Kassir: <Link className="hover:underline" to={`/staff/${s.cashier_id}`}>{s.cashier_name}</Link></div>}
            {s.entered_at && <div>Xonaga kirdi: {clock(s.entered_at)}{s.left_at ? `, chiqdi: ${clock(s.left_at)}` : ''}</div>}
            {s.split_from_id && <div>Bo'lingan: <Link className="hover:underline" to={`/sessions/${s.split_from_id}`}>S{s.split_from_id}</Link> dan</div>}
            {s.splits.length > 0 && <div>Undan ajralgan: {s.splits.map((x) => <Link key={x} className="mr-1 hover:underline" to={`/sessions/${x}`}>S{x}</Link>)}</div>}
          </Card>
          <Card className="p-5">
            <h2 className="mb-3 text-sm font-semibold">Kiyim namunalari</h2>
            {s.samples.length === 0 ? <p className="text-sm text-zinc-500">Namuna yo'q.</p> : (
              <div className="grid grid-cols-3 gap-2">
                {s.samples.map((x) => (
                  <figure key={x.id} className="text-xs text-zinc-500">
                    {x.has_image ? <img src={`/api/sessions/${s.id}/samples/${x.id}/image`} alt="" loading="lazy" className="aspect-[1/2] w-full rounded object-cover" /> : <div className="aspect-[1/2] rounded bg-zinc-200 dark:bg-zinc-800" />}
                    <figcaption>{x.camera_id} · {x.view || '—'}</figcaption>
                  </figure>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    </>
  )
}
