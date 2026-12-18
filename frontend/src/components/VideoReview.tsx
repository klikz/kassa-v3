import { useCallback, useEffect, useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, eventTypeLabel, type EventType } from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { useCapture } from '@/hooks/capture'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, Empty, ErrorState, Loading, Select } from '@/components/ui'

type Group = 'hand' | 'desk'
interface Video {
  id: number; at: string; event_id: number | null; event_type: EventType; event_status: string
  group: Group; cameras: string[]; label: string | null; labeled_at: string | null; labeled_by: string | null
}
interface Page { items: Video[]; total: number; unlabeled: Record<Group, number>; counts: Record<Group, Record<string, number>> }

// tugmalar tartibi = klaviatura raqamlari
const BUTTONS: Record<Group, { id: string; name: string; key: string; tone: string }[]> = {
  hand: [
    { id: 'pul_berish', name: 'Pul berdi', key: '1', tone: 'bg-emerald-600 hover:bg-emerald-700 text-white' },
    { id: 'qol_berish', name: "So'rashdi", key: '2', tone: 'bg-sky-600 hover:bg-sky-700 text-white' },
    { id: 'boshqa_buyum', name: 'Boshqa narsa', key: '3', tone: 'bg-amber-500 hover:bg-amber-600 text-white' },
    { id: 'hodisa_emas', name: 'Hodisa emas', key: '4', tone: 'bg-zinc-600 hover:bg-zinc-700 text-white' },
    { id: 'yaroqsiz', name: 'Yaroqsiz', key: '0', tone: '' },
  ],
  desk: [
    { id: 'togri', name: "To'g'ri", key: '1', tone: 'bg-emerald-600 hover:bg-emerald-700 text-white' },
    { id: 'notogri', name: "Noto'g'ri", key: '2', tone: 'bg-red-600 hover:bg-red-700 text-white' },
    { id: 'yaroqsiz', name: 'Yaroqsiz', key: '0', tone: '' },
  ],
}
const GROUP_NAME: Record<Group, string> = { hand: "Qo'l hodisalari", desk: 'Stol hodisalari' }
const nameOf = (g: Group, id: string) => BUTTONS[g].find((b) => b.id === id)?.name ?? id
const src = (v: Video, cam: string) => `/api/labeling/videos/${v.id}/${cam}`

const TYPES: EventType[] = ['money_transfer', 'handshake', 'item_transfer', 'hand_contact', 'desk_take', 'desk_put', 'desk_pass', 'desk_cross']

function Retype({ v, onDone, disabled }: { v: Video; onDone: (v: Video) => void; disabled: boolean }) {
  const [type, setType] = useState<EventType>(v.event_type === 'money_transfer' ? 'handshake' : 'money_transfer')
  const m = useMutation({
    mutationFn: () => api<Video>(`/api/labeling/videos/${v.id}/type`, { method: 'PUT', json: { event_type: type } }),
    onSuccess: onDone,
  })
  if (!v.event_id) return null
  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-zinc-200 pt-3 text-sm dark:border-zinc-800">
      <span className="text-zinc-500">Hodisa turi noto'g'ri aniqlangan bo'lsa, haqiqiysi:</span>
      <Select className="w-56" aria-label="Haqiqiy hodisa turi" value={type} onChange={(e) => setType(e.target.value as EventType)}>
        {TYPES.filter((t) => t !== v.event_type).map((t) => <option key={t} value={t}>{eventTypeLabel[t]}</option>)}
      </Select>
      <Button variant="secondary" disabled={disabled} loading={m.isPending} onClick={() => m.mutate()}>Turini o'zgartirish</Button>
      {m.error && <span className="text-red-600">{m.error.message}</span>}
    </div>
  )
}

function Player({ v, onPick, busy, disabled, onRetype }: { v: Video; onPick: (l: string) => void; busy: boolean; disabled: boolean; onRetype: (v: Video) => void }) {
  return (
    <Card className="p-4">
      <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
        <b>{eventTypeLabel[v.event_type] ?? v.event_type}</b>
        <span className="text-zinc-500">{fmtDate(v.at)}</span>
        {v.event_status === 'rejected' && <Badge tone="amber">tizim rad etgan</Badge>}
        {v.event_id && <Link className="text-sky-600 hover:underline" to={`/events/${v.event_id}`}>hodisa #{v.event_id}</Link>}
        {v.label && <Badge tone="green">Belgi: {nameOf(v.group, v.label)}{v.labeled_by ? ` · ${v.labeled_by}` : ''}</Badge>}
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        {v.cameras.map((cam) => (
          <div key={`${v.id}-${cam}`}>
            <div className="mb-1 text-xs text-zinc-500">{cam}</div>
            <video autoPlay loop muted playsInline controls className="aspect-video w-full rounded-md bg-zinc-900" src={src(v, cam)} />
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        {BUTTONS[v.group].map((b) => (
          <Button key={b.id} variant={b.tone ? 'primary' : 'secondary'} disabled={busy || disabled} onClick={() => onPick(b.id)} title={`Klaviatura: ${b.key}`}
            className={`${b.tone} ${v.label === b.id ? 'ring-2 ring-zinc-900 ring-offset-2 dark:ring-white' : ''}`}>
            <kbd className="rounded bg-black/15 px-1 text-xs">{b.key}</kbd> {b.name}
          </Button>
        ))}
      </div>
      <Retype v={v} onDone={onRetype} disabled={busy || disabled} />
    </Card>
  )
}

export function VideoReview() {
  const cap = useCapture()
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const [state, setState] = useState<'unlabeled' | 'labeled'>('unlabeled')
  const [group, setGroup] = useState<'' | Group>('')
  const [open, setOpen] = useState<Video | null>(null)
  const list = useQuery({
    queryKey: ['videos', state, group],
    queryFn: () => api<Page>(`/api/labeling/videos?state=${state}&group=${group}&limit=30`),
    refetchInterval: 15000,
    placeholderData: keepPreviousData,
  })
  // ko'rilayotgan video yangi videolar kelganda almashib qolmasin
  const [pinned, setPinned] = useState<number | null>(null)
  const items = list.data?.items ?? []
  const current = state === 'unlabeled' ? (items.find((v) => v.id === pinned) ?? items[0]) : (open ?? undefined)
  if (state === 'unlabeled' && current && pinned !== current.id) setPinned(current.id)
  const next = state === 'unlabeled' ? items.find((v) => v.id !== current?.id) : undefined

  const save = useMutation({
    mutationFn: ({ id, label }: { id: number; label: string }) => api<Video>(`/api/labeling/videos/${id}`, { method: 'PUT', json: { label } }),
    onSuccess: (v) => {
      if (open?.id === v.id) setOpen(v)
      setPinned(next?.id ?? null)
      return qc.invalidateQueries({ queryKey: ['videos'] })
    },
  })
  const pick = useCallback((label: string) => { if (current && isAdmin) save.mutate({ id: current.id, label }) }, [current, isAdmin, save])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.ctrlKey || e.metaKey) return
      const b = current && BUTTONS[current.group].find((x) => x.key === e.key)
      if (b && !save.isPending) pick(b.id)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [current, pick, save.isPending])

  if (list.isPending) return <Loading />
  if (list.isError) return <ErrorState error={list.error} onRetry={() => list.refetch()} />
  const d = list.data
  return (
    <div className="flex flex-1 flex-col gap-3">
      {cap && !(cap.staged_videos && cap.session_video) && (
        <Alert>Avtomatik videolar yig'ilmayapti: {cap.session_video ? "yig'ish" : 'sessiyalar videosini saqlash'} Sozlamalarda o'chirilgan. Oldingi videolar shu yerda qoladi.</Alert>
      )}
      <Card className="grid gap-3 p-4 text-sm sm:grid-cols-2">
        {(['hand', 'desk'] as Group[]).map((g) => (
          <div key={g} className="flex flex-wrap items-center gap-2">
            <b>{GROUP_NAME[g]}:</b>
            <Badge tone="amber">belgilanmagan {d.unlabeled[g]}</Badge>
            {BUTTONS[g].map((b) => <span key={b.id} className="text-zinc-500">{b.name} <span className="tabular-nums">{d.counts[g][b.id] ?? 0}</span></span>)}
          </div>
        ))}
      </Card>
      <div className="flex flex-wrap items-center gap-2">
        <Button variant={state === 'unlabeled' ? 'primary' : 'secondary'} onClick={() => { setState('unlabeled'); setOpen(null) }}>Belgilanmagan</Button>
        <Button variant={state === 'labeled' ? 'primary' : 'secondary'} onClick={() => setState('labeled')}>Belgilangan</Button>
        <Select className="w-48" aria-label="Hodisa turi" value={group} onChange={(e) => { setGroup(e.target.value as Group | ''); setOpen(null); setPinned(null) }}>
          <option value="">Hammasi</option>
          <option value="hand">{GROUP_NAME.hand}</option>
          <option value="desk">{GROUP_NAME.desk}</option>
        </Select>
        <span className="text-sm text-zinc-500">{d.total} ta video</span>
      </div>
      {save.error && <Alert tone="red">{save.error.message}</Alert>}
      {current
        ? <Player v={current} onPick={pick} busy={save.isPending} disabled={!isAdmin}
          onRetype={(v) => { if (open?.id === v.id) setOpen(v); return qc.invalidateQueries({ queryKey: ['videos'] }) }} />
        : state === 'unlabeled' && <Empty title="Belgilanmagan video yo'q">Stol va qo'l hodisalari bo'lganda videolar shu yerga o'zi tushadi.</Empty>}
      {/* keyingi video oldindan tayyorlanadi */}
      {next?.cameras.map((cam) => <video key={`${next.id}-${cam}`} className="hidden" preload="auto" muted src={src(next, cam)} />)}
      {state === 'labeled' && (
        items.length === 0 ? <Empty title="Belgilangan video yo'q" /> : (
          <Card className="overflow-x-auto">
            <ul className="divide-y divide-zinc-100 text-sm dark:divide-zinc-800">
              {items.map((v) => (
                <li key={v.id}>
                  <button type="button" className={`flex w-full flex-wrap items-center gap-3 px-4 py-2 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/50 ${open?.id === v.id ? 'bg-zinc-100 dark:bg-zinc-800' : ''}`} onClick={() => setOpen(v)}>
                    <b>{nameOf(v.group, v.label ?? '')}</b>
                    <span>{eventTypeLabel[v.event_type] ?? v.event_type}</span>
                    <span className="text-zinc-500">{fmtDate(v.at)}{v.labeled_by ? ` · ${v.labeled_by}` : ''}</span>
                  </button>
                </li>
              ))}
            </ul>
          </Card>
        )
      )}
    </div>
  )
}
