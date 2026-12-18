import { useCallback, useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api } from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { useCapture } from '@/hooks/capture'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, Empty, ErrorState, Loading, PageHeader } from '@/components/ui'

interface Sample {
  id: number; kind: string; at: string; camera_id: string | null; event_id: number | null
  suggestion: string | null; suggestion_source: string | null; suggestion_score: number | null
  label: string | null; labeled_at: string | null; labeled_by: string | null; split: string; source: string | null
}
interface Stats {
  classes: { id: string; name: string; count: number; target: number }[]
  unlabeled: number; labeled: number; by_split: Record<string, number>
}

// tugmalar tartibi = klaviatura raqamlari (1-4), yaroqsiz - 0
const LABEL_BUTTONS: { id: string; name: string; key: string; tone: string }[] = [
  { id: 'pul_berish', name: 'Pul berdi', key: '1', tone: 'bg-emerald-600 hover:bg-emerald-700 text-white' },
  { id: 'qol_berish', name: "So'rashdi", key: '2', tone: 'bg-sky-600 hover:bg-sky-700 text-white' },
  { id: 'boshqa_buyum', name: 'Boshqa narsa', key: '3', tone: 'bg-amber-500 hover:bg-amber-600 text-white' },
  { id: 'hodisa_emas', name: 'Hodisa emas', key: '4', tone: 'bg-zinc-600 hover:bg-zinc-700 text-white' },
  { id: 'yaroqsiz', name: 'Yaroqsiz', key: '0', tone: '' },
]
const NAME = Object.fromEntries(LABEL_BUTTONS.map((b) => [b.id, b.name]))

function Progress({ stats }: { stats: Stats }) {
  return (
    <Card className="mb-4 grid gap-3 p-4 sm:grid-cols-2 lg:grid-cols-5">
      {stats.classes.map((c) => (
        <div key={c.id}>
          <div className="flex justify-between text-sm"><span>{c.name}</span><span className="tabular-nums text-zinc-500">{c.count}{c.target ? ` / ${c.target}` : ''}</span></div>
          {c.target > 0 && (
            <div className="mt-1 h-1.5 rounded bg-zinc-100 dark:bg-zinc-800">
              <div className="h-1.5 rounded bg-sky-600" style={{ width: `${Math.min(100, (c.count / c.target) * 100)}%` }} />
            </div>
          )}
        </div>
      ))}
    </Card>
  )
}

function LabelButtons({ current, onPick, busy, disabled }: { current?: string | null; onPick: (l: string) => void; busy: boolean; disabled: boolean }) {
  return (
    <div className="flex flex-wrap gap-2">
      {LABEL_BUTTONS.map((b) => (
        <Button key={b.id} variant={b.tone ? 'primary' : 'secondary'} className={`${b.tone} ${current === b.id ? 'ring-2 ring-offset-2 ring-zinc-900 dark:ring-white' : ''}`}
          disabled={busy || disabled} onClick={() => onPick(b.id)} title={`Klaviatura: ${b.key}`}>
          <kbd className="rounded bg-black/15 px-1 text-xs">{b.key}</kbd> {b.name}
        </Button>
      ))}
    </div>
  )
}

function SampleView({ s, onPick, busy, disabled }: { s: Sample; onPick: (l: string) => void; busy: boolean; disabled: boolean }) {
  return (
    <Card className="p-4">
      <div className="mb-3 flex flex-wrap items-center gap-2 text-sm">
        <span className="text-zinc-500">#{s.id} · {fmtDate(s.at)} · {s.camera_id ?? '—'}</span>
        {s.source && <Badge>manba: {s.source}</Badge>}
        {s.event_id && <Link className="text-sky-600 hover:underline" to={`/events/${s.event_id}`}>hodisa #{s.event_id}</Link>}
        {s.suggestion && (
          <Badge tone="blue">Taklif ({s.suggestion_source === 'ssenariy' ? 'ssenariy' : 'model'}): {NAME[s.suggestion] ?? s.suggestion}{s.suggestion_score != null ? ` ${(s.suggestion_score * 100).toFixed(0)}%` : ''}</Badge>
        )}
        {s.label && <Badge tone="green">Belgi: {NAME[s.label] ?? s.label}</Badge>}
      </div>
      <img src={`/api/labeling/samples/${s.id}/image`} alt="namuna" className="mx-auto h-[calc(100svh-24rem)] min-h-96 w-full rounded object-contain border border-zinc-200 dark:border-zinc-800" />
      <p className="my-3 text-xs text-zinc-500">Sariq kontur ichiga qarang: <span className="text-sky-600">ko'k</span> - kassir qo'li, <span className="text-orange-500">to'q sariq</span> - mijoz qo'li. Pastda oldingi va keyingi kadrlar.</p>
      <LabelButtons current={s.label} onPick={onPick} busy={busy} disabled={disabled} />
    </Card>
  )
}

export default function Labeling() {
  const cap = useCapture()
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const [tab, setTab] = useState<'unlabeled' | 'labeled'>('unlabeled')
  const [filter, setFilter] = useState('')
  const [open, setOpen] = useState<Sample | null>(null)
  const stats = useQuery({ queryKey: ['labeling', 'stats'], queryFn: () => api<Stats>('/api/labeling/stats') })
  const list = useQuery({
    queryKey: ['labeling', 'samples', tab, filter],
    queryFn: () => api<{ items: Sample[]; total: number }>(`/api/labeling/samples?state=${tab}&label=${filter}&limit=60`),
  })
  const save = useMutation({
    mutationFn: ({ id, label }: { id: number; label: string | null }) => api<Sample>(`/api/labeling/samples/${id}`, { method: 'PUT', json: { label } }),
    onSuccess: (s) => {
      if (open?.id === s.id) setOpen(s)
      qc.invalidateQueries({ queryKey: ['labeling'] })
    },
  })
  const current = tab === 'unlabeled' ? list.data?.items[0] : open ?? undefined
  const pick = useCallback((label: string) => { if (current && isAdmin) save.mutate({ id: current.id, label }) }, [current, isAdmin, save])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      const b = LABEL_BUTTONS.find((x) => x.key === e.key)
      if (b && !save.isPending) pick(b.id)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [pick, save.isPending])

  if (stats.isPending || list.isPending) return <Loading />
  if (stats.isError) return <ErrorState error={stats.error} onRetry={() => stats.refetch()} />
  if (list.isError) return <ErrorState error={list.error} onRetry={() => list.refetch()} />
  return (
    <>
      <PageHeader title="Rasm orqali belgilash" description="Qo'l kontaktida rasm avtomatik olinadi. Har rasmda nima bo'lganini belgilang - shu belgilar bilan model o'qitiladi. Maqsad har sinfga 200+." />
      <Progress stats={stats.data} />
      {cap && !cap.label_images && <Alert>Rasm yig'ish Sozlamalarda o'chirilgan: yangi rasmlar kelmaydi. Oldingilari shu yerda qoladi.</Alert>}
      {save.error && <Alert tone="red">{save.error.message}</Alert>}
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button variant={tab === 'unlabeled' ? 'primary' : 'secondary'} onClick={() => { setTab('unlabeled'); setOpen(null) }}>Belgilanmagan ({stats.data.unlabeled})</Button>
        <Button variant={tab === 'labeled' ? 'primary' : 'secondary'} onClick={() => setTab('labeled')}>Belgilangan ({stats.data.labeled})</Button>
        {tab === 'labeled' && (
          <select className="h-9 rounded-md border border-zinc-200 bg-white px-2 text-sm dark:border-zinc-800 dark:bg-zinc-900" value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="">Hammasi</option>
            {LABEL_BUTTONS.map((b) => <option key={b.id} value={b.id}>{b.name}</option>)}
          </select>
        )}
      </div>
      {tab === 'unlabeled' && (current
        ? <SampleView s={current} onPick={pick} busy={save.isPending} disabled={!isAdmin} />
        : <Empty title="Belgilanmagan rasm yo'q">Qo'l kontakti hodisalari bo'lganda rasmlar shu yerga keladi.</Empty>)}
      {tab === 'labeled' && (
        <>
          {open && <div className="mb-4"><SampleView s={open} onPick={pick} busy={save.isPending} disabled={!isAdmin} /></div>}
          {list.data.items.length === 0 ? <Empty title="Belgilangan rasm yo'q" /> : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
              {list.data.items.map((s) => (
                <button key={s.id} className={`overflow-hidden rounded border text-left ${open?.id === s.id ? 'border-sky-600' : 'border-zinc-200 dark:border-zinc-800'}`} onClick={() => setOpen(s)}>
                  <img src={`/api/labeling/samples/${s.id}/image`} alt="" loading="lazy" className="aspect-[2/3] w-full object-cover object-top" />
                  <div className="p-1.5 text-xs"><b>{NAME[s.label ?? ''] ?? s.label}</b><div className="text-zinc-500">{fmtDate(s.labeled_at)}{s.labeled_by ? ` · ${s.labeled_by}` : ''}</div></div>
                </button>
              ))}
            </div>
          )}
        </>
      )}
    </>
  )
}
