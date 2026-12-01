import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Save } from 'lucide-react'
import { api, eventTypeLabel, type EventType } from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { useWidth } from '@/hooks/ui'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, PageHeader, Select } from '@/components/ui'

interface WeekPoint { week: string; correct: number; total: number; ratio: number | null }
interface Row { type: EventType; camera: string; total: number; correct: number; ratio: number | null; weekly: WeekPoint[]; drop?: number }
interface Report { weeks: string[]; rows: Row[]; drops: { type: EventType; camera: string; was: number; now: number; week: string }[] }
interface CurvePoint { threshold: number; kept: number; precision: number | null; recall: number | null }
interface Curve { reviews: number; curve: CurvePoint[]; suggested: number; current: number }
interface Thresholds { values: Record<string, Record<string, number>> }

const pct = (v: number | null | undefined) => (v == null ? '—' : `${Math.round(v * 100)}%`)
// Validatsiyadan o'tgan ranglar (dataviz palette: 1-ko'k, 2-to'q sariq)
const C1 = 'var(--series-1, #257de0)'
const C2 = 'var(--series-2, #f47230)'

/** Haftalik to'g'ri ulush: bitta qator, bitta rang, har ustun ustiga borilganda qiymat. */
function WeekBars({ data }: { data: WeekPoint[] }) {
  return (
    <div className="flex h-8 items-end gap-0.5" role="img" aria-label="Haftalik to'g'ri ulush">
      {data.map((w) => (
        <div key={w.week} className="flex h-full w-3 items-end" title={`${w.week}: ${pct(w.ratio)} (${w.correct}/${w.total})`}>
          <div className="w-full rounded-t bg-sky-600 dark:bg-sky-500" style={{ height: w.ratio == null ? 0 : `${Math.max(w.ratio * 100, 4)}%` }} />
        </div>
      ))}
    </div>
  )
}

export default function Accuracy() {
  const [weeks, setWeeks] = useState(8)
  const q = useQuery({ queryKey: ['accuracy', weeks], queryFn: () => api<Report>(`/api/accuracy?weeks=${weeks}`) })
  return (
    <>
      <PageHeader
        title="Aniqlik hisoboti"
        description="Operator hodisalarni to'g'ri yoki noto'g'ri deb belgilaganiga qarab: hodisa turi va kamera bo'yicha to'g'ri ulush va haftalik dinamika."
        actions={
          <Select className="w-36" value={weeks} onChange={(e) => setWeeks(Number(e.target.value))}>
            {[4, 8, 12, 26].map((w) => <option key={w} value={w}>{w} hafta</option>)}
          </Select>
        }
      />
      {q.isPending ? <Loading /> : q.isError ? <ErrorState error={q.error} onRetry={() => q.refetch()} /> : (
        <>
          {q.data.drops.map((d) => (
            <Alert key={`${d.type}${d.camera}`} tone="red">
              Aniqlik pasaydi: {eventTypeLabel[d.type] ?? d.type}, {d.camera}: {pct(d.was)} → {pct(d.now)} ({d.week} haftasi)
            </Alert>
          ))}
          <Card className="flex flex-1 flex-col overflow-x-auto">
            {q.data.rows.length === 0 ? (
              <Empty title="Belgilangan hodisa yo'q">Hodisalar sahifasida "to'g'ri / noto'g'ri" belgilang: hisobot shundan tuziladi.</Empty>
            ) : (
              <table className="w-full text-sm">
                <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
                  <tr>
                    <th className="px-4 py-2 font-medium">Hodisa</th>
                    <th className="px-4 py-2 font-medium">Kamera</th>
                    <th className="px-4 py-2 text-right font-medium">Belgilangan</th>
                    <th className="px-4 py-2 text-right font-medium">To'g'ri</th>
                    <th className="px-4 py-2 font-medium">Haftalik</th>
                  </tr>
                </thead>
                <tbody>
                  {q.data.rows.map((r) => (
                    <tr key={`${r.type}-${r.camera}`} className="border-b border-zinc-100 last:border-0 dark:border-zinc-800">
                      <td className="px-4 py-2">{eventTypeLabel[r.type] ?? r.type}</td>
                      <td className="px-4 py-2 text-zinc-500">{r.camera}</td>
                      <td className="px-4 py-2 text-right tabular-nums">{r.total}</td>
                      <td className="px-4 py-2 text-right tabular-nums">
                        {pct(r.ratio)} {r.drop && <Badge tone="red">−{r.drop} p.p.</Badge>}
                      </td>
                      <td className="px-4 py-2"><WeekBars data={r.weekly} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Card>
          <ThresholdTool rows={q.data.rows} />
        </>
      )}
    </>
  )
}

function CurveChart({ data, threshold }: { data: CurvePoint[]; threshold: number }) {
  const [hover, setHover] = useState<CurvePoint | null>(null)
  const { ref, w } = useWidth<HTMLDivElement>()
  const W = Math.max(320, w), H = 280, L = 40, R = 90, T = 12, B = 28
  const x = (t: number) => L + t * (W - L - R)
  const y = (v: number) => T + (1 - v) * (H - T - B)
  const line = (key: 'precision' | 'recall') =>
    data.filter((p) => p[key] != null).map((p, i) => `${i ? 'L' : 'M'}${x(p.threshold)},${y(p[key]!)}`).join(' ')
  const last = (key: 'precision' | 'recall') => [...data].reverse().find((p) => p[key] != null)
  const lp = last('precision'), lr = last('recall')
  return (
    <div ref={ref} className="w-full">
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Chegara bo'yicha precision va saqlanadigan to'g'ri ulush"
      onMouseLeave={() => setHover(null)}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        const t = Math.min(1, Math.max(0, ((e.clientX - r.left) / r.width * W - L) / (W - L - R)))
        setHover(data.reduce((a, b) => (Math.abs(b.threshold - t) < Math.abs(a.threshold - t) ? b : a)))
      }}>
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="stroke-zinc-200 dark:stroke-zinc-700" />
          <text x={L - 6} y={y(v) + 4} textAnchor="end" className="fill-zinc-500 text-[10px]">{v * 100}%</text>
        </g>
      ))}
      {[0, 0.25, 0.5, 0.75, 1].map((t) => <text key={t} x={x(t)} y={H - 8} textAnchor="middle" className="fill-zinc-500 text-[10px]">{t}</text>)}
      <line x1={x(threshold)} x2={x(threshold)} y1={T} y2={H - B} className="stroke-zinc-400" strokeDasharray="3 3" />
      <path d={line('precision')} fill="none" stroke={C1} strokeWidth={2} />
      <path d={line('recall')} fill="none" stroke={C2} strokeWidth={2} />
      {lp && <text x={x(lp.threshold) + 6} y={y(lp.precision!) + 4} className="fill-zinc-700 text-[11px] dark:fill-zinc-300">To'g'ri ulush</text>}
      {lr && <text x={x(lr.threshold) + 6} y={y(lr.recall!) + 14} className="fill-zinc-700 text-[11px] dark:fill-zinc-300">Saqlanadi</text>}
      {hover && (
        <g>
          <line x1={x(hover.threshold)} x2={x(hover.threshold)} y1={T} y2={H - B} className="stroke-zinc-500" />
          {hover.precision != null && <circle cx={x(hover.threshold)} cy={y(hover.precision)} r={4} fill={C1} className="stroke-white dark:stroke-zinc-900" strokeWidth={2} />}
          {hover.recall != null && <circle cx={x(hover.threshold)} cy={y(hover.recall)} r={4} fill={C2} className="stroke-white dark:stroke-zinc-900" strokeWidth={2} />}
          <rect x={Math.min(x(hover.threshold) + 8, W - 150)} y={T} width={140} height={52} rx={4} className="fill-zinc-900/90 dark:fill-zinc-100/90" />
          <text x={Math.min(x(hover.threshold) + 16, W - 142)} y={T + 16} className="fill-white text-[11px] dark:fill-zinc-900">Chegara {hover.threshold}</text>
          <text x={Math.min(x(hover.threshold) + 16, W - 142)} y={T + 31} className="fill-white text-[11px] dark:fill-zinc-900">To'g'ri ulush {pct(hover.precision)}</text>
          <text x={Math.min(x(hover.threshold) + 16, W - 142)} y={T + 46} className="fill-white text-[11px] dark:fill-zinc-900">Saqlanadi {pct(hover.recall)} · {hover.kept} ta</text>
        </g>
      )}
    </svg>
    </div>
  )
}

function ThresholdTool({ rows }: { rows: Row[] }) {
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const types = [...new Set(rows.map((r) => r.type))]
  const [type, setType] = useState<string>(types[0] ?? '')
  const [camera, setCamera] = useState('')
  const cams = [...new Set(rows.filter((r) => r.type === type).map((r) => r.camera))]
  const curve = useQuery({
    queryKey: ['accuracy-curve', type, camera],
    queryFn: () => api<Curve>(`/api/accuracy/curve?type=${type}${camera ? `&camera=${camera}` : ''}`),
    enabled: !!type,
  })
  const th = useQuery({ queryKey: ['thresholds'], queryFn: () => api<Thresholds>('/api/accuracy/thresholds') })
  const [value, setValue] = useState<string>('')
  const cur = value !== '' ? Number(value) : curve.data?.current ?? 0
  const save = useMutation({
    mutationFn: () => {
      const values = structuredClone(th.data?.values ?? {})
      values[type] = { ...(values[type] ?? {}), [camera || '*']: cur }
      return api<Thresholds>('/api/accuracy/thresholds', { method: 'PUT', json: { values } })
    },
    onSuccess: (d) => { qc.setQueryData(['thresholds'], d); qc.invalidateQueries({ queryKey: ['accuracy-curve'] }); setValue('') },
  })
  if (!types.length) return null
  return (
    <Card className="mt-4 space-y-3 p-5">
      <h2 className="font-semibold">Chegarani sozlash</h2>
      <p className="text-sm text-zinc-500">
        Ishonchi chegaradan past hodisalar yoziladi, lekin rad etilgan holatda va xabar yuborilmaydi. Grafik: chegara o'zgarsa qolgan hodisalarning to'g'ri ulushi va to'g'ri hodisalarning qancha qismi saqlanishi (o'tkazib yuborilganlar hisobga kirmaydi).
      </p>
      <div className="flex flex-wrap items-end gap-2">
        <label className="block"><Label>Hodisa</Label>
          <Select className="w-52" value={type} onChange={(e) => { setType(e.target.value); setCamera(''); setValue('') }}>
            {types.map((t) => <option key={t} value={t}>{eventTypeLabel[t] ?? t}</option>)}
          </Select>
        </label>
        <label className="block"><Label>Kamera</Label>
          <Select className="w-48" value={camera} onChange={(e) => { setCamera(e.target.value); setValue('') }}>
            <option value="">Hammasi (*)</option>
            {cams.filter((c) => c !== '—').map((c) => <option key={c} value={c}>{c}</option>)}
          </Select>
        </label>
        <label className="block"><Label>Chegara</Label>
          <Input className="w-28" type="number" step="0.05" min="0" max="1" value={value !== '' ? value : String(curve.data?.current ?? 0)} onChange={(e) => setValue(e.target.value)} />
        </label>
        {curve.data && <Button variant="secondary" onClick={() => setValue(String(curve.data.suggested))}>Tavsiya: {curve.data.suggested}</Button>}
        {isAdmin && <Button onClick={() => save.mutate()} loading={save.isPending}><Save className="size-4" /> Saqlash</Button>}
      </div>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      {curve.isPending ? <Loading /> : curve.data && (
        <>
          <div className="flex gap-4 text-xs text-zinc-600 dark:text-zinc-400">
            <span className="flex items-center gap-1"><i className="inline-block h-0.5 w-4" style={{ background: C1 }} /> To'g'ri ulush (precision)</span>
            <span className="flex items-center gap-1"><i className="inline-block h-0.5 w-4" style={{ background: C2 }} /> Saqlanadigan to'g'ri hodisalar</span>
            <span>{curve.data.reviews} ta belgi</span>
          </div>
          <CurveChart data={curve.data.curve} threshold={cur} />
          <details className="text-sm">
            <summary className="cursor-pointer text-zinc-500">Jadval ko'rinishi</summary>
            <table className="mt-2 text-xs tabular-nums">
              <thead><tr className="text-left text-zinc-500"><th className="pr-4">Chegara</th><th className="pr-4">Qoladi</th><th className="pr-4">To'g'ri ulush</th><th>Saqlanadi</th></tr></thead>
              <tbody>{curve.data.curve.map((p) => <tr key={p.threshold}><td className="pr-4">{p.threshold}</td><td className="pr-4">{p.kept}</td><td className="pr-4">{pct(p.precision)}</td><td>{pct(p.recall)}</td></tr>)}</tbody>
            </table>
          </details>
        </>
      )}
    </Card>
  )
}
