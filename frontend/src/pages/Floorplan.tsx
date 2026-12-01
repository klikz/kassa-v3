import { lazy, Suspense, useEffect, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import { History, Plus, Save, Trash2 } from 'lucide-react'
import { api, ApiError, type Camera, type Coverage, type Floorplan as FP, type FloorplanData } from '@/api/client'
import PlanCanvas, { type Selection } from '@/components/PlanCanvas'
import { Alert, Badge, Button, Card, ErrorState, Input, Label, Loading, PageHeader, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'
import { fitWidth, isDark, useWidth, useWindowHeight } from '@/hooks/ui'
import { cn, fmtDate } from '@/lib/utils'

const Calibrate = lazy(() => import('./Calibrate'))

export default function Floorplan() {
  const [params, setParams] = useSearchParams()
  const tab = params.get('tab') ?? 'plan'
  const fp = useQuery({ queryKey: ['floorplan'], queryFn: () => api<FP>('/api/floorplan') })
  const setTab = (t: string) => {
    const p = new URLSearchParams(params)
    p.set('tab', t)
    setParams(p, { replace: true })
  }

  return (
    <>
      <PageHeader
        title="Xona chizmasi"
        description={fp.data ? (fp.data.id ? `Versiya ${fp.data.version} · ${fmtDate(fp.data.created_at)}` : "Hali saqlanmagan (namunaviy chizma)") : undefined}
      />
      <div className="mb-4 flex gap-1 border-b border-zinc-200 dark:border-zinc-800">
        {[
          ['plan', 'Chizma va qamrov'],
          ['calibration', 'Kalibrovka'],
        ].map(([k, l]) => (
          <button
            key={k}
            onClick={() => setTab(k)}
            className={cn('-mb-px border-b-2 px-3 py-2 text-sm', tab === k ? 'border-zinc-900 font-medium dark:border-zinc-100' : 'border-transparent text-zinc-500')}
          >
            {l}
          </button>
        ))}
      </div>
      {fp.isPending ? (
        <Loading />
      ) : fp.isError ? (
        <ErrorState error={fp.error} onRetry={() => fp.refetch()} />
      ) : tab === 'calibration' ? (
        <Suspense fallback={<Loading />}>
          <Calibrate plan={fp.data} />
        </Suspense>
      ) : (
        <Editor key={fp.data.id ?? 0} plan={fp.data} />
      )}
    </>
  )
}

function Editor({ plan }: { plan: FP }) {
  const admin = useIsAdmin()
  const qc = useQueryClient()
  const [data, setData] = useState<FloorplanData>(plan.data)
  const [sel, setSel] = useState<Selection>(null)
  const [dirty, setDirty] = useState(false)
  const [comment, setComment] = useState('')
  const [coverage, setCoverage] = useState<Coverage | null>(null)
  const [showVersions, setShowVersions] = useState(false)
  const { ref, w } = useWidth<HTMLDivElement>()
  const winH = useWindowHeight()
  const cams = useQuery({ queryKey: ['cameras'], queryFn: () => api<Camera[]>('/api/cameras'), enabled: admin })
  const [error, setError] = useState('')

  const change = (d: FloorplanData) => {
    setData(d)
    setDirty(true)
  }

  // Qamrov: admin uchun tahrirlanayotgan chizma bo'yicha (kechiktirib), kuzatuvchi uchun saqlangan
  useEffect(() => {
    const t = setTimeout(() => {
      const req = admin ? api<Coverage>('/api/floorplan/coverage', { json: data }) : api<Coverage>('/api/floorplan/coverage')
      req.then((c) => { setCoverage(c); setError('') }).catch((e) => setError(e.message))
    }, 300)
    return () => clearTimeout(t)
  }, [data, admin])

  const save = useMutation({
    mutationFn: () => api<FP>('/api/floorplan', { json: { data, comment, base_version: plan.version } }),
    onSuccess: (fp) => {
      qc.setQueryData(['floorplan'], fp)
      qc.invalidateQueries({ queryKey: ['floorplan-versions'] })
      setDirty(false)
    },
  })

  const placed = new Set(data.cameras.map((c) => c.camera_id))
  const unplaced = (cams.data ?? []).filter((c) => !placed.has(c.id))
  const mid = { x: data.room.width / 2, y: data.room.height / 2 }

  function add(kind: 'desk' | 'door' | 'column' | 'wall' | 'camera', cameraId?: string) {
    const d = structuredClone(data)
    if (kind === 'desk') {
      const till = Math.max(0, ...d.desks.map((k) => k.till)) + 1
      d.desks.push({ id: `desk-${till}`, till, x: mid.x, y: mid.y, w: 1.6, h: 0.8, rotation: 0, height: 0.75, cashier_side: 'top', side_depth: 0.8 })
    } else if (kind === 'door') {
      d.doors.push({ id: `door-${d.doors.length + 1}`, kind: 'customer', x1: mid.x - 0.5, y1: 0, x2: mid.x + 0.5, y2: 0, depth: 1 })
    } else if (kind === 'column') {
      d.columns.push({ x: mid.x, y: mid.y, w: 0.4, h: 0.4 })
    } else if (kind === 'wall') {
      d.walls.push({ x1: mid.x - 1, y1: mid.y, x2: mid.x + 1, y2: mid.y })
    } else if (cameraId) {
      d.cameras.push({ camera_id: cameraId, x: mid.x, y: mid.y, height: 2.7, yaw: 90, fov: 90, range: 6 })
    }
    change(d)
    const list = { desk: d.desks, door: d.doors, column: d.columns, wall: d.walls, camera: d.cameras }[kind]
    setSel({ kind, index: list.length - 1 })
  }

  function remove() {
    if (!sel) return
    const d = structuredClone(data)
    const key = { desk: 'desks', door: 'doors', column: 'columns', wall: 'walls', camera: 'cameras' }[sel.kind] as keyof FloorplanData
    ;(d[key] as unknown[]).splice(sel.index, 1)
    change(d)
    setSel(null)
  }

  return (
    <div className="grid flex-1 gap-4 xl:grid-cols-[minmax(0,1fr)_20rem]">
      <div className="flex flex-col gap-3">
        {admin && (
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => add('desk')}><Plus className="size-4" /> Stol</Button>
            <Button variant="secondary" onClick={() => add('door')}><Plus className="size-4" /> Eshik</Button>
            <Button variant="secondary" onClick={() => add('column')}><Plus className="size-4" /> Ustun</Button>
            <Button variant="secondary" onClick={() => add('wall')}><Plus className="size-4" /> Devor</Button>
            {unplaced.length > 0 && (
              <Select className="w-auto" value="" onChange={(e) => e.target.value && add('camera', e.target.value)}>
                <option value="">+ Kamera joylashtirish</option>
                {unplaced.map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}
              </Select>
            )}
          </div>
        )}
        <Card className="flex flex-1 flex-col justify-center overflow-hidden p-2">
          <div ref={ref} className="flex justify-center">
            <PlanCanvas data={data} width={fitWidth(w, data.room.width / data.room.height, winH, 340)} coverage={coverage} selected={sel} onSelect={setSel} onChange={change} editable={admin} dark={isDark()} />
          </div>
        </Card>
        <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-500">
          <span className="inline-flex items-center gap-1"><span className="size-3 rounded-sm bg-red-500/40" /> Hech bir kamera ko'rmaydi</span>
          <span className="inline-flex items-center gap-1"><span className="size-3 rounded-sm bg-amber-500/30" /> Faqat 1 kamera</span>
          <span className="inline-flex items-center gap-1"><span className="size-3 rounded-sm bg-emerald-500/30" /> 2+ kamera</span>
          <span>Kameraning ko'rish burchagi va masofasi taxminiy (pol bo'yicha 2D).</span>
        </div>
        {error && <Alert tone="red">{error}</Alert>}
      </div>

      <div className="space-y-4">
        {admin && (
          <Card className="space-y-3 p-4">
            <Input placeholder="O'zgarish izohi (ixtiyoriy)" value={comment} onChange={(e) => setComment(e.target.value)} />
            <Button className="w-full" onClick={() => save.mutate()} loading={save.isPending} disabled={!dirty && plan.id !== null}>
              <Save className="size-4" /> {plan.id ? 'Yangi versiya sifatida saqlash' : 'Saqlash'}
            </Button>
            {save.isError && (
              <Alert tone="red">
                {save.error.message}
                {save.error instanceof ApiError && save.error.status === 409 && (
                  <Button variant="secondary" className="mt-2 w-full" onClick={() => qc.invalidateQueries({ queryKey: ['floorplan'] })}>
                    Oxirgi versiyani yuklash (o'zgarishlar yo'qoladi)
                  </Button>
                )}
              </Alert>
            )}
            {dirty && <p className="text-xs text-amber-600">Saqlanmagan o'zgarishlar bor</p>}
          </Card>
        )}
        <Inspector data={data} sel={sel} onChange={change} onRemove={remove} readOnly={!admin} />
        {coverage && (
          <Card className="space-y-2 p-4 text-sm">
            <div className="font-medium">Qamrov</div>
            <div className="flex justify-between"><span className="text-zinc-500">Ko'rinmaydigan joy</span><Badge tone={coverage.uncovered_ratio > 0.05 ? 'red' : 'green'}>{(coverage.uncovered_ratio * 100).toFixed(0)}%</Badge></div>
            <div className="flex justify-between"><span className="text-zinc-500">Faqat 1 kamera</span><span>{(coverage.single_ratio * 100).toFixed(0)}%</span></div>
            {Object.entries(coverage.per_camera).map(([id, r]) => (
              <div key={id} className="flex justify-between text-xs"><span className="font-mono text-zinc-500">{id}</span><span>{(r * 100).toFixed(0)}%</span></div>
            ))}
            {coverage.gaps.length > 0 && (
              <>
                <div className="pt-2 font-medium">Bo'sh joylar</div>
                {coverage.gaps.slice(0, 6).map((g, i) => (
                  <div key={i} className="text-xs text-zinc-500">
                    {g.area_m2} m² · x {g.x.toFixed(1)}–{(g.x + g.w).toFixed(1)}, y {g.y.toFixed(1)}–{(g.y + g.h).toFixed(1)} m
                  </div>
                ))}
              </>
            )}
          </Card>
        )}
        <Card className="p-4 text-sm">
          <button className="flex items-center gap-2 font-medium" onClick={() => setShowVersions(!showVersions)}>
            <History className="size-4" /> Versiyalar
          </button>
          {showVersions && <Versions />}
        </Card>
      </div>
    </div>
  )
}

function Versions() {
  const v = useQuery({ queryKey: ['floorplan-versions'], queryFn: () => api<FP[]>('/api/floorplan/versions') })
  if (v.isPending) return <Loading />
  if (!v.data?.length) return <p className="pt-2 text-xs text-zinc-500">Hali saqlanmagan</p>
  return (
    <div className="space-y-1 pt-2">
      {v.data.map((f) => (
        <div key={f.id} className="flex items-center justify-between text-xs">
          <span>
            v{f.version} {f.is_active && <Badge tone="green">faol</Badge>} <span className="text-zinc-500">{f.comment}</span>
          </span>
          <span className="text-zinc-500">{fmtDate(f.created_at)}</span>
        </div>
      ))}
    </div>
  )
}

function Num({ label, value, onChange, step = 0.1, readOnly }: { label: string; value: number; onChange: (v: number) => void; step?: number; readOnly?: boolean }) {
  return (
    <label className="block">
      <Label>{label}</Label>
      <Input type="number" step={step} value={value} readOnly={readOnly} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}

function Inspector({ data, sel, onChange, onRemove, readOnly }: { data: FloorplanData; sel: Selection; onChange: (d: FloorplanData) => void; onRemove: () => void; readOnly: boolean }) {
  const upd = (fn: (d: FloorplanData) => void) => {
    const c = structuredClone(data)
    fn(c)
    onChange(c)
  }
  const grid = 'grid grid-cols-2 gap-2'

  if (!sel) {
    return (
      <Card className="space-y-2 p-4">
        <div className="text-sm font-medium">Xona o'lchami</div>
        <div className={grid}>
          <Num label="Eni, m" value={data.room.width} readOnly={readOnly} onChange={(v) => upd((d) => { d.room.width = Math.max(1, v) })} />
          <Num label="Bo'yi, m" value={data.room.height} readOnly={readOnly} onChange={(v) => upd((d) => { d.room.height = Math.max(1, v) })} />
        </div>
        <p className="text-xs text-zinc-500">Obyektni tanlash uchun chizmada bosing. Stol, ustun va kameralarni sudrab ko'chirish mumkin.</p>
      </Card>
    )
  }

  let body = null
  let title = ''
  if (sel.kind === 'desk') {
    const k = data.desks[sel.index]
    title = `${k.till}-kassa stoli`
    const set = (f: keyof typeof k, v: number | string) => upd((d) => { (d.desks[sel.index] as unknown as Record<string, unknown>)[f] = v })
    body = (
      <div className={grid}>
        <Num label="Kassa raqami" step={1} value={k.till} readOnly={readOnly} onChange={(v) => set('till', Math.max(1, Math.round(v)))} />
        <Num label="Burilish, °" step={5} value={k.rotation} readOnly={readOnly} onChange={(v) => set('rotation', v)} />
        <Num label="Markaz x, m" value={k.x} readOnly={readOnly} onChange={(v) => set('x', v)} />
        <Num label="Markaz y, m" value={k.y} readOnly={readOnly} onChange={(v) => set('y', v)} />
        <Num label="Uzunligi, m" value={k.w} readOnly={readOnly} onChange={(v) => set('w', Math.max(0.2, v))} />
        <Num label="Eni, m" value={k.h} readOnly={readOnly} onChange={(v) => set('h', Math.max(0.2, v))} />
        <Num label="Balandligi, m" step={0.05} value={k.height} readOnly={readOnly} onChange={(v) => set('height', v)} />
        <Num label="Tomon chuqurligi, m" value={k.side_depth} readOnly={readOnly} onChange={(v) => set('side_depth', Math.max(0.2, v))} />
        <label className="col-span-2 block">
          <Label>Kassir tomoni</Label>
          <Select value={k.cashier_side} disabled={readOnly} onChange={(e) => set('cashier_side', e.target.value)}>
            <option value="top">Tepada (burilishsiz holatda)</option>
            <option value="bottom">Pastda</option>
          </Select>
        </label>
      </div>
    )
  } else if (sel.kind === 'door') {
    const k = data.doors[sel.index]
    title = 'Eshik'
    const set = (f: keyof typeof k, v: number | string) => upd((d) => { (d.doors[sel.index] as unknown as Record<string, unknown>)[f] = v })
    body = (
      <div className={grid}>
        <label className="col-span-2 block">
          <Label>Turi</Label>
          <Select value={k.kind} disabled={readOnly} onChange={(e) => set('kind', e.target.value)}>
            <option value="customer">Mijoz eshigi</option>
            <option value="staff">Xodim eshigi</option>
          </Select>
        </label>
        <Num label="x1" value={k.x1} readOnly={readOnly} onChange={(v) => set('x1', v)} />
        <Num label="y1" value={k.y1} readOnly={readOnly} onChange={(v) => set('y1', v)} />
        <Num label="x2" value={k.x2} readOnly={readOnly} onChange={(v) => set('x2', v)} />
        <Num label="y2" value={k.y2} readOnly={readOnly} onChange={(v) => set('y2', v)} />
        <Num label="Zona chuqurligi, m" value={k.depth} readOnly={readOnly} onChange={(v) => set('depth', Math.max(0.2, v))} />
      </div>
    )
  } else if (sel.kind === 'column') {
    const k = data.columns[sel.index]
    title = 'Ustun'
    const set = (f: keyof typeof k, v: number) => upd((d) => { d.columns[sel.index][f] = v })
    body = (
      <div className={grid}>
        <Num label="x" value={k.x} readOnly={readOnly} onChange={(v) => set('x', v)} />
        <Num label="y" value={k.y} readOnly={readOnly} onChange={(v) => set('y', v)} />
        <Num label="Eni" value={k.w} readOnly={readOnly} onChange={(v) => set('w', Math.max(0.1, v))} />
        <Num label="Bo'yi" value={k.h} readOnly={readOnly} onChange={(v) => set('h', Math.max(0.1, v))} />
      </div>
    )
  } else if (sel.kind === 'wall') {
    const k = data.walls[sel.index]
    title = 'Devor / to`siq'
    const set = (f: keyof typeof k, v: number) => upd((d) => { d.walls[sel.index][f] = v })
    body = (
      <div className={grid}>
        <Num label="x1" value={k.x1} readOnly={readOnly} onChange={(v) => set('x1', v)} />
        <Num label="y1" value={k.y1} readOnly={readOnly} onChange={(v) => set('y1', v)} />
        <Num label="x2" value={k.x2} readOnly={readOnly} onChange={(v) => set('x2', v)} />
        <Num label="y2" value={k.y2} readOnly={readOnly} onChange={(v) => set('y2', v)} />
      </div>
    )
  } else {
    const k = data.cameras[sel.index]
    title = k.camera_id
    const set = (f: keyof typeof k, v: number) => upd((d) => { (d.cameras[sel.index] as unknown as Record<string, unknown>)[f] = v })
    body = (
      <div className={grid}>
        <Num label="x, m" value={k.x} readOnly={readOnly} onChange={(v) => set('x', v)} />
        <Num label="y, m" value={k.y} readOnly={readOnly} onChange={(v) => set('y', v)} />
        <Num label="Yo'nalish, °" step={5} value={k.yaw} readOnly={readOnly} onChange={(v) => set('yaw', v)} />
        <Num label="Ko'rish burchagi, °" step={5} value={k.fov} readOnly={readOnly} onChange={(v) => set('fov', Math.min(180, Math.max(5, v)))} />
        <Num label="Balandligi, m" value={k.height} readOnly={readOnly} onChange={(v) => set('height', v)} />
        <Num label="Masofa, m" step={0.5} value={k.range} readOnly={readOnly} onChange={(v) => set('range', Math.max(0.5, v))} />
      </div>
    )
  }
  return (
    <Card className="space-y-3 p-4">
      <div className="flex items-center justify-between">
        <div className="text-sm font-medium">{title.replace('`', "'")}</div>
        {!readOnly && (
          <Button variant="ghost" className="h-8 px-2 text-red-600" onClick={onRemove} title="O'chirish">
            <Trash2 className="size-4" />
          </Button>
        )}
      </div>
      {body}
    </Card>
  )
}
