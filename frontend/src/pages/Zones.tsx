import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { Circle, Image as KImage, Layer, Line, Stage, Text } from 'react-konva'
import { ArrowLeft, Check, RefreshCw, Save, Trash2, Undo2 } from 'lucide-react'
import { api, zonePurposes, type Camera, type Zone } from '@/api/client'
import { Alert, Badge, Button, Card, ErrorState, Input, Loading, PageHeader, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'
import { useWidth, useWindowHeight, fitWidth } from '@/hooks/ui'
import { cn } from '@/lib/utils'

const purposeOf = (v: string) => zonePurposes.find((p) => p.value === v) ?? zonePurposes[zonePurposes.length - 1]

function useImage(src: string) {
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    const i = new window.Image()
    i.onload = () => {
      setImg(i)
      setError(false)
    }
    i.onerror = () => setError(true)
    i.src = src
  }, [src])
  return { img, error }
}

export default function Zones() {
  const { id = '' } = useParams()
  const cam = useQuery({ queryKey: ['cameras', id], queryFn: () => api<Camera>(`/api/cameras/${id}`) })
  const zones = useQuery({ queryKey: ['zones', id], queryFn: () => api<Zone[]>(`/api/cameras/${id}/zones`) })
  if (cam.isPending || zones.isPending) return <Loading />
  if (cam.isError) return <ErrorState error={cam.error} />
  if (zones.isError) return <ErrorState error={zones.error} />
  return <Editor cam={cam.data} initial={zones.data} />
}

function Editor({ cam, initial }: { cam: Camera; initial: Zone[] }) {
  const qc = useQueryClient()
  const isAdmin = useIsAdmin()
  const [stamp, setStamp] = useState(0)
  const { img, error } = useImage(`/api/cameras/${cam.id}/snapshot${stamp ? `?refresh=1&t=${stamp}` : ''}`)
  const { ref, w: boxW } = useWidth<HTMLDivElement>()
  const winH = useWindowHeight()
  const [zones, setZones] = useState<Zone[]>(initial.filter((z) => !z.auto))
  const autoZones = initial.filter((z) => z.auto)
  const [selected, setSelected] = useState<number | null>(null)
  const [purpose, setPurpose] = useState('desk')
  const [draft, setDraft] = useState<[number, number][]>([])
  const [dirty, setDirty] = useState(false)
  const [saved, setSaved] = useState(false)

  const kind = purposeOf(purpose).kind
  const aspect = img ? img.width / img.height : 16 / 9
  const w = fitWidth(boxW, aspect, winH, 260)
  const h = w / aspect
  const toPx = (p: [number, number]) => [p[0] * w, p[1] * h]
  const flat = (pts: [number, number][]) => pts.flatMap(toPx)

  const update = (fn: (z: Zone[]) => Zone[]) => {
    setZones(fn)
    setDirty(true)
    setSaved(false)
  }

  function finishDraft(pts = draft) {
    const need = kind === 'line' ? 2 : 3
    if (pts.length < need) return
    const p = purposeOf(purpose)
    const n = zones.filter((z) => z.purpose === purpose).length + 1
    update((zs) => [...zs, { name: n > 1 ? `${p.label} ${n}` : p.label, purpose, kind, points: pts }])
    setSelected(zones.length)
    setDraft([])
  }

  function onStageClick(e: { target: { getStage: () => { getPointerPosition: () => { x: number; y: number } | null } | null } }) {
    const pos = e.target.getStage()?.getPointerPosition()
    if (!isAdmin || !pos) return
    const pt: [number, number] = [Math.min(1, Math.max(0, pos.x / w)), Math.min(1, Math.max(0, pos.y / h))]
    const next = [...draft, pt]
    if (kind === 'line' && next.length === 2) finishDraft(next)
    else setDraft(next)
  }

  const save = useMutation({
    mutationFn: () => api<Zone[]>(`/api/cameras/${cam.id}/zones`, { method: 'PUT', json: zones }),
    onSuccess: (zs) => {
      qc.setQueryData(['zones', cam.id], zs)
      setDirty(false)
      setSaved(true)
    },
  })

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return
      if (e.key === 'Enter') finishDraft()
      if (e.key === 'Escape') setDraft([])
      if (e.key === 'Backspace' && draft.length) setDraft((d) => d.slice(0, -1))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const fontSize = useMemo(() => Math.max(11, Math.round(w / 70)), [w])

  return (
    <>
      <Link to="/cameras" className="self-start mb-3 inline-flex items-center gap-1 text-sm text-zinc-500 hover:underline">
        <ArrowLeft className="size-4" /> Kameralar
      </Link>
      <PageHeader
        title={`Zonalar: ${cam.name}`}
        description={isAdmin ? "Zona turini tanlang va kadr ustida nuqtalarni bosing. Ko'pburchak: Enter yoki «Yakunlash». Chiziq: 2 nuqta. Nuqtalarni sudrab tuzatish mumkin." : "Kadr ustida belgilangan zonalar"}
        actions={
          <>
            <Button variant="secondary" onClick={() => setStamp(Date.now())} title="Kadrni yangilash">
              <RefreshCw className="size-4" />
            </Button>
            {isAdmin && (
              <Button onClick={() => save.mutate()} loading={save.isPending} disabled={!dirty}>
                <Save className="size-4" /> Saqlash
              </Button>
            )}
          </>
        }
      />
      {save.isError && <div className="mb-3"><Alert tone="red">{save.error.message}</Alert></div>}
      {saved && <div className="mb-3 text-sm text-emerald-600">Zonalar saqlandi</div>}
      <div className="grid flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_18rem]">
        <Card className="overflow-hidden">
          <div ref={ref} className="relative flex w-full justify-center bg-zinc-100 dark:bg-zinc-800" style={{ height: h }}>
            {error && !img && (
              <div className="absolute inset-0 flex items-center justify-center text-sm text-red-600">Kadr olinmadi</div>
            )}
            <Stage width={w} height={h} onClick={onStageClick} onTap={onStageClick} className="cursor-crosshair">
              <Layer>
                {img && <KImage image={img} width={w} height={h} listening={false} />}
                {autoZones.map((z, i) => (
                  <Line key={`a${i}`} points={flat(z.points)} closed={z.kind === 'polygon'} stroke={purposeOf(z.purpose).color} strokeWidth={2} dash={[6, 4]} listening={false} />
                ))}
                {zones.map((z, i) => {
                  const color = purposeOf(z.purpose).color
                  const sel = i === selected
                  return (
                    <Line
                      key={i}
                      points={flat(z.points)}
                      closed={z.kind === 'polygon'}
                      stroke={color}
                      strokeWidth={sel ? 4 : 2.5}
                      fill={z.kind === 'polygon' ? color + (sel ? '55' : '33') : undefined}
                      onClick={(e) => {
                        if (draft.length) return
                        e.cancelBubble = true
                        setSelected(i)
                      }}
                      onTap={(e) => {
                        e.cancelBubble = true
                        setSelected(i)
                      }}
                      hitStrokeWidth={12}
                    />
                  )
                })}
                {zones.map((z, i) => {
                  const [x, y] = toPx(z.points[0])
                  return <Text key={`t${i}`} x={x + 4} y={y + 4} text={z.name} fontSize={fontSize} fill="#fff" shadowColor="#000" shadowBlur={3} listening={false} />
                })}
                {selected !== null && zones[selected] &&
                  zones[selected].points.map((p, j) => {
                    const [x, y] = toPx(p)
                    return (
                      <Circle
                        key={`h${j}`}
                        x={x}
                        y={y}
                        radius={7}
                        fill="#fff"
                        stroke={purposeOf(zones[selected].purpose).color}
                        strokeWidth={3}
                        draggable={isAdmin}
                        onClick={(e) => (e.cancelBubble = true)}
                        onDragMove={(e) => {
                          const nx = Math.min(1, Math.max(0, e.target.x() / w))
                          const ny = Math.min(1, Math.max(0, e.target.y() / h))
                          update((zs) =>
                            zs.map((z, k) =>
                              k === selected ? { ...z, points: z.points.map((q, m) => (m === j ? [nx, ny] : q)) } : z,
                            ),
                          )
                        }}
                      />
                    )
                  })}
                {draft.length > 0 && (
                  <>
                    <Line points={flat(draft)} stroke={purposeOf(purpose).color} strokeWidth={2.5} dash={[8, 4]} listening={false} />
                    {draft.map((p, j) => {
                      const [x, y] = toPx(p)
                      return <Circle key={`d${j}`} x={x} y={y} radius={5} fill={purposeOf(purpose).color} listening={false} />
                    })}
                  </>
                )}
              </Layer>
            </Stage>
          </div>
        </Card>
        <div className="space-y-4">
          {isAdmin && <Card className="space-y-3 p-4">
            <div className="text-sm font-medium">Yangi zona</div>
            <Select value={purpose} onChange={(e) => { setPurpose(e.target.value); setDraft([]) }}>
              {zonePurposes.filter((p) => p.value !== 'desk_divider').map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label} ({p.kind === 'line' ? 'chiziq' : 'zona'})
                </option>
              ))}
            </Select>
            <div className="text-xs text-zinc-500">
              {draft.length ? `${draft.length} ta nuqta` : 'Kadr ustida bosing'}
            </div>
            <div className="flex gap-2">
              <Button variant="secondary" disabled={!draft.length} onClick={() => setDraft((d) => d.slice(0, -1))} title="Oxirgi nuqtani olib tashlash">
                <Undo2 className="size-4" />
              </Button>
              {kind === 'polygon' && (
                <Button disabled={draft.length < 3} onClick={() => finishDraft()}>
                  <Check className="size-4" /> Yakunlash
                </Button>
              )}
            </div>
          </Card>}
          <Card className="p-2">
            {zones.length === 0 && <div className="p-3 text-sm text-zinc-500">Hali zona chizilmagan</div>}
            {zones.map((z, i) => (
              <div
                key={i}
                className={cn('flex items-center gap-2 rounded-md p-2', i === selected && 'bg-zinc-100 dark:bg-zinc-800')}
                onClick={() => setSelected(i)}
              >
                <span className="size-3 shrink-0 rounded-full" style={{ background: purposeOf(z.purpose).color }} />
                <Input
                  className="h-8"
                  value={z.name}
                  readOnly={!isAdmin}
                  onChange={(e) => update((zs) => zs.map((q, k) => (k === i ? { ...q, name: e.target.value } : q)))}
                />
                {isAdmin && <Button
                  variant="ghost"
                  className="h-8 px-2"
                  title="O'chirish"
                  onClick={(e) => {
                    e.stopPropagation()
                    update((zs) => zs.filter((_, k) => k !== i))
                    setSelected(null)
                  }}
                >
                  <Trash2 className="size-4" />
                </Button>}
              </div>
            ))}
            {autoZones.length > 0 && (
              <div className="border-t border-zinc-200 p-2 text-xs text-zinc-500 dark:border-zinc-800">
                <Badge>Avtomatik</Badge> {autoZones.length} ta zona xona chizmasidan (uzuq chiziq)
              </div>
            )}
          </Card>
        </div>
      </div>
    </>
  )
}
