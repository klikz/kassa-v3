import { useEffect, useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import { Circle, Group, Image as KImage, Layer, Line, Stage, Text } from 'react-konva'
import { RefreshCw, Save, Trash2 } from 'lucide-react'
import { api, type Calibration, type Camera, type Floorplan } from '@/api/client'
import PlanCanvas from '@/components/PlanCanvas'
import { Alert, Badge, Button, Card, Empty, Input, Loading, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'
import { deskCorners, type Pt } from '@/lib/plan'
import { isDark, useWidth } from '@/hooks/ui'

interface Pair { img?: Pt; plan?: Pt }

function inv3(m: number[][]): number[][] {
  const [[a, b, c], [d, e, f], [g, h, i]] = m
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g
  const det = a * A + b * B + c * C
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ]
}

function project(H: number[][], [x, y]: Pt): Pt | null {
  const w = H[2][0] * x + H[2][1] * y + H[2][2]
  if (w <= 1e-9) return null
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w]
}

export default function Calibrate({ plan }: { plan: Floorplan }) {
  const admin = useIsAdmin()
  const [params, setParams] = useSearchParams()
  const cams = useQuery({ queryKey: ['cameras'], queryFn: () => api<Camera[]>('/api/cameras'), enabled: admin })
  const cals = useQuery({ queryKey: ['calibrations'], queryFn: () => api<Calibration[]>('/api/calibrations') })
  const cameraIds = admin ? (cams.data ?? []).map((c) => c.id) : plan.data.cameras.map((c) => c.camera_id)
  const camera = params.get('camera') ?? cameraIds[0] ?? ''
  const plane = (params.get('plane') ?? 'floor') as 'floor' | 'desk'
  const setParam = (k: string, v: string) => {
    const p = new URLSearchParams(params)
    p.set(k, v)
    setParams(p, { replace: true })
  }

  if (!plan.id) {
    return (
      <Card>
        <Empty title="Avval xona chizmasini saqlang">
          <Link className="underline" to="/floorplan">Chizma</Link> yorlig'ida chizmani saqlagandan keyin kalibrovka qilish mumkin.
        </Empty>
      </Card>
    )
  }
  if (cals.isPending || (admin && cams.isPending)) return <Loading />

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <Select className="w-auto" value={camera} onChange={(e) => setParam('camera', e.target.value)}>
          {cameraIds.map((id) => <option key={id} value={id}>{id}</option>)}
        </Select>
        <Select className="w-auto" value={plane} onChange={(e) => setParam('plane', e.target.value)}>
          <option value="floor">Pol tekisligi</option>
          <option value="desk">Stol tekisligi</option>
        </Select>
        {(cals.data ?? []).map((c) => (
          <Badge key={`${c.camera_id}-${c.plane}`} tone={c.ok ? 'green' : 'red'}>
            {c.camera_id} / {c.plane === 'floor' ? 'pol' : 'stol'}: {c.error_known === false ? "xato noma'lum (kamida 5 nuqta)" : `${(c.error_m * 100).toFixed(1)} sm`}
          </Badge>
        ))}
      </div>
      {camera && (
        <Workspace
          key={`${camera}-${plane}`}
          camera={camera}
          plane={plane}
          plan={plan}
          existing={(cals.data ?? []).find((c) => c.camera_id === camera && c.plane === plane)}
          admin={admin}
          till={cams.data?.find((c) => c.id === camera)?.till ?? null}
        />
      )}
    </div>
  )
}

function Workspace({ camera, plane, plan, existing, admin, till }: { camera: string; plane: 'floor' | 'desk'; plan: Floorplan; existing?: Calibration; admin: boolean; till: number | null }) {
  const qc = useQueryClient()
  const [pairs, setPairs] = useState<Pair[]>(() => existing ? existing.image_points.map((p, i) => ({ img: p, plan: existing.plan_points[i] })) : [])
  const [stamp, setStamp] = useState(0)
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [imgErr, setImgErr] = useState(false)
  const left = useWidth<HTMLDivElement>()
  const right = useWidth<HTMLDivElement>()
  const desk = plan.data.desks.find((d) => d.till === till) ?? plan.data.desks[0]
  const planeHeight = plane === 'desk' ? (desk?.height ?? 0.75) : 0

  useEffect(() => {
    if (!admin) return
    const i = new window.Image()
    i.onload = () => { setImg(i); setImgErr(false) }
    i.onerror = () => setImgErr(true)
    i.src = `/api/cameras/${camera}/snapshot${stamp ? `?refresh=1&t=${stamp}` : ''}`
  }, [camera, stamp, admin])

  const complete = pairs.filter((p): p is Required<Pair> => !!p.img && !!p.plan)
  const body = { image_points: complete.map((p) => p.img), plan_points: complete.map((p) => p.plan), plane_height_m: planeHeight, image_size: img ? [img.width, img.height] : null }

  const preview = useQuery({
    queryKey: ['cal-preview', camera, plane, JSON.stringify(body.image_points), JSON.stringify(body.plan_points)],
    queryFn: () => api<Calibration>('/api/calibrations/preview', { json: body }),
    enabled: admin && complete.length >= 4,
    retry: false,
  })
  const H = preview.data?.homography ?? existing?.homography
  const Hinv = useMemo(() => (H ? inv3(H) : null), [H])

  const save = useMutation({
    mutationFn: () => api<Calibration>(`/api/calibrations/${camera}/${plane}`, { method: 'PUT', json: body }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['calibrations'] })
      qc.invalidateQueries({ queryKey: ['zones', camera] })
    },
  })
  const del = useMutation({
    mutationFn: () => api(`/api/calibrations/${camera}/${plane}`, { method: 'DELETE' }),
    onSuccess: () => {
      setPairs([])
      qc.invalidateQueries({ queryKey: ['calibrations'] })
    },
  })

  function addPoint(kind: 'img' | 'plan', pt: Pt) {
    setPairs((ps) => {
      const i = ps.findIndex((p) => !p[kind])
      if (i >= 0) return ps.map((p, k) => (k === i ? { ...p, [kind]: pt } : p))
      return [...ps, { [kind]: pt }]
    })
  }

  // Kadr ustiga chizmani proyeksiya qilish: 1 m to'r va stol burchaklari (tekshirish uchun)
  const iw = left.w
  const ih = img ? (iw * img.height) / img.width : (iw * 9) / 16
  const overlay: number[][] = []
  if (Hinv) {
    const { width: W, height: Hh } = plan.data.room
    const seg = (a: Pt, b: Pt) => {
      const pts: number[] = []
      for (let t = 0; t <= 20; t++) {
        const q = project(Hinv, [a[0] + ((b[0] - a[0]) * t) / 20, a[1] + ((b[1] - a[1]) * t) / 20])
        if (q && q[0] > -0.5 && q[0] < 1.5 && q[1] > -0.5 && q[1] < 1.5) pts.push(q[0] * iw, q[1] * ih)
      }
      if (pts.length >= 4) overlay.push(pts)
    }
    for (let x = 0; x <= W; x++) seg([x, 0], [x, Hh])
    for (let y = 0; y <= Hh; y++) seg([0, y], [W, y])
  }
  const deskOverlay = Hinv && desk ? deskCorners(desk).map((p) => project(Hinv, p)) : null

  const errs = preview.data?.per_point_m

  return (
    <div className="space-y-4">
      <p className="text-sm text-zinc-500">
        Kadrda va chizmada bir xil joyni ketma-ket bosing (masalan stol burchaklari, pol plitkalari, devor burchaklari). Kamida 4 juft, aniqroq xato uchun 6+ juft, kadr bo'ylab yoyilgan bo'lsin.
        {plane === 'desk' && ` Stol tekisligi: nuqtalar stol yuzasida (${planeHeight} m).`} Chizma koordinatalarini o'lchab, jadvalda aniq kiriting.
      </p>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="overflow-hidden">
          <div className="flex items-center justify-between border-b border-zinc-200 px-3 py-2 text-sm dark:border-zinc-800">
            <span>Kamera kadri</span>
            {admin && <Button variant="ghost" className="h-7 px-2" onClick={() => setStamp(Date.now())}><RefreshCw className="size-4" /></Button>}
          </div>
          <div ref={left.ref} className="relative bg-zinc-100 dark:bg-zinc-800" style={{ height: ih }}>
            {!admin && <div className="absolute inset-0 flex items-center justify-center text-xs text-zinc-500">Kadr faqat admin uchun</div>}
            {imgErr && <div className="absolute inset-0 flex items-center justify-center text-xs text-red-600">Kadr olinmadi</div>}
            <Stage
              width={iw}
              height={ih}
              onClick={(e) => {
                if (!admin) return
                const p = e.target.getStage()?.getPointerPosition()
                if (p) addPoint('img', [Math.round((p.x / iw) * 1e5) / 1e5, Math.round((p.y / ih) * 1e5) / 1e5])
              }}
            >
              <Layer>
                {img && <KImage image={img} width={iw} height={ih} listening={false} />}
                {overlay.map((pts, i) => <Line key={i} points={pts} stroke="rgba(14,165,233,0.8)" strokeWidth={1} listening={false} />)}
                {deskOverlay && deskOverlay.every(Boolean) && (
                  <Line points={deskOverlay.flatMap((p) => [p![0] * iw, p![1] * ih])} closed stroke="#f59e0b" strokeWidth={2} listening={false} />
                )}
                {pairs.map((p, i) =>
                  p.img ? (
                    <Group key={i} x={p.img[0] * iw} y={p.img[1] * ih} listening={false}>
                      <Circle radius={8} fill={errs && errs[i] > 0.15 ? '#ef4444' : '#10b981'} stroke="#fff" strokeWidth={2} />
                      <Text x={-4} y={-5} text={String(i + 1)} fontSize={10} fill="#fff" fontStyle="bold" />
                    </Group>
                  ) : null,
                )}
              </Layer>
            </Stage>
          </div>
        </Card>
        <Card className="overflow-hidden">
          <div className="border-b border-zinc-200 px-3 py-2 text-sm dark:border-zinc-800">Chizma (metr)</div>
          <div ref={right.ref} className="p-2">
            <PlanCanvas
              data={plan.data}
              width={right.w - 16}
              dark={isDark()}
              highlightCamera={camera}
              onPlanClick={admin ? (pt) => addPoint('plan', pt) : undefined}
              markers={pairs.flatMap((p, i) => (p.plan ? [{ pt: p.plan, label: String(i + 1), color: errs && errs[i] > 0.15 ? '#ef4444' : '#10b981' }] : []))}
            />
          </div>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1fr_20rem]">
        <Card className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
              <tr>
                <th className="px-3 py-2">#</th>
                <th className="px-3 py-2">Kadr (x, y)</th>
                <th className="px-3 py-2">Chizma x, m</th>
                <th className="px-3 py-2">Chizma y, m</th>
                <th className="px-3 py-2">Xato</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {pairs.length === 0 && (
                <tr><td colSpan={6} className="px-3 py-6 text-center text-zinc-500">Hali nuqta yo'q</td></tr>
              )}
              {pairs.map((p, i) => (
                <tr key={i} className="border-b border-zinc-100 last:border-0 dark:border-zinc-800">
                  <td className="px-3 py-1.5 font-medium">{i + 1}</td>
                  <td className="px-3 py-1.5 font-mono text-xs">{p.img ? `${(p.img[0] * 100).toFixed(1)}%, ${(p.img[1] * 100).toFixed(1)}%` : <span className="text-amber-600">kadrda bosing</span>}</td>
                  {[0, 1].map((k) => (
                    <td key={k} className="px-3 py-1.5">
                      <Input
                        className="h-8 w-24"
                        type="number"
                        step={0.01}
                        disabled={!admin}
                        value={p.plan ? p.plan[k] : ''}
                        placeholder="—"
                        onChange={(e) =>
                          setPairs((ps) => ps.map((q, j) => {
                            if (j !== i) return q
                            const base: Pt = q.plan ?? [0, 0]
                            const next: Pt = k === 0 ? [Number(e.target.value), base[1]] : [base[0], Number(e.target.value)]
                            return { ...q, plan: next }
                          }))
                        }
                      />
                    </td>
                  ))}
                  <td className="px-3 py-1.5 text-xs">{errs && errs[i] !== undefined ? `${(errs[i] * 100).toFixed(1)} sm` : '—'}</td>
                  <td className="px-3 py-1.5">
                    {admin && (
                      <Button variant="ghost" className="h-7 px-2" onClick={() => setPairs((ps) => ps.filter((_, j) => j !== i))}>
                        <Trash2 className="size-4" />
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card className="space-y-3 p-4 text-sm">
          <div className="font-medium">Natija</div>
          {complete.length < 4 ? (
            <p className="text-zinc-500">{4 - complete.length} ta juft nuqta yetishmaydi</p>
          ) : preview.isError ? (
            <Alert tone="red">{preview.error.message}</Alert>
          ) : preview.data ? (
            <>
              <div className="flex justify-between">
                <span className="text-zinc-500">O'rtacha xato</span>
                <Badge tone={preview.data.ok ? 'green' : 'red'}>{preview.data.error_known === false ? "noma'lum: kamida 5 nuqta kerak" : `${(preview.data.error_m * 100).toFixed(1)} sm`}</Badge>
              </div>
              <div className="flex justify-between"><span className="text-zinc-500">Eng katta xato</span><span>{((preview.data.max_error_m ?? 0) * 100).toFixed(1)} sm</span></div>
              <p className="text-xs text-zinc-500">
                {preview.data.method === 'loo'
                  ? "Har nuqta qolganlari bo'yicha tekshirildi (maqsad ≤15 sm)."
                  : "4 nuqtada xato har doim 0: aniq baho uchun yana nuqtalar qo'shing."}
              </p>
            </>
          ) : (
            <Loading label="Hisoblanmoqda..." />
          )}
          {existing && <p className="text-xs text-zinc-500">Saqlangan: {(existing.error_m * 100).toFixed(1)} sm</p>}
          {admin && (
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => save.mutate()} loading={save.isPending} disabled={complete.length < 4 || preview.isError}>
                <Save className="size-4" /> Saqlash
              </Button>
              {existing && (
                <Button variant="ghost" className="text-red-600" onClick={() => del.mutate()} loading={del.isPending}>
                  O'chirish
                </Button>
              )}
            </div>
          )}
          {save.isError && <Alert tone="red">{save.error.message}</Alert>}
          {save.isSuccess && (
            <p className="text-xs text-emerald-600">
              Saqlandi. Avtomatik zonalar: <Link className="underline" to={`/cameras/${camera}/zones`}>zonalar sahifasi</Link>
            </p>
          )}
        </Card>
      </div>
    </div>
  )
}
