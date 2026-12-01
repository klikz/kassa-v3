// Xona chizmasini chizadigan umumiy komponent (muharrir va kalibrovka uchun).
import { Fragment } from 'react'
import { Circle, Group, Layer, Line, Rect, Stage, Text } from 'react-konva'
import type Konva from 'konva'
import type { Coverage, FloorplanData } from '@/api/client'
import { deskCorners, deskSides, doorZone, fovWedge, round2, type Pt } from '@/lib/plan'

export type Selection =
  | { kind: 'desk' | 'door' | 'column' | 'wall' | 'camera'; index: number }
  | null

interface Props {
  data: FloorplanData
  width: number
  coverage?: Coverage | null
  selected?: Selection
  onSelect?: (s: Selection) => void
  onChange?: (d: FloorplanData) => void
  editable?: boolean
  markers?: { pt: Pt; label: string; color?: string }[]
  onPlanClick?: (pt: Pt) => void
  highlightCamera?: string
  dark?: boolean
}

const covColor = (n: number) => (n === 0 ? 'rgba(239,68,68,0.35)' : n === 1 ? 'rgba(245,158,11,0.18)' : 'rgba(16,185,129,0.12)')

export default function PlanCanvas({
  data, width, coverage, selected, onSelect, onChange, editable, markers, onPlanClick, highlightCamera, dark,
}: Props) {
  const pad = 16
  const s = (width - pad * 2) / data.room.width // px / metr
  const height = data.room.height * s + pad * 2
  const P = (x: number, y: number) => [pad + x * s, pad + y * s]
  const flat = (pts: Pt[]) => pts.flatMap(([x, y]) => P(x, y))
  const toM = (px: number, py: number): Pt => [round2((px - pad) / s), round2((py - pad) / s)]
  const ink = dark ? '#e4e4e7' : '#18181b'
  const muted = dark ? '#3f3f46' : '#e4e4e7'
  const isSel = (kind: string, i: number) => selected?.kind === kind && selected.index === i

  function update(fn: (d: FloorplanData) => void) {
    const copy = structuredClone(data)
    fn(copy)
    onChange?.(copy)
  }

  function onStageClick(e: Konva.KonvaEventObject<MouseEvent | TouchEvent>) {
    const pos = e.target.getStage()?.getPointerPosition()
    if (!pos) return
    if (onPlanClick) {
      onPlanClick(toM(pos.x, pos.y))
      return
    }
    if (e.target === e.target.getStage() || e.target.name() === 'bg') onSelect?.(null)
  }

  // nuqta qo'yish rejimida (kalibrovka) obyektlar bosishni ushlab qolmaydi: stol, kassir va
  // mijoz joyi ustidagi bosish ham sahnaga yetib boradi
  const pick = (sel: Selection) => (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (onPlanClick) return
    e.cancelBubble = true
    onSelect?.(sel)
  }

  const grid: number[][] = []
  for (let x = 0; x <= data.room.width; x++) grid.push([...P(x, 0), ...P(x, data.room.height)])
  for (let y = 0; y <= data.room.height; y++) grid.push([...P(0, y), ...P(data.room.width, y)])

  return (
    <Stage width={width} height={height} onClick={onStageClick} onTap={onStageClick}>
      <Layer>
        <Rect name="bg" x={0} y={0} width={width} height={height} fill="transparent" />
        {coverage &&
          coverage.grid.map((row, yi) =>
            row.map((n, xi) => {
              const [x, y] = P(xi * coverage.cell_w, yi * coverage.cell_h)
              return (
                <Rect key={`${xi}-${yi}`} x={x} y={y} width={coverage.cell_w * s + 0.5} height={coverage.cell_h * s + 0.5} fill={covColor(n)} listening={false} />
              )
            }),
          )}
        {grid.map((g, i) => (
          <Line key={`g${i}`} points={g} stroke={muted} strokeWidth={1} listening={false} />
        ))}
        <Rect x={pad} y={pad} width={data.room.width * s} height={data.room.height * s} stroke={ink} strokeWidth={3} listening={false} />
        <Text x={pad + 4} y={pad + data.room.height * s + 2} text={`${data.room.width} × ${data.room.height} m`} fontSize={11} fill="#71717a" listening={false} />

        {data.cameras.map((c, i) => {
          const hl = highlightCamera === c.camera_id || isSel('camera', i)
          return (
            <Line
              key={`fov${i}`}
              points={flat(fovWedge(c.x, c.y, c.yaw, c.fov, c.range))}
              closed
              fill={hl ? 'rgba(14,165,233,0.18)' : 'rgba(14,165,233,0.06)'}
              stroke={hl ? '#0ea5e9' : 'rgba(14,165,233,0.4)'}
              strokeWidth={1}
              listening={false}
            />
          )
        })}

        {data.walls.map((w, i) => (
          <Line key={`w${i}`} points={[...P(w.x1, w.y1), ...P(w.x2, w.y2)]} stroke={isSel('wall', i) ? '#0ea5e9' : ink} strokeWidth={5} hitStrokeWidth={14} onClick={pick({ kind: 'wall', index: i })} />
        ))}

        {data.columns.map((c, i) => {
          const [x, y] = P(c.x, c.y)
          return (
            <Rect
              key={`c${i}`} x={x} y={y} width={c.w * s} height={c.h * s}
              fill={dark ? '#52525b' : '#a1a1aa'} stroke={isSel('column', i) ? '#0ea5e9' : undefined} strokeWidth={3}
              draggable={editable}
              onClick={pick({ kind: 'column', index: i })}
              onDragEnd={(e) => update((d) => { const [mx, my] = toM(e.target.x(), e.target.y()); d.columns[i].x = mx; d.columns[i].y = my })}
            />
          )
        })}

        {data.doors.map((door, i) => (
          <Group key={`d${i}`} onClick={pick({ kind: 'door', index: i })}>
            <Line points={flat(doorZone(door, data.room))} closed fill="rgba(139,92,246,0.15)" stroke="rgba(139,92,246,0.5)" dash={[4, 3]} />
            <Line points={[...P(door.x1, door.y1), ...P(door.x2, door.y2)]} stroke={isSel('door', i) ? '#0ea5e9' : door.kind === 'customer' ? '#8b5cf6' : '#a855f7'} strokeWidth={8} hitStrokeWidth={16} />
            <Text x={P(door.x1, door.y1)[0] + 4} y={P(door.x1, door.y1)[1] + 6} text={door.kind === 'customer' ? 'Mijoz eshigi' : 'Xodim eshigi'} fontSize={11} fill="#8b5cf6" listening={false} />
          </Group>
        ))}

        {data.desks.map((d, i) => {
          const sides = deskSides(d)
          return (
            <Group
              key={`k${i}`}
              draggable={editable}
              onClick={pick({ kind: 'desk', index: i })}
              onDragEnd={(e) => {
                const dx = e.target.x() / s
                const dy = e.target.y() / s
                e.target.position({ x: 0, y: 0 })
                update((fp) => { fp.desks[i].x = round2(fp.desks[i].x + dx); fp.desks[i].y = round2(fp.desks[i].y + dy) })
              }}
            >
              <Line points={flat(sides.cashier)} closed fill="rgba(14,165,233,0.18)" />
              <Line points={flat(sides.customer)} closed fill="rgba(16,185,129,0.18)" />
              <Line points={flat(deskCorners(d))} closed fill={dark ? '#78716c' : '#d6b88a'} stroke={isSel('desk', i) ? '#0ea5e9' : '#a16207'} strokeWidth={isSel('desk', i) ? 3 : 1.5} />
              <Text x={P(d.x, d.y)[0] - 22} y={P(d.x, d.y)[1] - 6} text={`${d.till}-kassa`} fontSize={12} fontStyle="bold" fill={ink} listening={false} />
              <Text {...(() => { const c = sides.cashier.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4], [0, 0]); const [x, y] = P(c[0], c[1]); return { x: x - 18, y: y - 5 } })()} text="kassir" fontSize={10} fill="#0369a1" listening={false} />
              <Text {...(() => { const c = sides.customer.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4], [0, 0]); const [x, y] = P(c[0], c[1]); return { x: x - 16, y: y - 5 } })()} text="mijoz" fontSize={10} fill="#047857" listening={false} />
            </Group>
          )
        })}

        {data.cameras.map((c, i) => {
          const [x, y] = P(c.x, c.y)
          const a = (c.yaw * Math.PI) / 180
          const hl = highlightCamera === c.camera_id || isSel('camera', i)
          return (
            <Fragment key={`cam${i}`}>
              <Group
                x={x} y={y}
                draggable={editable}
                onClick={pick({ kind: 'camera', index: i })}
                onDragEnd={(e) => update((d) => { const [mx, my] = toM(e.target.x(), e.target.y()); d.cameras[i].x = mx; d.cameras[i].y = my })}
              >
                <Line points={[0, 0, Math.cos(a) * 22, Math.sin(a) * 22]} stroke="#0ea5e9" strokeWidth={3} />
                <Circle radius={8} fill={hl ? '#0ea5e9' : '#0284c7'} stroke="#fff" strokeWidth={2} />
                <Text x={10} y={-16} text={c.camera_id} fontSize={11} fill={ink} />
              </Group>
            </Fragment>
          )
        })}

        {markers?.map((m, i) => {
          const [x, y] = P(m.pt[0], m.pt[1])
          return (
            <Group key={`m${i}`} x={x} y={y} listening={false}>
              <Circle radius={7} fill={m.color ?? '#ef4444'} stroke="#fff" strokeWidth={2} />
              <Text x={-4} y={-5} text={m.label} fontSize={10} fill="#fff" fontStyle="bold" />
            </Group>
          )
        })}
      </Layer>
    </Stage>
  )
}
