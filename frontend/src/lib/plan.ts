// Chizma geometriyasi (backend app/logic/floorplan.py bilan bir xil).
import type { Desk, Door, FloorplanData } from '@/api/client'

export type Pt = [number, number]

function transform(local: Pt[], d: Desk): Pt[] {
  const a = (d.rotation * Math.PI) / 180
  const c = Math.cos(a)
  const s = Math.sin(a)
  return local.map(([x, y]) => [x * c - y * s + d.x, x * s + y * c + d.y])
}

export function deskCorners(d: Desk): Pt[] {
  const hw = d.w / 2
  const hh = d.h / 2
  return transform([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], d)
}

export function deskSides(d: Desk): { cashier: Pt[]; customer: Pt[] } {
  const hw = d.w / 2
  const hh = d.h / 2
  const s = d.side_depth
  const top: Pt[] = [[-hw, -hh - s], [hw, -hh - s], [hw, -hh], [-hw, -hh]]
  const bottom: Pt[] = [[-hw, hh], [hw, hh], [hw, hh + s], [-hw, hh + s]]
  const [cashier, customer] = d.cashier_side === 'top' ? [top, bottom] : [bottom, top]
  return { cashier: transform(cashier, d), customer: transform(customer, d) }
}

export function doorZone(door: Door, room: FloorplanData['room']): Pt[] {
  const vx = door.x2 - door.x1
  const vy = door.y2 - door.y1
  const len = Math.hypot(vx, vy) || 1
  let nx = -vy / len
  let ny = vx / len
  const mx = (door.x1 + door.x2) / 2
  const my = (door.y1 + door.y2) / 2
  if ((room.width / 2 - mx) * nx + (room.height / 2 - my) * ny < 0) {
    nx = -nx
    ny = -ny
  }
  const k = door.depth
  return [
    [door.x1, door.y1],
    [door.x2, door.y2],
    [door.x2 + nx * k, door.y2 + ny * k],
    [door.x1 + nx * k, door.y1 + ny * k],
  ]
}

export function fovWedge(x: number, y: number, yaw: number, fov: number, range: number, steps = 24): Pt[] {
  const pts: Pt[] = [[x, y]]
  for (let i = 0; i <= steps; i++) {
    const a = ((yaw - fov / 2 + (fov * i) / steps) * Math.PI) / 180
    pts.push([x + Math.cos(a) * range, y + Math.sin(a) * range])
  }
  return pts
}

export const round2 = (v: number) => Math.round(v * 100) / 100
