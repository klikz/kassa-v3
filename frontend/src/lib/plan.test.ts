import { describe, expect, it } from 'vitest'
import { deskCorners, deskSides, doorZone } from './plan'

const desk = { id: 'd', till: 1, x: 2, y: 2, w: 2, h: 1, rotation: 0, height: 0.75, cashier_side: 'top' as const, side_depth: 0.5 }

describe('plan geometry', () => {
  it('stol burchaklari va tomonlari', () => {
    expect(deskCorners(desk)[0]).toEqual([1, 1.5])
    expect(Math.max(...deskSides(desk).cashier.map((p) => p[1]))).toBeCloseTo(1.5)
    expect(Math.min(...deskSides(desk).customer.map((p) => p[1]))).toBeCloseTo(2.5)
  })
  it('eshik zonasi xona ichiga qaraydi', () => {
    const z = doorZone({ id: 'e', kind: 'customer', x1: 3, y1: 0, x2: 4, y2: 0, depth: 1 }, { width: 8, height: 6 })
    expect(Math.max(...z.map((p) => p[1]))).toBeCloseTo(1)
  })
})
