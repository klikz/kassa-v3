import { describe, expect, it } from 'vitest'
import { navFor } from './nav'

describe('navFor', () => {
  it('kuzatuvchiga admin sahifalarini ko`rsatmaydi', () => {
    const paths = navFor('kuzatuvchi').map((n) => n.to)
    expect(paths).toContain('/live')
    expect(paths).not.toContain('/users')
    expect(paths).not.toContain('/cameras')
  })
  it('admin hammasini ko`radi', () => {
    expect(navFor('admin').map((n) => n.to)).toContain('/audit')
  })
})
