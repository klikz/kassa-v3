import { describe, expect, it } from 'vitest'
import { navFor } from './nav'

describe('navFor', () => {
  it('kuzatuvchi ham barcha sahifalarni ko`radi', () => {
    expect(navFor('kuzatuvchi')).toEqual(navFor('admin'))
    expect(navFor('kuzatuvchi').map((n) => n.to)).toContain('/audit')
  })
  it('kirmagan foydalanuvchiga menyu yo`q', () => {
    expect(navFor(undefined)).toEqual([])
  })
})
