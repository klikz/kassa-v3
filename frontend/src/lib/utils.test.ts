import { describe, expect, it } from 'vitest'
import { cn } from './utils'

describe('cn', () => {
  it('birlashtiradi va ziddiyatli tailwind klasslarini hal qiladi', () => {
    const hidden = Math.random() > 2
    expect(cn('p-2', hidden && 'hidden', 'p-4')).toBe('p-4')
  })
})
