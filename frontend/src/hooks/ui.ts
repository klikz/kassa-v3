import { useEffect, useRef, useState } from 'react'

/** Elementning joriy enini kuzatadi (canvas o'lchami uchun). */
export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [w, setW] = useState(800)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return { ref, w }
}

export const isDark = () => document.documentElement.classList.contains('dark')

/** Oyna balandligi (o'zgarsa yangilanadi). */
export function useWindowHeight() {
  const [h, setH] = useState(() => window.innerHeight)
  useEffect(() => {
    const on = () => setH(window.innerHeight)
    window.addEventListener('resize', on)
    return () => window.removeEventListener('resize', on)
  }, [])
  return h
}

/** `aspect` (en / bo'y) nisbatli rasmning ekranga sig'adigan eni: konteyner enidan va oyna
 * balandligidan (`reserved` - sarlavha va tugmalar egallagan joy) oshmaydi. */
export function fitWidth(width: number, aspect: number, windowHeight: number, reserved: number, minHeight = 320) {
  return Math.min(width, Math.floor(Math.max(minHeight, windowHeight - reserved) * aspect))
}
