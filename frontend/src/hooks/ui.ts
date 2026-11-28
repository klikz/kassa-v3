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
