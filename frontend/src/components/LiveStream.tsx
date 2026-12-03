import { useEffect, useState } from 'react'
import { cn } from '@/lib/utils'

const FRAME_MS = 100 // ~10 kadr/s: `vision` jonli kadrni shundan tez tayyorlamaydi
const HIDDEN_MS = 1000 // vkladka ko'rinmayotganda so'ralmaydi
const RETRY_MS = 2000

// Kameraning jonli kadri (kadrlarni `vision` tayyorlaydi). MJPEG emas: kadr navbatma-navbat qisqa
// so'rov bilan olinadi, shuning uchun brauzer ulanishi band turmaydi va boshqa sahifalar qotmaydi.
export function LiveStream({ camId, className }: { camId: string; className?: string }) {
  const [src, setSrc] = useState<string>()
  useEffect(() => {
    let stop = false
    let url: string | undefined
    let tag = ''
    let timer: number | undefined
    const ctrl = new AbortController()
    const tick = async () => {
      const started = performance.now()
      let wait = FRAME_MS
      if (document.hidden) {
        wait = HIDDEN_MS
      } else {
        try {
          const res = await fetch(`/api/live/${encodeURIComponent(camId)}/frame?after=${tag}`, {
            signal: ctrl.signal, cache: 'no-store', credentials: 'same-origin',
          })
          if (res.status === 200) {
            tag = res.headers.get('ETag') ?? ''
            const next = URL.createObjectURL(await res.blob())
            if (stop) return URL.revokeObjectURL(next)
            if (url) URL.revokeObjectURL(url)
            url = next
            setSrc(next)
          } else if (res.status !== 204) {
            wait = RETRY_MS
          }
        } catch {
          if (stop) return
          wait = RETRY_MS
        }
      }
      if (!stop) timer = window.setTimeout(tick, Math.max(0, wait - (performance.now() - started)))
    }
    tick()
    return () => {
      stop = true
      ctrl.abort()
      window.clearTimeout(timer)
      if (url) URL.revokeObjectURL(url)
      setSrc(undefined)
    }
  }, [camId])
  const cls = cn('aspect-video w-full rounded-md bg-zinc-900 object-contain', className)
  return src ? <img src={src} alt={camId} className={cls} /> : <div role="img" aria-label={camId} className={cls} />
}
