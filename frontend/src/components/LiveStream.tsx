import { useState } from 'react'
import { cn } from '@/lib/utils'

// Kameraning jonli MJPEG oqimi (kadrlarni `vision` tayyorlaydi); uzilsa qayta ulanadi.
export function LiveStream({ camId, className }: { camId: string; className?: string }) {
  const [broken, setBroken] = useState(0)
  return (
    <img
      key={broken}
      src={`/api/live/${encodeURIComponent(camId)}/mjpeg?r=${broken}`}
      alt={camId}
      className={cn('aspect-video w-full rounded-md bg-zinc-900 object-contain', className)}
      onError={() => setTimeout(() => setBroken((n) => n + 1), 3000)}
    />
  )
}
