import { Button } from '@/components/ui'

export function Pager({ total, offset, limit, onChange }: { total: number; offset: number; limit: number; onChange: (o: number) => void }) {
  if (total <= limit) return null
  return (
    <div className="flex items-center justify-end gap-2 p-3 text-sm text-zinc-500">
      {offset + 1}–{Math.min(offset + limit, total)} / {total}
      <Button variant="secondary" disabled={offset === 0} onClick={() => onChange(Math.max(offset - limit, 0))}>Oldingi</Button>
      <Button variant="secondary" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>Keyingi</Button>
    </div>
  )
}
