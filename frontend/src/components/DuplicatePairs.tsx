import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, faceUrl, personPath, personRoleLabel, type Person, type PersonDetail } from '@/api/client'
import { PhotoModal } from '@/components/PhotoModal'
import { useIsAdmin } from '@/hooks/auth'
import { Alert, Badge, Button, Card, Empty, ErrorState, Loading, Select } from '@/components/ui'

interface Pair { score: number; a: Person; b: Person }
interface Duplicates { total: number; pairs: Pair[] }

const LEVELS = [
  { value: '0.55', label: "Juda o'xshash" },
  { value: '0.5', label: "O'xshash" },
  { value: '0.45', label: "Kengroq (ko'proq juft)" },
]

// Yuzi o'xshash juftlar: admin "bir xil" (birlashtirish) yoki "boshqa" (qayta chiqmaydi) deydi.
export function DuplicatePairs() {
  const [level, setLevel] = useState('0.5')
  const [preview, setPreview] = useState<Person | null>(null)
  const list = useQuery({ queryKey: ['persons', 'duplicates', level], queryFn: () => api<Duplicates>(`/api/persons/duplicates?min_score=${level}`) })
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Select className="w-56" aria-label="O'xshashlik darajasi" value={level} onChange={(e) => setLevel(e.target.value)}>
          {LEVELS.map((l) => <option key={l.value} value={l.value}>{l.label}</option>)}
        </Select>
        {list.data && <span className="text-sm text-zinc-500">{list.data.total} ta juft</span>}
      </div>
      {list.isPending ? <Loading />
        : list.isError ? <ErrorState error={list.error} onRetry={() => list.refetch()} />
        : list.data.pairs.length === 0 ? <Empty title="O'xshash juft yo'q">Hamma juftlar ko'rib chiqilgan.</Empty>
        : (
          <div className="grid gap-3 lg:grid-cols-2">
            {list.data.pairs.map((p) => <PairCard key={`${p.a.id}-${p.b.id}`} pair={p} onPhoto={setPreview} />)}
          </div>
        )}
      {preview && <PhotoModal person={preview} onClose={() => setPreview(null)} />}
    </>
  )
}

function PairCard({ pair, onPhoto }: { pair: Pair; onPhoto: (p: Person) => void }) {
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const [swapped, setSwapped] = useState(false)
  const [main, other] = swapped ? [pair.b, pair.a] : [pair.a, pair.b]
  const done = () => Promise.all([qc.invalidateQueries({ queryKey: ['persons'] }), qc.invalidateQueries({ queryKey: ['person'] })])
  const same = useMutation({
    mutationFn: () => api<PersonDetail>(`/api/persons/${main.id}/merge`, { json: { source_ids: [other.id] } }),
    onSuccess: done,
  })
  const different = useMutation({
    mutationFn: () => api<void>('/api/persons/duplicates/distinct', { json: { a_id: main.id, b_id: other.id } }),
    onSuccess: done,
  })
  const busy = same.isPending || different.isPending
  const error = same.error ?? different.error
  return (
    <Card className="space-y-3 p-4 text-sm">
      <div className="grid grid-cols-2 gap-3">
        {[pair.a, pair.b].map((p) => (
          <div key={p.id} className="space-y-1">
            {p.photo_face_id && (
              <button type="button" className="block w-full cursor-zoom-in" aria-label={`${p.name} rasmini ko'rish`} onClick={() => onPhoto(p)}>
                <img src={faceUrl(p.id, p.photo_face_id)} alt={p.name} loading="lazy" className="aspect-square w-full rounded-md object-cover" />
              </button>
            )}
            <Link className="block font-medium hover:underline" to={personPath(p)}>{p.name}</Link>
            <div className="text-zinc-500">{personRoleLabel[p.role]}, {p.face_count} ta yuz</div>
            {p.note && <div className="truncate text-zinc-500" title={p.note}>{p.note}</div>}
            {isAdmin && (p.id === main.id
              ? <Badge tone="blue">Asosiy (ismi qoladi)</Badge>
              : <button type="button" className="text-sky-600 hover:underline" disabled={busy} onClick={() => setSwapped((s) => !s)}>Asosiy qilish</button>)}
          </div>
        ))}
      </div>
      <div className="text-zinc-500">O'xshashlik: {pair.score.toFixed(2)}</div>
      {error && <Alert tone="red">{error.message}</Alert>}
      {isAdmin && (
        <div className="flex justify-end gap-2">
          <Button variant="secondary" disabled={busy} loading={different.isPending} onClick={() => different.mutate()}>Boshqa-boshqa</Button>
          <Button disabled={busy} loading={same.isPending} onClick={() => same.mutate()}>Bir xil</Button>
        </div>
      )}
    </Card>
  )
}
