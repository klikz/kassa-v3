import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import { Merge } from 'lucide-react'
import { api, faceUrl, personPath, personRoleLabel, type Person, type PersonDetail, type PersonRole } from '@/api/client'
import { FaceThumb } from '@/components/FaceThumb'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, Modal, PageHeader, Select } from '@/components/ui'

const ROLE_FILTERS: { value: string; label: string; roles: PersonRole[] }[] = [
  { value: '', label: 'Hammasi', roles: [] },
  { value: 'mehmon', label: 'Mehmonlar', roles: ['mehmon'] },
  { value: 'xodim', label: 'Xodimlar', roles: ['kassir', 'kassa_xodimi'] },
]

export default function Persons() {
  const isAdmin = useIsAdmin()
  const [params, setParams] = useSearchParams()
  const role = params.get('role') ?? ''
  const q = params.get('q') ?? ''
  const [selected, setSelected] = useState<number[]>([])
  const [merging, setMerging] = useState(false)
  const [preview, setPreview] = useState<Person | null>(null)
  const roles = ROLE_FILTERS.find((r) => r.value === role)?.roles ?? []
  const query = new URLSearchParams()
  roles.forEach((r) => query.append('role', r))
  if (q) query.set('q', q)
  const list = useQuery({ queryKey: ['persons', role, q], queryFn: () => api<Person[]>(`/api/persons?${query}`) })
  const set = (k: string, v: string) => {
    const n = new URLSearchParams(params)
    if (v) n.set(k, v)
    else n.delete(k)
    setParams(n, { replace: true })
  }
  const toggle = (id: number) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))
  const chosen = list.data?.filter((p) => selected.includes(p.id)) ?? []

  return (
    <>
      <PageHeader
        title="Shaxslar bazasi"
        description="Yuz bo'yicha avtomatik ochilgan mehmonlar va xodimlar. Bir odam ikki marta ochilgan bo'lsa, birlashtiring: sessiya va hodisalari ham ko'chadi."
        actions={isAdmin && (
          <Button disabled={selected.length < 2} onClick={() => setMerging(true)}>
            <Merge className="size-4" /> Birlashtirish{selected.length > 1 ? ` (${selected.length})` : ''}
          </Button>
        )}
      />
      <div className="mb-3 flex flex-wrap gap-2">
        <Select className="w-44" value={role} onChange={(e) => set('role', e.target.value)}>
          {ROLE_FILTERS.map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
        </Select>
        <Input className="w-64" placeholder="Ism yoki izoh bo'yicha qidirish" defaultValue={q}
          onChange={(e) => set('q', e.target.value.trim())} />
      </div>
      <Card className="flex flex-1 flex-col overflow-x-auto">
        {list.isPending ? (
          <Loading />
        ) : list.isError ? (
          <ErrorState error={list.error} onRetry={() => list.refetch()} />
        ) : list.data.length === 0 ? (
          <Empty title="Shaxs topilmadi">Mehmonlar tizim yuzini birinchi ko'rganda avtomatik ochiladi.</Empty>
        ) : (
          <table className="w-full text-sm">
            <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
              <tr>
                {isAdmin && <th className="w-8 px-4 py-2" />}
                <th className="px-4 py-2 font-medium">Rasm</th>
                <th className="px-4 py-2 font-medium">Ism</th>
                <th className="px-4 py-2 font-medium">Rol</th>
                <th className="px-4 py-2 font-medium">Yuzlar</th>
                <th className="px-4 py-2 font-medium">Birinchi ko'rilgan</th>
                <th className="px-4 py-2 font-medium">Oxirgi ko'rilgan</th>
              </tr>
            </thead>
            <tbody>
              {list.data.map((p) => (
                <tr key={p.id} className="border-b border-zinc-100 last:border-0 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-800/50">
                  {isAdmin && (
                    <td className="px-4 py-2">
                      <input type="checkbox" aria-label={`${p.name} tanlash`} checked={selected.includes(p.id)} onChange={() => toggle(p.id)} />
                    </td>
                  )}
                  <td className="px-4 py-2">
                    {p.photo_face_id ? (
                      <button type="button" className="block cursor-zoom-in" aria-label={`${p.name} rasmini ko'rish`} onClick={() => setPreview(p)}>
                        <FaceThumb person={p} />
                      </button>
                    ) : <FaceThumb person={p} />}
                  </td>
                  <td className="px-4 py-2 font-medium"><Link className="hover:underline" to={personPath(p)}>{p.name}</Link></td>
                  <td className="px-4 py-2">{p.role === 'mehmon' ? <Badge>{personRoleLabel[p.role]}</Badge> : <Badge tone="blue">{personRoleLabel[p.role]}</Badge>}</td>
                  <td className="px-4 py-2">{p.face_count}</td>
                  <td className="px-4 py-2 text-zinc-500">{p.first_seen_at ? fmtDate(p.first_seen_at) : '—'}</td>
                  <td className="px-4 py-2 text-zinc-500">{p.last_seen_at ? fmtDate(p.last_seen_at) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      {preview && <PhotoModal person={preview} onClose={() => setPreview(null)} />}
      {merging && <MergeModal persons={chosen} onClose={() => setMerging(false)} onDone={() => { setMerging(false); setSelected([]) }} />}
    </>
  )
}

// Katta rasm; shaxsning boshqa yuzlari pastda, bosib almashtiriladi.
function PhotoModal({ person, onClose }: { person: Person; onClose: () => void }) {
  const [face, setFace] = useState(person.photo_face_id!)
  const detail = useQuery({ queryKey: ['person', person.id], queryFn: () => api<PersonDetail>(`/api/persons/${person.id}`) })
  const faces = detail.data?.faces.filter((f) => f.has_image) ?? []
  return (
    <Modal open onClose={onClose} title={person.name}>
      <div className="space-y-3">
        <img src={faceUrl(person.id, face)} alt={person.name} className="aspect-square w-full rounded-md bg-zinc-100 object-contain dark:bg-zinc-800" />
        {detail.isError && <Alert tone="red">{detail.error.message}</Alert>}
        {faces.length > 1 && (
          <div className="grid max-h-40 grid-cols-6 gap-2 overflow-y-auto p-1">
            {faces.map((f) => (
              <button key={f.id} type="button" aria-label={`Yuz #${f.id}`} onClick={() => setFace(f.id)}
                className={`rounded-md ${f.id === face ? 'ring-2 ring-sky-600' : ''}`}>
                <img src={faceUrl(person.id, f.id)} alt="" loading="lazy" className="aspect-square w-full rounded-md object-cover" />
              </button>
            ))}
          </div>
        )}
        <div className="flex justify-end gap-2">
          <Link className="inline-flex h-9 items-center px-3 text-sm text-sky-600 hover:underline" to={personPath(person)}>Batafsil</Link>
          <Button variant="secondary" onClick={onClose}>Yopish</Button>
        </div>
      </div>
    </Modal>
  )
}

export function MergeModal({ persons, onClose, onDone }: { persons: Person[]; onClose: () => void; onDone: (p: PersonDetail) => void }) {
  const qc = useQueryClient()
  // asosiy: xodim bo'lsa o'sha, aks holda eng ko'p yuzi borlar
  const initial = [...persons].sort((a, b) => Number(b.role !== 'mehmon') - Number(a.role !== 'mehmon') || b.face_count - a.face_count)[0]
  const [target, setTarget] = useState(initial?.id)
  const m = useMutation({
    mutationFn: () => api<PersonDetail>(`/api/persons/${target}/merge`, { json: { source_ids: persons.filter((p) => p.id !== target).map((p) => p.id) } }),
    onSuccess: (d) => { qc.invalidateQueries({ queryKey: ['persons'] }); qc.invalidateQueries({ queryKey: ['person'] }); onDone(d) },
  })
  return (
    <Modal open onClose={onClose} title="Shaxslarni birlashtirish">
      <div className="space-y-3 text-sm">
        <p>Tanlangan {persons.length} ta yozuv bitta shaxsga birlashtiriladi. Yuzlar, sessiyalar va hodisalar asosiy shaxsga ko'chadi. Buni ortga qaytarib bo'lmaydi, lekin amal jurnalga yoziladi.</p>
        <label className="block">
          <Label>Asosiy shaxs (ismi qoladi)</Label>
          <Select value={target} onChange={(e) => setTarget(Number(e.target.value))}>
            {persons.map((p) => <option key={p.id} value={p.id}>{p.name} ({personRoleLabel[p.role]}, {p.face_count} ta yuz)</option>)}
          </Select>
        </label>
        {m.isError && <Alert tone="red">{m.error.message}</Alert>}
        <div className="flex justify-end gap-2">
          <Button variant="secondary" onClick={onClose}>Bekor</Button>
          <Button onClick={() => m.mutate()} loading={m.isPending}>Birlashtirish</Button>
        </div>
      </div>
    </Modal>
  )
}
