import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate } from 'react-router-dom'
import { Plus } from 'lucide-react'
import { api, personRoleLabel, type Person, type PersonDetail, type PersonRole } from '@/api/client'
import { FaceThumb } from '@/components/FaceThumb'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, Modal, PageHeader, Select } from '@/components/ui'

type StaffSuggestion = Person & { seat_seconds: number; seat_days: number }

export default function Staff() {
  const isAdmin = useIsAdmin()
  const [adding, setAdding] = useState<Person | true | null>(null)
  const q = useQuery({
    queryKey: ['persons', 'staff'],
    queryFn: () => api<Person[]>('/api/persons?role=kassir&role=kassa_xodimi'),
  })
  const hints = useQuery({
    queryKey: ['persons', 'staff-suggestions'],
    queryFn: () => api<StaffSuggestion[]>('/api/persons/staff-suggestions'),
  })
  return (
    <>
      <PageHeader
        title="Kassir va kassa xodimlari"
        description="Xodim shaxslar bazasidan tanlanadi. Yuzi kamida 5 rakursda ro'yxatga olinadi: old, chap, o'ng, yuqoridan (ko'zoynak taqsa, u bilan ham)"
        actions={isAdmin && <Button onClick={() => setAdding(true)}><Plus className="size-4" /> Xodim qo'shish</Button>}
      />
      {hints.data && hints.data.length > 0 && (
        <Card className="mb-4 p-4">
          <h2 className="text-sm font-semibold">Kassir bo'lishi mumkin</h2>
          <p className="mb-3 text-xs text-zinc-500">
            Oxirgi 7 kunda kassa stolining kassir tomonida uzoq turgan, lekin hali mehmon deb turgan shaxslar.
            Xodim bo'lsa belgilang: unga sessiya ochilmaydi va harakati mijoz hodisasi bo'lmaydi.
          </p>
          <ul className="space-y-1">
            {hints.data.map((p) => (
              <li key={p.id} className="flex items-center gap-3 text-sm">
                <FaceThumb person={p} />
                <span className="min-w-0 flex-1">
                  <Link className="font-medium hover:underline" to={`/persons/${p.id}`}>{p.name}</Link>
                  <span className="block text-zinc-500">
                    kassir joyida {Math.round(p.seat_seconds / 60)} daqiqa · {p.seat_days} kun
                  </span>
                </span>
                {isAdmin && <Button variant="secondary" onClick={() => setAdding(p)}>Xodim qilish</Button>}
              </li>
            ))}
          </ul>
        </Card>
      )}
      <Card className="flex flex-1 flex-col overflow-x-auto">
        {q.isPending ? (
          <Loading />
        ) : q.isError ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : q.data.length === 0 ? (
          <Empty title="Xodim yo'q">"Xodim qo'shish" orqali shaxslar bazasidan tanlang.</Empty>
        ) : (
          <table className="w-full text-sm">
            <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
              <tr>
                <th className="px-4 py-2 font-medium">Ism</th>
                <th className="px-4 py-2 font-medium">Rol</th>
                <th className="px-4 py-2 font-medium">Yuzlar</th>
                <th className="px-4 py-2 font-medium">Ro'yxatga olish</th>
                <th className="px-4 py-2 font-medium">Oxirgi ko'rilgan</th>
              </tr>
            </thead>
            <tbody>
              {q.data.map((p) => (
                <tr key={p.id} className="border-b border-zinc-100 last:border-0 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-800/50">
                  <td className="px-4 py-2 font-medium"><Link className="hover:underline" to={`/staff/${p.id}`}>{p.name}</Link></td>
                  <td className="px-4 py-2">{personRoleLabel[p.role]}</td>
                  <td className="px-4 py-2">{p.face_count}</td>
                  <td className="px-4 py-2">{p.enrollment_complete ? <Badge tone="green">To'liq</Badge> : <Badge tone="amber">To'liq emas</Badge>}</td>
                  <td className="px-4 py-2 text-zinc-500">{p.last_seen_at ? fmtDate(p.last_seen_at) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      {adding && <AddStaff initial={adding === true ? null : adding} onClose={() => setAdding(null)} />}
    </>
  )
}

// Xodim shaxslar bazasidan tanlanadi: tanlangan mehmonga ism va rol beriladi (yuzlari,
// sessiya va hodisalari o'zida qoladi).
function AddStaff({ initial, onClose }: { initial: Person | null; onClose: () => void }) {
  const nav = useNavigate()
  const qc = useQueryClient()
  const [search, setSearch] = useState('')
  const [picked, setPicked] = useState<Person | null>(initial)
  const [name, setName] = useState(initial && !initial.name.startsWith('Mehmon #') ? initial.name : '')
  const [role, setRole] = useState<PersonRole>('kassir')
  const guests = useQuery({
    queryKey: ['persons', 'guests', search],
    queryFn: () => api<Person[]>(`/api/persons?role=mehmon&limit=500&q=${encodeURIComponent(search)}`),
  })
  const m = useMutation({
    mutationFn: (id: number) => api<PersonDetail>(`/api/persons/${id}`, { method: 'PATCH', json: { name: name.trim(), role } }),
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ['persons'] })
      qc.invalidateQueries({ queryKey: ['person'] })
      nav(`/staff/${p.id}`)
    },
  })
  function submit(e: FormEvent) {
    e.preventDefault()
    if (picked && name.trim()) m.mutate(picked.id)
  }
  return (
    <Modal open onClose={onClose} title="Xodim qo'shish">
      <form className="space-y-3" onSubmit={submit}>
        {picked ? (
          <>
            <div className="flex items-center gap-3 text-sm">
              <FaceThumb person={picked} />
              <div className="min-w-0 flex-1"><b>{picked.name}</b><div className="text-zinc-500">{picked.face_count} ta yuz</div></div>
              <Button type="button" variant="ghost" onClick={() => { setPicked(null); m.reset() }}>Boshqasini tanlash</Button>
            </div>
            <label className="block"><Label>Ism familiya</Label><Input autoFocus value={name} onChange={(e) => setName(e.target.value)} /></label>
            <label className="block">
              <Label>Rol</Label>
              <Select value={role} onChange={(e) => setRole(e.target.value as PersonRole)}>
                <option value="kassir">Kassir</option>
                <option value="kassa_xodimi">Kassa xodimi</option>
              </Select>
            </label>
          </>
        ) : (
          <>
            <Input autoFocus aria-label="Shaxs qidirish" placeholder="Qidirish: masalan Mehmon #12" value={search} onChange={(e) => setSearch(e.target.value)} />
            {guests.isPending ? <Loading /> : guests.isError ? <ErrorState error={guests.error} onRetry={() => guests.refetch()} />
              : guests.data.length === 0 ? (
                <p className="text-sm text-zinc-500">Shaxs topilmadi. Xodim kamera oldiga chiqsa, tizim uni shaxslar bazasiga o'zi qo'shadi.</p>
              ) : (
                <ul className="max-h-[50vh] space-y-1 overflow-y-auto">
                  {guests.data.map((p) => (
                    <li key={p.id}>
                      <button type="button" className="flex w-full items-center gap-3 rounded-md p-1.5 text-left text-sm hover:bg-zinc-100 dark:hover:bg-zinc-800"
                        onClick={() => { setPicked(p); setName(p.name.startsWith('Mehmon #') ? '' : p.name) }}>
                        <FaceThumb person={p} />
                        <span><b>{p.name}</b><span className="block text-zinc-500">{p.face_count} ta yuz{p.last_seen_at ? ` · ${fmtDate(p.last_seen_at)}` : ''}</span></span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
          </>
        )}
        {m.isError && <Alert tone="red">{m.error.message}</Alert>}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="secondary" onClick={onClose}>Bekor</Button>
          {picked && <Button type="submit" loading={m.isPending} disabled={!name.trim()}>Xodim qilish</Button>}
        </div>
      </form>
    </Modal>
  )
}
