import { useState, type FormEvent } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Link, useNavigate } from 'react-router-dom'
import { Plus } from 'lucide-react'
import { api, personRoleLabel, type Person, type PersonDetail, type PersonRole } from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, Modal, PageHeader, Select } from '@/components/ui'

export default function Staff() {
  const isAdmin = useIsAdmin()
  const [creating, setCreating] = useState(false)
  const q = useQuery({
    queryKey: ['persons', 'staff'],
    queryFn: () => api<Person[]>('/api/persons?role=kassir&role=kassa_xodimi'),
  })
  return (
    <>
      <PageHeader
        title="Kassir va kassa xodimlari"
        description="Xodim yuzi kamida 5 rakursda ro'yxatga olinadi: old, chap, o'ng, yuqoridan (ko'zoynak taqsa, u bilan ham)"
        actions={isAdmin && <Button onClick={() => setCreating(true)}><Plus className="size-4" /> Yangi xodim</Button>}
      />
      <Card className="overflow-x-auto">
        {q.isPending ? (
          <Loading />
        ) : q.isError ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : q.data.length === 0 ? (
          <Empty title="Xodim yo'q">Yangi xodim qo'shib, yuzini ro'yxatga oling.</Empty>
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
      <CreateStaff open={creating} onClose={() => setCreating(false)} />
    </>
  )
}

function CreateStaff({ open, onClose }: { open: boolean; onClose: () => void }) {
  const nav = useNavigate()
  const [name, setName] = useState('')
  const [role, setRole] = useState<PersonRole>('kassir')
  const m = useMutation({
    mutationFn: () => api<PersonDetail>('/api/persons', { json: { name, role } }),
    onSuccess: (p) => nav(`/staff/${p.id}`),
  })
  function submit(e: FormEvent) {
    e.preventDefault()
    if (name.trim()) m.mutate()
  }
  return (
    <Modal open={open} onClose={onClose} title="Yangi xodim">
      <form className="space-y-3" onSubmit={submit}>
        <label className="block"><Label>Ism familiya</Label><Input autoFocus value={name} onChange={(e) => setName(e.target.value)} /></label>
        <label className="block">
          <Label>Rol</Label>
          <Select value={role} onChange={(e) => setRole(e.target.value as PersonRole)}>
            <option value="kassir">Kassir</option>
            <option value="kassa_xodimi">Kassa xodimi</option>
          </Select>
        </label>
        {m.isError && <Alert tone="red">{m.error.message}</Alert>}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="secondary" onClick={onClose}>Bekor</Button>
          <Button type="submit" loading={m.isPending} disabled={!name.trim()}>Yaratish</Button>
        </div>
      </form>
    </Modal>
  )
}
