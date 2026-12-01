import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft } from 'lucide-react'
import { api, type Role, type User } from '@/api/client'
import { Alert, Button, Card, ErrorState, Input, Label, Loading, PageHeader, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'

export default function UserDetail() {
  const { id } = useParams()
  const user = useQuery({ queryKey: ['users', id], queryFn: () => api<User>(`/api/users/${id}`) })
  if (user.isPending) return <Loading />
  if (user.isError) return <ErrorState error={user.error} onRetry={() => user.refetch()} />
  return <Editor key={user.data.id} user={user.data} />
}

function Editor({ user }: { user: User }) {
  const qc = useQueryClient()
  const isAdmin = useIsAdmin()
  const [form, setForm] = useState({ full_name: user.full_name, role: user.role, is_active: user.is_active })
  const [pw, setPw] = useState('')
  const [saved, setSaved] = useState('')
  const save = useMutation({
    mutationFn: () => api<User>(`/api/users/${user.id}`, { method: 'PATCH', json: form }),
    onSuccess: (u) => {
      qc.setQueryData(['users', String(u.id)], u)
      qc.invalidateQueries({ queryKey: ['users'] })
      setSaved("Saqlandi")
    },
  })
  const reset = useMutation({
    mutationFn: () => api(`/api/users/${user.id}/password`, { json: { password: pw } }),
    onSuccess: () => {
      setPw('')
      setSaved("Parol tiklandi, foydalanuvchining barcha sessiyalari yopildi")
    },
  })

  return (
    <>
      <Link to="/users" className="self-start mb-3 inline-flex items-center gap-1 text-sm text-zinc-500 hover:underline">
        <ArrowLeft className="size-4" /> Foydalanuvchilar
      </Link>
      <PageHeader title={user.username} description={`Yaratilgan: ${fmtDate(user.created_at)} · Oxirgi kirish: ${fmtDate(user.last_login_at)}`} />
      {saved && (
        <div className="mb-4 rounded-md bg-emerald-50 px-3 py-2 text-sm text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300">{saved}</div>
      )}
      <fieldset disabled={!isAdmin} className="contents">
        <div className="grid flex-1 gap-4 md:grid-cols-2">
          <Card className="p-5">
            <h2 className="mb-4 font-semibold">Profil</h2>
            <form
              className="space-y-3"
              onSubmit={(e: FormEvent) => {
                e.preventDefault()
                save.mutate()
              }}
            >
              <label className="block">
                <Label>Ism</Label>
                <Input value={form.full_name} onChange={(e) => setForm({ ...form, full_name: e.target.value })} />
              </label>
              <label className="block">
                <Label>Rol</Label>
                <Select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as Role })}>
                  <option value="kuzatuvchi">Kuzatuvchi</option>
                  <option value="admin">Admin</option>
                </Select>
              </label>
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={form.is_active} onChange={(e) => setForm({ ...form, is_active: e.target.checked })} />
                Faol (o'chirilsa darhol tizimdan chiqariladi)
              </label>
              {save.isError && <Alert tone="red">{save.error.message}</Alert>}
              <Button type="submit" loading={save.isPending}>
                Saqlash
              </Button>
            </form>
          </Card>
          <Card className="p-5">
            <h2 className="mb-4 font-semibold">Parolni tiklash</h2>
            <form
              className="space-y-3"
              onSubmit={(e: FormEvent) => {
                e.preventDefault()
                reset.mutate()
              }}
            >
              <label className="block">
                <Label hint="(kamida 8 belgi)">Yangi parol</Label>
                <Input type="password" autoComplete="new-password" value={pw} onChange={(e) => setPw(e.target.value)} minLength={8} required />
              </label>
              {reset.isError && <Alert tone="red">{reset.error.message}</Alert>}
              <Button type="submit" variant="secondary" loading={reset.isPending}>
                Tiklash
              </Button>
            </form>
          </Card>
        </div>
      </fieldset>
    </>
  )
}
