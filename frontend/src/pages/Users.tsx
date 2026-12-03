import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import { Plus } from 'lucide-react'
import { api, roleLabel, type Connection, type Role, type User } from '@/api/client'
import { fmtDate } from '@/lib/utils'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, Modal, PageHeader, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'

export default function Users() {
  const [params, setParams] = useSearchParams()
  const q = params.get('q') ?? ''
  const role = params.get('role') ?? ''
  const [creating, setCreating] = useState(false)
  const isAdmin = useIsAdmin()
  const users = useQuery({ queryKey: ['users'], queryFn: () => api<User[]>('/api/users') })
  const conns = useQuery({ queryKey: ['connections'], queryFn: () => api<Connection[]>('/api/users/connections'), refetchInterval: 15_000 })
  const online = new Set((conns.data ?? []).filter((c) => c.online).map((c) => c.user_id))

  function setFilter(key: string, value: string) {
    const p = new URLSearchParams(params)
    if (value) p.set(key, value)
    else p.delete(key)
    setParams(p, { replace: true })
  }

  const rows = (users.data ?? []).filter(
    (u) =>
      (!role || u.role === role) &&
      (!q || `${u.username} ${u.full_name}`.toLowerCase().includes(q.toLowerCase())),
  )

  return (
    <>
      <PageHeader
        title="Foydalanuvchilar"
        description="Panelga kiruvchi profillar va ularning rollari"
        actions={isAdmin &&
          <Button onClick={() => setCreating(true)}>
            <Plus className="size-4" /> Yangi
          </Button>
        }
      />
      <div className="mb-4 flex flex-wrap gap-2">
        <Input className="max-w-xs" placeholder="Qidirish..." value={q} onChange={(e) => setFilter('q', e.target.value)} />
        <Select className="max-w-44" value={role} onChange={(e) => setFilter('role', e.target.value)}>
          <option value="">Barcha rollar</option>
          <option value="admin">Admin</option>
          <option value="kuzatuvchi">Kuzatuvchi</option>
        </Select>
      </div>
      <Card className="flex flex-1 flex-col overflow-x-auto">
        {users.isPending ? (
          <Loading />
        ) : users.isError ? (
          <ErrorState error={users.error} onRetry={() => users.refetch()} />
        ) : rows.length === 0 ? (
          <Empty title="Foydalanuvchi topilmadi" />
        ) : (
          <table className="w-full text-sm">
            <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
              <tr>
                <th className="px-4 py-2 font-medium">Login</th>
                <th className="px-4 py-2 font-medium">Ism</th>
                <th className="px-4 py-2 font-medium">Rol</th>
                <th className="px-4 py-2 font-medium">Holat</th>
                <th className="px-4 py-2 font-medium">Oxirgi kirish</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((u) => (
                <tr key={u.id} className="border-b border-zinc-100 last:border-0 hover:bg-zinc-50 dark:border-zinc-800 dark:hover:bg-zinc-800/50">
                  <td className="px-4 py-2 font-medium">
                    <Link className="hover:underline" to={`/users/${u.id}`}>
                      {u.username}
                    </Link>
                  </td>
                  <td className="px-4 py-2">{u.full_name || '—'}</td>
                  <td className="px-4 py-2">
                    <Badge tone={u.role === 'admin' ? 'blue' : 'zinc'}>{roleLabel[u.role]}</Badge>
                  </td>
                  <td className="px-4 py-2">
                    <span className="flex flex-wrap gap-1">
                      {u.is_active ? <Badge tone="green">Faol</Badge> : <Badge tone="red">O'chirilgan</Badge>}
                      {online.has(u.id) && <Badge tone="blue">Ulangan</Badge>}
                    </span>
                  </td>
                  <td className="px-4 py-2 text-zinc-500">{fmtDate(u.last_login_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      <Connections q={conns} />
      <CreateUser open={creating} onClose={() => setCreating(false)} />
    </>
  )
}

const ago = (s: string) => {
  const sec = Math.max(0, Math.round((Date.now() - new Date(s).getTime()) / 1000))
  return sec < 60 ? `${sec} s oldin` : sec < 3600 ? `${Math.floor(sec / 60)} daq oldin` : fmtDate(s)
}

// Panelga kirib turgan kompyuterlar: IP manzil, brauzer, oxirgi faollik.
function Connections({ q }: { q: { data?: Connection[]; isPending: boolean; isError: boolean; error: Error | null; refetch: () => unknown } }) {
  const rows = q.data ?? []
  const n = rows.filter((c) => c.online).length
  return (
    <Card className="mt-4 overflow-x-auto">
      <div className="flex items-baseline justify-between gap-2 border-b border-zinc-200 px-4 py-3 dark:border-zinc-800">
        <h2 className="font-semibold">Ulangan kompyuterlar</h2>
        <span className="text-xs text-zinc-500">hozir {n} ta · panel ochiq turgan brauzer 30 s da bir xabar beradi</span>
      </div>
      {q.isPending ? <Loading /> : q.isError ? <ErrorState error={q.error} onRetry={() => q.refetch()} /> : rows.length === 0 ? (
        <Empty title="Ulangan kompyuter yo'q" />
      ) : (
        <table className="w-full text-sm">
          <thead className="border-b border-zinc-200 text-left text-xs text-zinc-500 dark:border-zinc-800">
            <tr>
              <th className="px-4 py-2 font-medium">Holat</th>
              <th className="px-4 py-2 font-medium">IP manzil</th>
              <th className="px-4 py-2 font-medium">Foydalanuvchi</th>
              <th className="px-4 py-2 font-medium">Qurilma</th>
              <th className="px-4 py-2 font-medium">Oxirgi faollik</th>
              <th className="px-4 py-2 font-medium">Kirgan</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.id} className="border-b border-zinc-100 last:border-0 dark:border-zinc-800">
                <td className="px-4 py-2">{c.online ? <Badge tone="green">Ulangan</Badge> : <Badge tone="zinc">Faol emas</Badge>}</td>
                <td className="px-4 py-2 font-mono">
                  {c.ip || '—'}
                  {(c.ip === '127.0.0.1' || c.ip === '::1') && <span className="ml-1 font-sans text-xs text-zinc-500">(serverning o'zi)</span>}
                  {c.current && <span className="ml-1 font-sans text-xs text-sky-600">(siz)</span>}
                </td>
                <td className="px-4 py-2">
                  <Link className="hover:underline" to={`/users/${c.user_id}`}>{c.username}</Link>
                  {c.full_name && <span className="block text-xs text-zinc-500">{c.full_name}</span>}
                </td>
                <td className="px-4 py-2" title={c.agent}>{c.device}</td>
                <td className="px-4 py-2 text-zinc-500">{ago(c.last_seen_at)}</td>
                <td className="px-4 py-2 text-zinc-500">{fmtDate(c.login_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Card>
  )
}

function CreateUser({ open, onClose }: { open: boolean; onClose: () => void }) {
  const qc = useQueryClient()
  const [form, setForm] = useState({ username: '', full_name: '', password: '', role: 'kuzatuvchi' as Role })
  const m = useMutation({
    mutationFn: () => api<User>('/api/users', { json: form }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['users'] })
      setForm({ username: '', full_name: '', password: '', role: 'kuzatuvchi' })
      onClose()
    },
  })
  const submit = (e: FormEvent) => {
    e.preventDefault()
    m.mutate()
  }
  return (
    <Modal open={open} onClose={onClose} title="Yangi foydalanuvchi">
      <form onSubmit={submit} className="space-y-3">
        <label className="block">
          <Label hint="(3–64 belgi: harf, raqam, _ . -)">Login</Label>
          <Input value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} required />
        </label>
        <label className="block">
          <Label>Ism</Label>
          <Input value={form.full_name} onChange={(e) => setForm({ ...form, full_name: e.target.value })} />
        </label>
        <label className="block">
          <Label hint="(kamida 8 belgi)">Parol</Label>
          <Input type="password" autoComplete="new-password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} required minLength={8} />
        </label>
        <label className="block">
          <Label>Rol</Label>
          <Select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as Role })}>
            <option value="kuzatuvchi">Kuzatuvchi (faqat ko'rish)</option>
            <option value="admin">Admin</option>
          </Select>
        </label>
        {m.isError && <Alert tone="red">{m.error.message}</Alert>}
        <div className="flex justify-end gap-2 pt-2">
          <Button type="button" variant="secondary" onClick={onClose}>
            Bekor
          </Button>
          <Button type="submit" loading={m.isPending}>
            Yaratish
          </Button>
        </div>
      </form>
    </Modal>
  )
}
