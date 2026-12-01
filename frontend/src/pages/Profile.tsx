import { useState, type FormEvent } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { api, roleLabel } from '@/api/client'
import { Alert, Button, Card, Input, Label, PageHeader } from '@/components/ui'
import { useMe } from '@/hooks/auth'

export default function Profile() {
  const { data: me } = useMe()
  const qc = useQueryClient()
  const [form, setForm] = useState({ current_password: '', new_password: '', repeat: '' })
  const [done, setDone] = useState(false)
  const m = useMutation({
    mutationFn: () =>
      api('/api/auth/password', {
        json: { current_password: form.current_password, new_password: form.new_password },
      }),
    onSuccess: () => {
      setDone(true)
      setForm({ current_password: '', new_password: '', repeat: '' })
      qc.invalidateQueries({ queryKey: ['me'] })
    },
  })
  if (!me) return null
  const mismatch = form.repeat !== '' && form.repeat !== form.new_password

  return (
    <>
      <PageHeader title="Profil" />
      <div className="grid flex-1 gap-4 md:grid-cols-2">
        <Card className="p-5 text-sm">
          <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2">
            <dt className="text-zinc-500">Login</dt>
            <dd className="font-medium">{me.username}</dd>
            <dt className="text-zinc-500">Ism</dt>
            <dd>{me.full_name || '—'}</dd>
            <dt className="text-zinc-500">Rol</dt>
            <dd>{roleLabel[me.role]}</dd>
          </dl>
        </Card>
        <Card className="p-5">
          <h2 className="mb-4 font-semibold">Parolni o'zgartirish</h2>
          {me.role !== 'admin' ? (
            <p className="text-sm text-zinc-500">Kuzatuvchi parolni o'zgartira olmaydi. Parolni admin tiklaydi.</p>
          ) : (
            <form
              className="space-y-3"
              onSubmit={(e: FormEvent) => {
                e.preventDefault()
                m.mutate()
              }}
            >
              <label className="block">
                <Label>Joriy parol</Label>
                <Input type="password" autoComplete="current-password" value={form.current_password} onChange={(e) => setForm({ ...form, current_password: e.target.value })} required />
              </label>
              <label className="block">
                <Label hint="(kamida 8 belgi)">Yangi parol</Label>
                <Input type="password" autoComplete="new-password" value={form.new_password} onChange={(e) => setForm({ ...form, new_password: e.target.value })} minLength={8} required />
              </label>
              <label className="block">
                <Label>Yangi parol (takror)</Label>
                <Input type="password" autoComplete="new-password" value={form.repeat} onChange={(e) => setForm({ ...form, repeat: e.target.value })} required />
              </label>
              {mismatch && <Alert tone="red">Parollar mos emas</Alert>}
              {m.isError && <Alert tone="red">{m.error.message}</Alert>}
              {done && <div className="text-sm text-emerald-600">Parol o'zgartirildi</div>}
              <Button type="submit" loading={m.isPending} disabled={mismatch}>
                O'zgartirish
              </Button>
            </form>
          )}
        </Card>
      </div>
    </>
  )
}
