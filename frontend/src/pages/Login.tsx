import { useState, type FormEvent } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'
import { ScanFace } from 'lucide-react'
import { api, type Me } from '@/api/client'
import { Alert, Button, Card, Input, Label } from '@/components/ui'
import { useMe } from '@/hooks/auth'

export default function Login() {
  const { data: me } = useMe()
  const qc = useQueryClient()
  const nav = useNavigate()
  const loc = useLocation()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const next = (loc.state as { from?: string } | null)?.from ?? '/'

  if (me) return <Navigate to={next} replace />

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      const m = await api<Me>('/api/auth/login', { json: { username, password } })
      qc.setQueryData(['me'], m)
      nav(next, { replace: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Xatolik')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-svh items-center justify-center p-4">
      <Card className="w-full max-w-sm p-6">
        <div className="mb-6 flex items-center gap-2 text-lg font-semibold">
          <ScanFace className="size-6" /> Kassa nazorati
        </div>
        <form onSubmit={submit} className="space-y-4">
          <label className="block">
            <Label>Login</Label>
            <Input autoFocus autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} />
          </label>
          <label className="block">
            <Label>Parol</Label>
            <Input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>
          {error && <Alert tone="red">{error}</Alert>}
          <Button type="submit" className="w-full" loading={busy} disabled={!username || !password}>
            Kirish
          </Button>
        </form>
      </Card>
    </div>
  )
}
