import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Save, Send } from 'lucide-react'
import { api } from '@/api/client'
import { Alert, Badge, Button, Card, ErrorState, Input, Label, Loading, PageHeader } from '@/components/ui'

interface TelegramOut { enabled: boolean; chat_id: string; send_images: boolean; silent_mode: boolean; event_types: string[]; has_token: boolean; token_source: string }

const EVENT_TYPES: [string, string][] = [
  ['after_hours', 'Ishdan tashqari begona odam'],
  ['desk_take', 'Stoldan narsa olish (begona)'],
  ['desk_cross', 'Mijoz kassir tomoniga o`tdi'],
  ['money_transfer', 'Pul berish'],
  ['hand_contact', 'Qo`l kontakti'],
  ['handshake', 'Qo`l berib so`rashish'],
  ['camera_offline', 'Kamera uzildi'],
  ['camera_blocked', 'Kamera to`sildi'],
  ['camera_frozen', 'Kadr qotdi'],
  ['camera_moved', 'Kamera surildi'],
]

export default function Settings() {
  const q = useQuery({ queryKey: ['settings', 'telegram'], queryFn: () => api<TelegramOut>('/api/settings/telegram') })
  return (
    <>
      <PageHeader title="Sozlamalar" />
      {q.isPending ? <Loading /> : q.isError ? <ErrorState error={q.error} onRetry={() => q.refetch()} /> : <Telegram data={q.data} />}
      <Card className="mt-4 p-4 text-sm text-zinc-500">Saqlash muddati va aniqlash chegaralari: T2.12 da qo'shiladi.</Card>
    </>
  )
}

function Telegram({ data }: { data: TelegramOut }) {
  const qc = useQueryClient()
  const [f, setF] = useState({ ...data })
  const [token, setToken] = useState('')
  const save = useMutation({
    mutationFn: () => api<TelegramOut>('/api/settings/telegram', { method: 'PUT', json: { ...f, bot_token: token ? token : undefined } }),
    onSuccess: (d) => { qc.setQueryData(['settings', 'telegram'], d); setToken('') },
  })
  const test = useMutation({ mutationFn: () => api<{ status: string; error: string | null }>('/api/settings/telegram/test', { method: 'POST' }) })
  const toggle = (t: string) => setF((o) => ({ ...o, event_types: o.event_types.includes(t) ? o.event_types.filter((x) => x !== t) : [...o.event_types, t] }))

  return (
    <Card className="max-w-2xl space-y-4 p-5">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">Telegram</h2>
        {f.silent_mode ? <Badge tone="amber">Ovozsiz rejim</Badge> : f.enabled ? <Badge tone="green">Yoqilgan</Badge> : <Badge>O'chiq</Badge>}
      </div>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.enabled} onChange={(e) => setF({ ...f, enabled: e.target.checked })} /> Xabar yuborish yoqilgan</label>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.silent_mode} onChange={(e) => setF({ ...f, silent_mode: e.target.checked })} /> Ovozsiz rejim (hodisalar faqat yoziladi, xabar ketmaydi)</label>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.send_images} onChange={(e) => setF({ ...f, send_images: e.target.checked })} /> Xabarga rasm qo'shish</label>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">
          <Label hint={data.has_token ? `(saqlangan: ${data.token_source})` : '(berilmagan)'}>Bot token</Label>
          <Input type="password" autoComplete="off" placeholder={data.has_token ? "o'zgartirish uchun kiriting" : '123456:ABC...'} value={token} onChange={(e) => setToken(e.target.value)} />
        </label>
        <label className="block">
          <Label>Chat ID</Label>
          <Input value={f.chat_id} placeholder="-100..." onChange={(e) => setF({ ...f, chat_id: e.target.value })} />
        </label>
      </div>
      <div>
        <Label>Qaysi hodisalar yuborilsin</Label>
        <div className="grid gap-1 sm:grid-cols-2">
          {EVENT_TYPES.map(([v, l]) => (
            <label key={v} className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.event_types.includes(v)} onChange={() => toggle(v)} /> {l.replace(/`/g, "'")}</label>
          ))}
        </div>
      </div>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      {test.data && (test.data.status === 'sent' ? <div className="text-sm text-emerald-600">Sinov xabari yuborildi</div> : <Alert tone="red">Yuborilmadi: {test.data.error ?? test.data.status}</Alert>)}
      {test.isError && <Alert tone="red">{test.error.message}</Alert>}
      <div className="flex gap-2">
        <Button onClick={() => save.mutate()} loading={save.isPending}><Save className="size-4" /> Saqlash</Button>
        <Button variant="secondary" onClick={() => test.mutate()} loading={test.isPending}><Send className="size-4" /> Sinov xabari</Button>
      </div>
    </Card>
  )
}
