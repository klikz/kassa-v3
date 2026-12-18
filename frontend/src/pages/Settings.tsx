import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Ban, Check, KeyRound, RefreshCw, Save, Send, Trash2, Users } from 'lucide-react'
import { api, type AppearanceSettings, type CaptureSettings, type FaceSettings } from '@/api/client'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, PageHeader, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'
import { CAPTURE_KEY } from '@/hooks/capture'
import { fmtDate } from '@/lib/utils'

interface TelegramOut {
  panel_url: string
  session_feed: boolean
  send_video: boolean
  event_gap_s: number
  has_token: boolean
  bot_username: string
  bot_name: string
  last_poll_at: string | null
  poll_error: string | null
}

type ChatStatus = 'pending' | 'approved' | 'blocked'
interface Chat {
  id: number
  chat_id: number
  title: string
  kind: string
  username: string | null
  status: ChatStatus
  member_status: string
  active: boolean
  added_by: string
  created_at: string | null
  last_seen_at: string | null
  last_error: string | null
}


const KIND: Record<string, string> = { private: 'Shaxsiy', group: 'Guruh', supergroup: 'Guruh', channel: 'Kanal' }
const STATUS: Record<ChatStatus, [string, 'amber' | 'green' | 'red']> = {
  pending: ['Ruxsat kutilmoqda', 'amber'],
  approved: ['Ruxsat berilgan', 'green'],
  blocked: ['Bloklangan', 'red'],
}

const KEY = ['settings', 'telegram']

export default function Settings() {
  const q = useQuery({ queryKey: KEY, queryFn: () => api<TelegramOut>('/api/settings/telegram') })
  const isAdmin = useIsAdmin()
  return (
    <>
      <PageHeader title="Sozlamalar" />
      {/* ustunlar: balandligi har xil kartalar bo'sh joy qoldirmay joylashadi */}
      <fieldset disabled={!isAdmin} className="contents">
        <div className="flex-1 gap-4 xl:columns-2 min-[1900px]:columns-3 *:mb-4 *:break-inside-avoid">
        {q.isPending ? (
          <Loading />
        ) : q.isError ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : (
          <>
            <BotCard data={q.data} />
            <Notifications key={JSON.stringify(q.data)} data={q.data} />
            {q.data.has_token && <Chats bot={q.data.bot_username} />}
          </>
        )}
        <CaptureCard />
        <FaceCard />
        <AppearanceCard />
        <DeskCard />
        <SessionsCard />
        <VisionCard />
        <RetentionCard />
        </div>
      </fieldset>
    </>
  )
}

function BotCard({ data }: { data: TelegramOut }) {
  const qc = useQueryClient()
  const [token, setToken] = useState('')
  const [editing, setEditing] = useState(!data.has_token)
  const save = useMutation({
    mutationFn: (bot_token: string) => api<TelegramOut>('/api/settings/telegram/token', { method: 'PUT', json: { bot_token } }),
    onSuccess: (d) => {
      qc.setQueryData(KEY, d)
      qc.invalidateQueries({ queryKey: ['telegram-chats'] })
      setToken('')
      setEditing(!d.has_token)
    },
  })
  return (
    <Card className="space-y-3 p-5">
      <div className="flex items-center justify-between">
        <h2 className="flex items-center gap-2 font-semibold"><KeyRound className="size-4" /> Telegram bot</h2>
        {data.has_token ? <Badge tone="green">Ulangan</Badge> : <Badge>Token berilmagan</Badge>}
      </div>
      {data.has_token && (
        <div className="text-sm">
          Bot: <b>{data.bot_name}</b>{' '}
          {data.bot_username && (
            <a className="text-sky-600 hover:underline" href={`https://t.me/${data.bot_username}`} target="_blank" rel="noreferrer">@{data.bot_username}</a>
          )}
          <div className="mt-1 text-zinc-500">
            Xabar olish uchun botni kerakli guruh yoki kanalga qo'shing (yoki botga shaxsiy xabar yozing). Chat quyidagi ro'yxatda nomi bilan paydo bo'ladi, ruxsat berganingizdan keyin xabarlar keladi.
          </div>
          {data.poll_error && <Alert tone="red">Telegram'dan o'qishda xato: {data.poll_error}</Alert>}
        </div>
      )}
      {editing ? (
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(e) => { e.preventDefault(); if (token.trim()) save.mutate(token.trim()) }}
        >
          <label className="block min-w-64 flex-1">
            <Label hint="(@BotFather beradi; saqlangandan keyin ko'rsatilmaydi)">Bot token</Label>
            <Input type="password" autoComplete="off" placeholder="123456789:AA..." value={token} onChange={(e) => setToken(e.target.value)} />
          </label>
          <Button type="submit" loading={save.isPending} disabled={!token.trim()}><Save className="size-4" /> Tekshirib saqlash</Button>
          {data.has_token && <Button type="button" variant="secondary" onClick={() => setEditing(false)}>Bekor</Button>}
        </form>
      ) : (
        <div className="flex gap-2">
          <Button variant="secondary" onClick={() => setEditing(true)}>Tokenni almashtirish</Button>
          <Button variant="secondary" onClick={() => save.mutate('')} loading={save.isPending}><Trash2 className="size-4" /> Botni uzish</Button>
        </div>
      )}
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
    </Card>
  )
}

function CaptureCard() {
  const q = useQuery({ queryKey: CAPTURE_KEY, queryFn: () => api<CaptureSettings>('/api/settings/capture') })
  if (q.isPending) return <Card className="p-5"><Loading /></Card>
  if (q.isError) return <Card className="p-5"><ErrorState error={q.error} onRetry={() => q.refetch()} /></Card>
  return <CaptureForm key={JSON.stringify(q.data)} data={q.data} />
}

function CaptureForm({ data }: { data: CaptureSettings }) {
  const qc = useQueryClient()
  const [f, setF] = useState(data)
  const save = useMutation({
    mutationFn: () => api<CaptureSettings>('/api/settings/capture', { method: 'PUT', json: f }),
    onSuccess: (d) => qc.setQueryData(CAPTURE_KEY, d),
  })
  const row = (k: keyof CaptureSettings, title: string, hint: string) => (
    <div>
      <label className="flex items-center gap-2 text-sm font-medium"><input type="checkbox" checked={f[k]} onChange={(e) => setF({ ...f, [k]: e.target.checked })} /> {title}</label>
      <p className="ml-6 text-xs text-zinc-500">{hint}</p>
    </div>
  )
  return (
    <Card className="space-y-4 p-5">
      <h2 className="font-semibold">Ma'lumot yig'ish va video</h2>
      <div className="space-y-3">
        {row('label_images', "Rasm belgilash uchun avtomatik yig'ish", "Har qo'l uchrashuvida kassa kameralaridan rasm olinadi (Rasm belgilash sahifasi).")}
        {row('staged_videos', 'Sahnalashtirish uchun avtomatik videolar', f.session_video
          ? "Stol va qo'l hodisalarining videolari Sahnalashtirish → Avtomatik videolar ga yig'iladi."
          : "Video saqlash o'chiq — hodisa klipi bo'lmagani uchun videolar yig'ilmaydi.")}
        {row('session_video', 'Sessiyalar videosini saqlash', "O'chiq bo'lsa sessiya va hodisalarda faqat rasm qoladi. Telegram videosi (yoqilgan bo'lsa) yuborilgach o'chiriladi.")}
      </div>
      <p className="text-xs text-zinc-500">Oldin yig'ilgan rasm va videolarga tegilmaydi. O'zgarish 1 daqiqa ichida kuchga kiradi.</p>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      <Button onClick={() => save.mutate()} loading={save.isPending}><Save className="size-4" /> Saqlash</Button>
    </Card>
  )
}

function Notifications({ data }: { data: TelegramOut }) {
  const qc = useQueryClient()
  const [f, setF] = useState({ panel_url: data.panel_url, session_feed: data.session_feed, send_video: data.send_video, event_gap_s: data.event_gap_s })
  const save = useMutation({
    mutationFn: () => api<TelegramOut>('/api/settings/telegram', { method: 'PUT', json: f }),
    onSuccess: (d) => qc.setQueryData(KEY, d),
  })
  return (
    <Card className="space-y-4 p-5">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">Xabar yuborish</h2>
        <Badge tone="green">Doimiy yoqilgan</Badge>
      </div>
      <div className="space-y-2 rounded-md border border-zinc-200 p-3 dark:border-zinc-800">
        <label className="flex items-center gap-2 text-sm font-medium"><input type="checkbox" checked={f.session_feed} onChange={(e) => setF({ ...f, session_feed: e.target.checked })} /> Mijoz sessiyasi zanjiri</label>
        <p className="text-xs text-zinc-500">Ruxsat berilgan chatlarga: ochildi (yuz rasmi), javob sifatida hodisalar, tugadi va mijoz yuzi ko'rinadigan kameradan video. Yuz rasmlari va videolar Telegram serverlariga yuboriladi.</p>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.send_video} onChange={(e) => setF({ ...f, send_video: e.target.checked })} /> Sessiya videosini yuborish</label>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="block"><Label hint="(bir xil hodisa shu tanaffusgacha bitta xabar)">Takrorni birlashtirish (s)</Label><Input type="number" min="0" value={String(f.event_gap_s)} onChange={(e) => setF({ ...f, event_gap_s: Number(e.target.value) })} /></label>
        </div>
      </div>
      <label className="block">
        <Label hint="(ixtiyoriy: xabarda &quot;Panelda ochish&quot; havolasi)">Panel manzili</Label>
        <Input placeholder="http://192.168.0.10:8800" value={f.panel_url} onChange={(e) => setF({ ...f, panel_url: e.target.value.trim() })} />
      </label>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      <Button onClick={() => save.mutate()} loading={save.isPending}><Save className="size-4" /> Saqlash</Button>
    </Card>
  )
}

function Chats({ bot }: { bot: string }) {
  const qc = useQueryClient()
  // Yangi chat paydo bo'lishini ko'rish uchun har 5 soniyada Telegram'dan o'qiladi.
  // Kuzatuvchi Telegram'dan o'qishni boshlay olmaydi: saqlangan ro'yxatni oladi.
  const isAdmin = useIsAdmin()
  const q = useQuery({
    queryKey: ['telegram-chats'],
    queryFn: () => isAdmin
      ? api<Chat[]>('/api/settings/telegram/chats/refresh', { method: 'POST' })
      : api<Chat[]>('/api/settings/telegram/chats'),
    refetchInterval: 5000,
  })
  return (
    <Card className="space-y-3 p-5">
      <div className="flex items-center justify-between">
        <h2 className="flex items-center gap-2 font-semibold"><Users className="size-4" /> Chatlar</h2>
        <Button variant="secondary" onClick={() => qc.invalidateQueries({ queryKey: ['telegram-chats'] })} loading={q.isFetching}>
          <RefreshCw className="size-4" /> Yangilash
        </Button>
      </div>
      {q.isPending ? (
        <Loading />
      ) : q.isError ? (
        <ErrorState error={q.error} onRetry={() => q.refetch()} />
      ) : q.data.length === 0 ? (
        <Empty title="Hali chat yo'q">@{bot} ni guruhga qo'shing — u shu yerda paydo bo'ladi.</Empty>
      ) : (
        <div className="space-y-3">
          {q.data.map((c) => <ChatRow key={`${c.id}-${c.status}`} chat={c} />)}
        </div>
      )}
    </Card>
  )
}

function ChatRow({ chat }: { chat: Chat }) {
  const qc = useQueryClient()
  const [open, setOpen] = useState(chat.status === 'pending')
  const done = () => qc.invalidateQueries({ queryKey: ['telegram-chats'] })
  const patch = useMutation({
    mutationFn: (json: Pick<Chat, 'status'>) =>
      api<Chat>(`/api/settings/telegram/chats/${chat.id}`, { method: 'PATCH', json }),
    onSuccess: done,
  })
  const del = useMutation({ mutationFn: () => api(`/api/settings/telegram/chats/${chat.id}`, { method: 'DELETE' }), onSuccess: done })
  const test = useMutation({ mutationFn: () => api<{ status: string; error: string | null }>(`/api/settings/telegram/chats/${chat.id}/test`, { method: 'POST' }) })
  const [label, tone] = STATUS[chat.status]

  return (
    <div className="rounded-lg border border-zinc-200 p-3 dark:border-zinc-800">
      <div className="flex flex-wrap items-center gap-2">
        <button className="text-left font-medium hover:underline" onClick={() => setOpen(!open)}>{chat.title}</button>
        <Badge tone="blue">{KIND[chat.kind] ?? chat.kind}</Badge>
        <Badge tone={tone}>{label}</Badge>
        {!chat.active && <Badge tone="red">Bot chatdan chiqarilgan</Badge>}
        <div className="ml-auto flex gap-1">
          {chat.status !== 'approved' && (
            <Button onClick={() => patch.mutate({ status: 'approved' })} loading={patch.isPending}><Check className="size-4" /> Ruxsat berish</Button>
          )}
          {chat.status !== 'blocked' && (
            <Button variant="secondary" onClick={() => patch.mutate({ status: 'blocked' })} loading={patch.isPending}><Ban className="size-4" /> Bloklash</Button>
          )}
        </div>
      </div>
      <div className="mt-1 text-xs text-zinc-500">
        {chat.username && <>@{chat.username} · </>}
        ID {chat.chat_id}
        {chat.added_by && <> · qo'shgan: {chat.added_by}</>}
        {chat.created_at && <> · {fmtDate(chat.created_at)}</>}
      </div>
      {chat.last_error && <div className="mt-1 text-xs text-red-600">Oxirgi xato: {chat.last_error}</div>}
      {open && (
        <div className="mt-3 space-y-3 border-t border-zinc-200 pt-3 dark:border-zinc-800">
          <p className="text-xs text-zinc-500">Ruxsat bitta: ruxsat berilgan chatga barcha xabarlar (mijoz sessiyalari, hodisalar, kamera ogohlantirishlari) rasm va videolari bilan yuboriladi.</p>
          {patch.isError && <Alert tone="red">{patch.error.message}</Alert>}
          {test.data && (test.data.status === 'sent' ? <div className="text-sm text-emerald-600">Sinov xabari yuborildi</div> : <Alert tone="red">Yuborilmadi: {test.data.error ?? test.data.status}</Alert>)}
          {test.isError && <Alert tone="red">{test.error.message}</Alert>}
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={() => test.mutate()} loading={test.isPending} disabled={!chat.active}><Send className="size-4" /> Sinov xabari</Button>
            <Button variant="secondary" onClick={() => del.mutate()} loading={del.isPending}><Trash2 className="size-4" /> Ro'yxatdan o'chirish</Button>
          </div>
        </div>
      )}
    </div>
  )
}

type Field<T> = [keyof T & string, string, string, number]

const FACE_FIELDS: Field<FaceSettings>[] = [
  ['vote', 'Ovoz chegarasi', "Bitta kadr shaxsga ovoz beradi: o'xshashlik (eng yaqin 3 rasm, ikki model o'rtachasi) shundan yuqori", 0.01],
  ['vote_margin', 'Farq', "Va ikkinchi eng o'xshash shaxsdan kamida shuncha yuqori bo'lsa", 0.01],
  ['votes_to_accept', 'Qaror uchun ovozlar', "Trek shaxsga shuncha ovoz to'plaganda tanildi deyiladi", 1],
  ['dominance', 'Ovozlar ulushi', "Va ovozlarning kamida shuncha qismi shu shaxsga bo'lsa (0.8 = 80%)", 0.05],
  ['unknown', 'Notanish chegarasi', "Hech kim bilan o'xshashlik medianasi shundan past bo'lsa yangi mehmon ochiladi; oraliqda kutiladi", 0.01],
  ['new_frames', 'Yangi mehmon uchun kadrlar', "Yangi mehmon shuncha sifatli (old tomondan) kadrdan keyin ochiladi", 1],
  ['revoke_below', 'Bekor qilish chegarasi', "Tanilgan trekda shaxsga o'xshashligi shundan past kadr qarshi hisoblanadi", 0.01],
  ['revoke_frames', 'Bekor qilish uchun kadrlar', "Ketma-ket shuncha qarshi kadr qarorni bekor qiladi (trek boshqa odamga o'tgan)", 1],
  ['min_norm', 'Yaroqli yuz chegarasi', "Undan pasti (ensa, quloq, yopilgan yoki xira yuz) solishtirilmaydi; 0 = o'chirilgan", 0.5],
  ['gallery_norm', 'Bazaga kirish chegarasi', 'Yangi mehmon va yangi namuna faqat shundan yuqori yuzdan', 0.5],
  ['sface_shift', 'Faqat SFace: chegaralar siljishi', "Ikkinchi model o'chirilgan bo'lsa ovoz, notanish va bekor qilish chegaralari shuncha yuqori", 0.01],
]

const APPEARANCE_FIELDS: Field<AppearanceSettings>[] = [
  ['threshold', 'Chegara', 'Kiyim bali (0..1) shundan yuqori bo\'lsa o\'sha odam', 0.01],
  ['margin', 'Farq', 'Ikkinchi nomzoddan kamida shuncha yuqori bo\'lsin', 0.01],
  ['reid_weight', 'Re-ID ulushi', "Balda re-ID vektorining ulushi, qolgani kiyim rangi", 0.05],
  ['color_veto', 'Rang farqi', "Rang o'xshashligi shundan past bo'lsa boshqa kiyim deb rad etiladi", 0.05],
  ['min_quality', 'Minimal sifat', "To'silgan, kichik yoki chetdagi odam namunasi olinmaydi", 0.05],
  ['samples_to_decide', 'Qaror uchun namunalar', 'Trekda nechta namuna to\'plangach solishtiriladi', 1],
]

interface SessionsSettings { return_s: number; timeout_s: number; app_threshold: number; app_margin: number; split_m: number; [k: string]: number }
interface RetentionSettings { segments_days: number; clips_days: number; video_days: number; samples_days: number; tracks_days: number; guest_faces_days: number; min_free_ratio: number; max_recordings_gb: number; session_margin_s: number }

const SESSION_FIELDS: Field<SessionsSettings>[] = [
  ['return_s', 'Qaytish muddati (s)', "Chiqib shu vaqt ichida qaytsa o'sha sessiya davom etadi", 10],
  ['timeout_s', "Ko'rinmaslik muddati (s)", "Shuncha ko'rinmasa sessiya zaxira usulda yopiladi", 30],
  ['pre_event_s', 'Video boshi (s)', 'Sessiya va video birinchi hodisadan shuncha oldin boshlanadi', 1],
  ['post_exit_s', 'Video oxiri (s)', "Mijoz chiqib ketgach (qaytmasa) video yana shuncha davom etadi", 1],
  ['app_threshold', 'Kiyim chegarasi', 'Egasiz sessiyaga kiyim bo\'yicha bog\'lash uchun', 0.01],
  ['app_margin', 'Kiyim farqi', "Nomzodlar farqi shundan kam bo'lsa NOANIQ", 0.01],
  ['split_m', "Yaqinlik masofasi (m)", "Faol odam yonida shu masofada paydo bo'lgan sessiyasiz kuzatuv o'sha sessiyaga qo'shiladi", 0.1],
]
const RETENTION_FIELDS: Field<RetentionSettings>[] = [
  ['segments_days', 'Sessiyalar videosi (kun)', "Faqat xonada odam bo'lgan vaqt yoziladi; disk to'lsa eng eskisi oldinroq o'chiriladi", 1],
  ['clips_days', 'Hodisa kliplari (kun)', '', 1],
  ['video_days', 'Belgilanmagan videolar (kun)', 'Baholanmagan hodisa videolari; baholanganlari qoladi', 1],
  ['samples_days', 'Kiyim namunalari (kun)', 'Sessiya rasmlari', 1],
  ['tracks_days', 'Treklar (kun)', '', 1],
  ['guest_faces_days', 'Mehmon yuzlari (kun)', "Shuncha vaqt ko'rinmagan mehmonning yuz ma'lumoti o'chiriladi (sessiyalar qoladi)", 1],
  ['max_recordings_gb', 'Sessiyalar videosi hajmi (GB)', "Shundan oshsa eng eski segmentlar o'chiriladi", 10],
  ['session_margin_s', 'Sessiyadan oldin/keyin (s)', "Odam ko'rinishidan oldin va ketganidan keyin saqlanadigan qism", 1],
  ['min_free_ratio', "Minimal bo'sh disk ulushi", '0.10 = 10%', 0.01],
]

interface VisionT { widths: Record<string, number>; tracker: string }

function VisionCard() {
  const qc = useQueryClient()
  const q = useQuery({ queryKey: ['settings', 'vision'], queryFn: () => api<VisionT>('/api/settings/vision') })
  const cams = useQuery({ queryKey: ['live-cameras'], queryFn: () => api<{ id: string; name: string }[]>('/api/live/cameras') })
  const [w, setW] = useState<Record<string, number> | null>(null)
  const [tr, setTr] = useState<string | null>(null)
  const cur = w ?? q.data?.widths ?? {}
  const kind = tr ?? q.data?.tracker ?? 'bytetrack'
  const save = useMutation({
    mutationFn: () => api<VisionT>('/api/settings/vision', { method: 'PUT', json: { widths: cur, tracker: kind } }),
    onSuccess: (d) => { qc.setQueryData(['settings', 'vision'], d); setW(null); setTr(null) },
  })
  if (q.isPending || cams.isPending) return <Card className="p-5"><Loading /></Card>
  return (
    <Card className="space-y-3 p-5">
      <h2 className="font-semibold">Tahlil</h2>
      <p className="text-xs text-zinc-500">Kattaroq kadrda uzoqdagi yuz aniqroq, lekin GPU yuklamasi oshadi. Standart 1920. Tahlil jarayoni qayta ishga tushganda kuchga kiradi.</p>
      <div className="grid gap-3 sm:grid-cols-3">
        {cams.data?.map((c) => (
          <label key={c.id} className="block">
            <Label>{c.name}</Label>
            <Select value={cur[c.id] ?? 1920} onChange={(e) => setW({ ...cur, [c.id]: Number(e.target.value) })}>
              {[1280, 1920, 2560, 3840].map((x) => <option key={x} value={x}>{x} px</option>)}
            </Select>
          </label>
        ))}
        <label className="block">
          <Label>Kuzatuvchi</Label>
          <Select value={kind} onChange={(e) => setTr(e.target.value)}>
            <option value="bytetrack">ByteTrack</option>
            <option value="botsort">BoT-SORT + ReID</option>
            <option value="mcbyte">McByte (og'ir, qo'shimcha paket)</option>
          </Select>
        </label>
      </div>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      <Button onClick={() => save.mutate()} loading={save.isPending} disabled={!w && !tr}><Save className="size-4" /> Saqlash</Button>
    </Card>
  )
}

interface DeskSettings {
  customer_min_s: number; leave_s: number; return_s: number; min_session_s: number; customer_near_m: number; customer_reach_m: number
  contact_ratio: number; meet_min_s: number; meet_gap_s: number; cross_min_s: number; stranger_s: number; log_keep_days: number
}

const DESK_FIELDS: Field<DeskSettings>[] = [
  ['customer_min_s', 'Mijoz shuncha tursa sessiya ochiladi (s)', '', 0.5],
  ['leave_s', "Shuncha ko'rinmasa yopiladi (s)", '', 1],
  ['return_s', 'Shu ichida qaytsa davom etadi (s)', '', 5],
  ['customer_near_m', 'Stol chetidan shuncha yaqin: mijoz (m)', '', 0.1],
  ['customer_reach_m', "Mijoz qo'li stolga yetadigan masofa (m)", "Mijoz kamerasida undan uzoq turgan mijozga stoldan olish yozilmaydi", 0.1],
  ['contact_ratio', "Qo'llar yaqinligi (yelka eniga nisbatan)", '', 0.01],
  ['meet_min_s', 'Uchrashuv kamida (s)', '', 0.05],
  ['meet_gap_s', 'Uchrashuvdagi uzilish (s)', '', 0.05],
  ['cross_min_s', "Kassir tomonida qo'l kamida (s)", '', 0.1],
  ['stranger_s', 'Begona odam kassir joyida (s)', '', 1],
  ['log_keep_days', 'Perception log saqlanadi (kun)', '', 1],
]

function DeskCard() {
  return (
    <ThresholdCard<DeskSettings> title="Kassa dvigateli" path="desk" fields={DESK_FIELDS}
      note="Sessiya va hodisalar shu chegaralar bilan topiladi. O'zgarish kassada ochiq sessiya bo'lmaganda kuchga kiradi. Telegram xabari mijoz ketgach qaytish kutilgan vaqtdan keyin boradi." />
  )
}

function SessionsCard() {
  return <ThresholdCard<SessionsSettings> title="Sessiyalar" path="sessions" fields={SESSION_FIELDS} note="Tahlil jarayoni o'zgarishni 1 daqiqa ichida oladi." />
}

function RetentionCard() {
  return <ThresholdCard<RetentionSettings> title="Saqlash muddati" path="retention" fields={RETENTION_FIELDS} note="Tozalash recorder jarayonida 10 daqiqada bir bajariladi." />
}

function FaceCard() {
  return (
    <ThresholdCard<FaceSettings> title="Yuz bo'yicha tanish" path="face" fields={FACE_FIELDS}
      toggle={['ensemble', 'Ikkinchi model (AuraFace) bilan birga tanish']}
      note="Har kadr alohida baholanadi, trek qarori kadrlar ovozidan chiqadi. Shaxsga xos ovoz chegarasi xodim sahifasida." />
  )
}

function AppearanceCard() {
  return (
    <ThresholdCard<AppearanceSettings> title="Kiyim bo'yicha tanish" path="appearance" fields={APPEARANCE_FIELDS}
      note="Kassa kameralari ishtirok etganda faqat ustki kiyim solishtiriladi. Yuz bo'yicha qaror har doim ustun." />
  )
}

function ThresholdCard<T extends object>({ title, path, fields, note, toggle }: { title: string; path: string; fields: Field<T>[]; note: string; toggle?: [keyof T & string, string] }) {
  const qc = useQueryClient()
  const key = ['settings', path]
  const q = useQuery({ queryKey: key, queryFn: () => api<T>(`/api/settings/${path}`) })
  const [f, setF] = useState<T | null>(null)
  const cur = f ?? q.data
  const save = useMutation({
    mutationFn: () => api<T>(`/api/settings/${path}`, { method: 'PUT', json: cur }),
    onSuccess: (d) => { qc.setQueryData(key, d); setF(null) },
  })
  if (q.isPending) return <Card className="p-5"><Loading /></Card>
  if (q.isError || !cur) return <Card className="p-5"><ErrorState error={q.error} onRetry={() => q.refetch()} /></Card>
  return (
    <Card className="space-y-4 p-5">
      <h2 className="font-semibold">{title}</h2>
      {toggle && (
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={Boolean(cur[toggle[0]])} onChange={(e) => setF({ ...cur, [toggle[0]]: e.target.checked })} />
          {toggle[1]}
        </label>
      )}
      <div className="grid gap-3 sm:grid-cols-2">
        {fields.map(([k, label, hint, step]) => (
          <label key={k} className="block">
            <Label>{label}</Label>
            <Input type="number" step={step} value={String(cur[k as keyof T])} onChange={(e) => setF({ ...cur, [k]: Number(e.target.value) })} />
            <span className="text-xs text-zinc-500">{hint}</span>
          </label>
        ))}
      </div>
      <p className="text-xs text-zinc-500">{note}</p>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      <Button onClick={() => save.mutate()} loading={save.isPending} disabled={!f}><Save className="size-4" /> Saqlash</Button>
    </Card>
  )
}
