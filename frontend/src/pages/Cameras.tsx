import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { Pencil, Plus, RefreshCw, Shapes } from 'lucide-react'
import { api, cameraRoleLabel, type Camera, type CameraIn, type CameraRole, type SourceKind } from '@/api/client'
import { Alert, Badge, Button, Card, Empty, ErrorState, Input, Label, Loading, Modal, PageHeader, Select } from '@/components/ui'
import { useIsAdmin } from '@/hooks/auth'

export default function Cameras() {
  const cams = useQuery({ queryKey: ['cameras'], queryFn: () => api<Camera[]>('/api/cameras') })
  const [editing, setEditing] = useState<Camera | 'new' | null>(null)
  const isAdmin = useIsAdmin()

  return (
    <>
      <PageHeader
        title="Kameralar"
        description="Login va parol serverdagi .env faylida saqlanadi, bu yerda ko'rsatilmaydi"
        actions={isAdmin &&
          <Button onClick={() => setEditing('new')}>
            <Plus className="size-4" /> Kamera qo'shish
          </Button>
        }
      />
      {cams.isPending ? (
        <Loading />
      ) : cams.isError ? (
        <ErrorState error={cams.error} onRetry={() => cams.refetch()} />
      ) : cams.data.length === 0 ? (
        <Card className="flex flex-1 flex-col">
          <Empty title="Kamera yo'q" />
        </Card>
      ) : (
        <div className="grid flex-1 auto-rows-fr gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {cams.data.map((c) => (
            <CameraCard key={c.id} cam={c} onEdit={() => setEditing(c)} />
          ))}
        </div>
      )}
      {editing && <CameraForm cam={editing === 'new' ? null : editing} onClose={() => setEditing(null)} />}
    </>
  )
}

function CameraCard({ cam, onEdit }: { cam: Camera; onEdit: () => void }) {
  const qc = useQueryClient()
  const isAdmin = useIsAdmin()
  const [stamp, setStamp] = useState(0)
  const [state, setState] = useState<'loading' | 'ok' | 'error'>('loading')
  const src = `/api/cameras/${cam.id}/snapshot${stamp ? `?refresh=1&t=${stamp}` : ''}`
  const st = cam.status

  return (
    <Card className="flex flex-col overflow-hidden">
      <div className="relative min-h-52 flex-1 bg-zinc-100 dark:bg-zinc-800">
        {cam.enabled && (
          <img
            src={src}
            alt={cam.name}
            className="absolute inset-0 size-full object-contain"
            onLoad={() => setState('ok')}
            onError={() => {
              setState('error')
              qc.invalidateQueries({ queryKey: ['cameras'] })
            }}
          />
        )}
        {state === 'loading' && cam.enabled && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-zinc-500">Kadr olinmoqda...</div>
        )}
        {state === 'error' && (
          <div className="absolute inset-0 flex items-center justify-center p-4 text-center text-xs text-red-600">
            Kadr olinmadi{st?.error ? `: ${st.error}` : ''}
          </div>
        )}
      </div>
      <div className="space-y-2 p-4">
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="font-medium">{cam.name}</div>
            <div className="font-mono text-xs text-zinc-500">{cam.id}</div>
          </div>
          {!cam.enabled ? (
            <Badge>O'chirilgan</Badge>
          ) : state === 'ok' ? (
            <Badge tone="green">Ulangan</Badge>
          ) : state === 'error' ? (
            <Badge tone="red">Uzilgan</Badge>
          ) : (
            <Badge tone="amber">Tekshirilmoqda</Badge>
          )}
        </div>
        <div className="flex flex-wrap gap-1.5 text-xs">
          <Badge tone="blue">{cameraRoleLabel[cam.role]}</Badge>
          {cam.till && <Badge>{cam.till}-kassa</Badge>}
          {cam.host && <Badge>{cam.host}</Badge>}
        </div>
        {cam.description && <p className="text-xs text-zinc-500">{cam.description}</p>}
        {cam.source_kind === 'rtsp' && (
          <p className="truncate font-mono text-[11px] text-zinc-400" title={cam.stream_url ?? ''}>
            {cam.stream_url} · login: {cam.credentials_source}
          </p>
        )}
        <div className="flex gap-2 pt-1">
          <Button variant="secondary" onClick={() => { setState('loading'); setStamp(Date.now()) }} title="Kadrni yangilash">
            <RefreshCw className="size-4" />
          </Button>
          <Link to={`/cameras/${cam.id}/zones`}>
            <Button variant="secondary">
              <Shapes className="size-4" /> Zonalar
            </Button>
          </Link>
          {isAdmin && (
            <Button variant="ghost" onClick={onEdit}>
              <Pencil className="size-4" /> Tahrirlash
            </Button>
          )}
        </div>
        {cam.source_kind === 'rtsp' && <DeviceInfo cam={cam} />}
      </div>
    </Card>
  )
}

interface ProbeInfo {
  probed_at?: string
  isapi_error?: string
  isapi?: {
    model?: string; firmware?: string; clock_offset_s?: number | null
    main?: { codec?: string; width?: number; height?: number; fps?: number; rate_control?: string; bitrate_kbps?: number }
    ntp?: { server?: string; interval_min?: number }
  }
  streams?: Record<string, { codec?: string; width?: number; height?: number; fps?: number; error?: string }>
  findings?: { key: string; current: unknown; wanted: unknown; level: 'kerak' | 'tavsiya'; note: string }[]
}

function DeviceInfo({ cam }: { cam: Camera }) {
  const qc = useQueryClient()
  const isAdmin = useIsAdmin()
  const info = (cam.info ?? {}) as ProbeInfo
  const probe = useMutation({
    mutationFn: () => api<Camera>(`/api/cameras/${cam.id}/probe`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['cameras'] }),
  })
  const m = info.isapi?.main
  const sub = info.streams?.sub
  return (
    <div className="space-y-2 border-t border-zinc-100 pt-2 text-xs dark:border-zinc-800">
      <div className="flex items-center justify-between">
        <span className="font-medium">Qurilma</span>
        {isAdmin && (
          <Button variant="ghost" onClick={() => probe.mutate()} loading={probe.isPending}>
            <RefreshCw className="size-3.5" /> Ma'lumotni yangilash
          </Button>
        )}
      </div>
      {!info.probed_at ? (
        <p className="text-zinc-500">Hali tekshirilmagan.</p>
      ) : (
        <>
          {info.isapi && (
            <div className="space-y-0.5 text-zinc-600 dark:text-zinc-400">
              <div>{info.isapi.model} · {info.isapi.firmware}</div>
              {m && <div>Asosiy oqim: {m.codec} {m.width}×{m.height}, {m.fps} kadr/s, {m.rate_control} {m.bitrate_kbps} kbit/s</div>}
              {sub && !sub.error && <div>Qo'shimcha oqim: {sub.codec} {sub.width}×{sub.height}, {sub.fps} kadr/s</div>}
              <div>Soat farqi: {info.isapi.clock_offset_s ?? '—'} s · NTP: {info.isapi.ntp?.server}</div>
            </div>
          )}
          {info.isapi_error && <Alert tone="red">ISAPI: {info.isapi_error}</Alert>}
          {info.findings && info.findings.length > 0 && (
            <ul className="space-y-1">
              {info.findings.map((f) => (
                <li key={f.key} className="flex gap-1.5">
                  <Badge tone={f.level === 'kerak' ? 'red' : 'amber'}>{f.level === 'kerak' ? 'Rejaga zid' : 'Tavsiya'}</Badge>
                  <span><b>{f.key}</b>: {String(f.current)} → {String(f.wanted)}. <span className="text-zinc-500">{f.note}</span></span>
                </li>
              ))}
            </ul>
          )}
          <div className="text-zinc-400">Tekshirildi: {new Date(info.probed_at).toLocaleString('uz-UZ')}</div>
        </>
      )}
      {probe.isError && <Alert tone="red">{probe.error.message}</Alert>}
    </div>
  )
}

const empty: CameraIn & { id: string } = {
  id: '',
  name: '',
  role: 'cashier',
  till: 1,
  source_kind: 'rtsp',
  host: '',
  channel: 1,
  port: 554,
  rtsp_url: null,
  rtsp_path_main: null,
  rtsp_path_sub: null,
  source_path: null,
  enabled: true,
  record: true,
  description: '',
}

function CameraForm({ cam, onClose }: { cam: Camera | null; onClose: () => void }) {
  const qc = useQueryClient()
  const [f, setF] = useState(() => (cam ? { ...empty, ...cam } : { ...empty }))
  const set = <K extends keyof typeof f>(k: K, v: (typeof f)[K]) => setF((o) => ({ ...o, [k]: v }))
  const nn = (s: string | null) => (s ? s : null)

  const save = useMutation({
    mutationFn: () => {
      const { id, ...rest } = f
      const body: CameraIn = {
        name: rest.name, role: rest.role, till: rest.role === 'general' ? null : rest.till,
        source_kind: rest.source_kind, host: nn(rest.host), channel: rest.channel, port: rest.port,
        rtsp_url: nn(rest.rtsp_url), rtsp_path_main: nn(rest.rtsp_path_main), rtsp_path_sub: nn(rest.rtsp_path_sub),
        source_path: nn(rest.source_path), enabled: rest.enabled, record: rest.record, description: rest.description,
      }
      return cam
        ? api<Camera>(`/api/cameras/${cam.id}`, { method: 'PUT', json: body })
        : api<Camera>('/api/cameras', { json: { id, ...body } })
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['cameras'] })
      onClose()
    },
  })
  const del = useMutation({
    mutationFn: () => api(`/api/cameras/${cam!.id}`, { method: 'DELETE' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['cameras'] })
      onClose()
    },
  })
  const [confirmDel, setConfirmDel] = useState(false)

  return (
    <Modal open onClose={onClose} title={cam ? `${cam.id}: tahrirlash` : "Yangi kamera"}>
      <form
        className="max-h-[70svh] space-y-3 overflow-y-auto pr-1"
        onSubmit={(e: FormEvent) => {
          e.preventDefault()
          save.mutate()
        }}
      >
        {!cam && (
          <label className="block">
            <Label hint="(masalan cam-k2-cashier)">ID</Label>
            <Input value={f.id} onChange={(e) => set('id', e.target.value)} pattern="[a-z0-9][a-z0-9-]{1,63}" required />
          </label>
        )}
        <label className="block">
          <Label>Nomi</Label>
          <Input value={f.name} onChange={(e) => set('name', e.target.value)} required />
        </label>
        <div className="grid grid-cols-2 gap-3">
          <label className="block">
            <Label>Vazifasi</Label>
            <Select value={f.role} onChange={(e) => set('role', e.target.value as CameraRole)}>
              {Object.entries(cameraRoleLabel).map(([v, l]) => (
                <option key={v} value={v}>{l}</option>
              ))}
            </Select>
          </label>
          <label className="block">
            <Label>Kassa raqami</Label>
            <Input type="number" min={1} disabled={f.role === 'general'} value={f.role === 'general' ? '' : (f.till ?? '')} onChange={(e) => set('till', e.target.value ? Number(e.target.value) : null)} />
          </label>
        </div>
        <label className="block">
          <Label>Manba</Label>
          <Select value={f.source_kind} onChange={(e) => set('source_kind', e.target.value as SourceKind)}>
            <option value="rtsp">IP kamera (RTSP)</option>
            <option value="file">Video fayl</option>
            <option value="webcam">Veb-kamera</option>
          </Select>
        </label>
        {f.source_kind === 'rtsp' ? (
          <>
            <div className="grid grid-cols-[1fr_5rem_5rem] gap-3">
              <label className="block">
                <Label>IP manzil</Label>
                <Input value={f.host ?? ''} onChange={(e) => set('host', e.target.value)} placeholder="192.168.0.21" />
              </label>
              <label className="block">
                <Label>Kanal</Label>
                <Input type="number" min={1} value={f.channel} onChange={(e) => set('channel', Number(e.target.value))} />
              </label>
              <label className="block">
                <Label>Port</Label>
                <Input type="number" value={f.port} onChange={(e) => set('port', Number(e.target.value))} />
              </label>
            </div>
            <label className="block">
              <Label hint="(ixtiyoriy, IP o'rniga; login/parolsiz)">To'liq RTSP manzil</Label>
              <Input value={f.rtsp_url ?? ''} onChange={(e) => set('rtsp_url', e.target.value)} placeholder="rtsp://nvr:554/Streaming/Channels/301" />
            </label>
            <p className="text-xs text-zinc-500">
              Login va parol <code>.env</code> dagi <code>CAMERA_USER</code>/<code>CAMERA_PASSWORD</code> dan olinadi.
              Shu kamera uchun alohida: <code>CAM_{f.id.toUpperCase().replace(/[^A-Z0-9]/g, '_') || 'ID'}_PASSWORD</code>.
            </p>
          </>
        ) : (
          <label className="block">
            <Label>{f.source_kind === 'file' ? "Fayl yo'li (serverda)" : 'Qurilma'}</Label>
            <Input value={f.source_path ?? ''} onChange={(e) => set('source_path', e.target.value)} placeholder={f.source_kind === 'file' ? '/var/lib/kassa/videos/kassa1.mp4' : '/dev/video0'} />
          </label>
        )}
        <label className="block">
          <Label>Izoh</Label>
          <Input value={f.description} onChange={(e) => set('description', e.target.value)} />
        </label>
        <div className="flex gap-4 text-sm">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={f.enabled} onChange={(e) => set('enabled', e.target.checked)} /> Yoqilgan
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={f.record} onChange={(e) => set('record', e.target.checked)} /> Yozib borish
          </label>
        </div>
        {(save.isError || del.isError) && <Alert tone="red">{(save.error ?? del.error)?.message}</Alert>}
        <div className="flex flex-wrap justify-between gap-2 pt-2">
          {cam ? (
            confirmDel ? (
              <Button type="button" variant="danger" loading={del.isPending} onClick={() => del.mutate()}>
                Rostdan o'chirilsinmi?
              </Button>
            ) : (
              <Button type="button" variant="ghost" className="text-red-600" onClick={() => setConfirmDel(true)}>
                O'chirish
              </Button>
            )
          ) : (
            <span />
          )}
          <div className="flex gap-2">
            <Button type="button" variant="secondary" onClick={onClose}>Bekor</Button>
            <Button type="submit" loading={save.isPending}>Saqlash</Button>
          </div>
        </div>
      </form>
    </Modal>
  )
}
