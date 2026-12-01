import { useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ArrowLeft, Camera as CameraIcon, CheckCircle2, Circle, Merge, Save, Trash2, Upload } from 'lucide-react'
import {
  api, cameraRoleLabel, personPath, personRoleLabel, poseLabel,
  type Camera, type FaceAddResult, type Person, type PersonDetail, type PersonRole,
} from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'
import { MergeModal } from '@/pages/Persons'
import { Alert, Badge, Button, Card, ErrorState, Input, Label, Loading, Modal, PageHeader, Select } from '@/components/ui'

const POSES = ['old', 'chap', "o'ng", 'yuqori', 'past', "ko'zoynak"]

export default function StaffDetail() {
  const { id } = useParams()
  const q = useQuery({ queryKey: ['person', id], queryFn: () => api<PersonDetail>(`/api/persons/${id}`) })
  if (q.isPending) return <Loading />
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  return <Detail key={q.data.id} p={q.data} />
}

function Detail({ p }: { p: PersonDetail }) {
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const refresh = (d?: PersonDetail) => {
    if (d) qc.setQueryData(['person', String(p.id)], d)
    else qc.invalidateQueries({ queryKey: ['person', String(p.id)] })
    qc.invalidateQueries({ queryKey: ['persons'] })
  }
  const staff = p.role !== 'mehmon'
  return (
    <>
      <Link to={staff ? '/staff' : '/persons'} className="self-start mb-2 inline-flex items-center gap-1 text-sm text-zinc-500 hover:underline">
        <ArrowLeft className="size-4" /> {staff ? 'Xodimlar' : 'Shaxslar bazasi'}
      </Link>
      <PageHeader
        title={p.name}
        description={`${personRoleLabel[p.role]} · ${p.face_count} ta yuz · ${p.session_count} ta sessiya · ${p.event_count} ta hodisa${p.last_seen_at ? ` · oxirgi marta ${fmtDate(p.last_seen_at)}` : ''}`}
      />
      {p.merged_into_id && (
        <Alert>Bu yozuv boshqa shaxsga birlashtirilgan: <Link className="underline" to={`/persons/${p.merged_into_id}`}>asosiy yozuvni ochish</Link>.</Alert>
      )}
      <div className="grid flex-1 gap-4 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-2">
          {staff && <Enrollment p={p} />}
          {isAdmin && <AddFaces p={p} onDone={() => refresh()} />}
          <Faces p={p} canEdit={isAdmin} onDone={() => refresh()} />
          <Sessions p={p} />
        </div>
        {isAdmin && (
          <div className="space-y-4">
            <Info p={p} onSaved={refresh} />
            {!p.merged_into_id && <Manage p={p} />}
          </div>
        )}
      </div>
    </>
  )
}

function Enrollment({ p }: { p: PersonDetail }) {
  const e = p.enrollment
  return (
    <Card className="p-5">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="font-semibold">Ro'yxatga olish</h2>
        {e.complete ? <Badge tone="green">To'liq</Badge> : <Badge tone="amber">To'liq emas</Badge>}
      </div>
      <div className="flex flex-wrap gap-3 text-sm">
        {e.required_poses.map((pose) => {
          const n = e.poses[pose] ?? 0
          return (
            <span key={pose} className="inline-flex items-center gap-1">
              {n ? <CheckCircle2 className="size-4 text-emerald-600" /> : <Circle className="size-4 text-zinc-400" />}
              {poseLabel[pose] ?? pose} {n > 0 && <span className="text-zinc-500">({n})</span>}
            </span>
          )
        })}
        <span className={e.count >= e.min_faces ? 'text-emerald-600' : 'text-zinc-500'}>
          Jami: {e.count} / {e.min_faces}
        </span>
      </div>
      {!e.complete && (
        <p className="mt-2 text-xs text-zinc-500">
          Kerak: kamida {e.min_faces} ta yuz{e.missing_poses.length > 0 && <>, yetishmayotgan rakurslar: {e.missing_poses.map((x) => poseLabel[x] ?? x).join(', ')}</>}.
        </p>
      )}
    </Card>
  )
}

function AddFaces({ p, onDone }: { p: PersonDetail; onDone: () => void }) {
  const [pose, setPose] = useState('')
  const [camera, setCamera] = useState('')
  const [results, setResults] = useState<FaceAddResult[]>([])
  const fileRef = useRef<HTMLInputElement>(null)
  const cams = useQuery({ queryKey: ['cameras'], queryFn: () => api<Camera[]>('/api/cameras') })
  const camId = camera || cams.data?.find((c) => c.role === 'customer')?.id || cams.data?.[0]?.id || ''

  const upload = useMutation({
    mutationFn: (files: FileList) => {
      const fd = new FormData()
      Array.from(files).forEach((f) => fd.append('files', f))
      if (pose) fd.append('pose', pose)
      return api<FaceAddResult[]>(`/api/persons/${p.id}/faces`, { method: 'POST', body: fd })
    },
    onSuccess: (r) => { setResults(r); onDone(); if (fileRef.current) fileRef.current.value = '' },
  })
  const capture = useMutation({
    mutationFn: () => api<FaceAddResult>(`/api/persons/${p.id}/faces/capture`, { json: { camera_id: camId, pose: pose || null } }),
    onSuccess: (r) => { setResults([r]); onDone() },
  })

  return (
    <Card className="space-y-3 p-5">
      <h2 className="font-semibold">Yuz qo'shish</h2>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">
          <Label hint="(bo'sh: avtomatik aniqlanadi)">Rakurs</Label>
          <Select value={pose} onChange={(e) => setPose(e.target.value)}>
            <option value="">Avtomatik</option>
            {POSES.map((x) => <option key={x} value={x}>{poseLabel[x]}</option>)}
          </Select>
        </label>
        <label className="block">
          <Label>Kamera (kameradan olish uchun)</Label>
          <Select value={camId} onChange={(e) => setCamera(e.target.value)}>
            {cams.data?.map((c) => <option key={c.id} value={c.id}>{c.name} ({cameraRoleLabel[c.role]})</option>)}
          </Select>
        </label>
      </div>
      <p className="text-xs text-zinc-500">
        Kameradan olish: xodim tanlangan kameraga yaqin turadi va har bosishda boshini boshqa tomonga buradi. Kadrdagi eng katta yuz olinadi, shuning uchun kadrda boshqa odam yaqin turmasin.
      </p>
      <div className="flex flex-wrap gap-2">
        <input ref={fileRef} type="file" accept="image/*" multiple className="hidden" onChange={(e) => e.target.files?.length && upload.mutate(e.target.files)} />
        <Button onClick={() => fileRef.current?.click()} loading={upload.isPending}><Upload className="size-4" /> Rasm yuklash</Button>
        <Button variant="secondary" onClick={() => capture.mutate()} loading={capture.isPending} disabled={!camId}><CameraIcon className="size-4" /> Kameradan olish</Button>
      </div>
      {(upload.isError || capture.isError) && <Alert tone="red">{(upload.error ?? capture.error)?.message}</Alert>}
      {results.length > 0 && (
        <ul className="space-y-1 text-sm">
          {results.map((r, i) => (
            <li key={i} className={r.ok ? 'text-emerald-600' : 'text-red-600'}>
              {r.filename}: {r.ok ? `qo'shildi (${poseLabel[r.face?.pose ?? ''] ?? r.face?.pose}, sifat ${Math.round((r.face?.quality ?? 0) * 100)}%)` : r.error}
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

function Faces({ p, canEdit, onDone }: { p: PersonDetail; canEdit: boolean; onDone: () => void }) {
  const del = useMutation({ mutationFn: (fid: number) => api(`/api/persons/${p.id}/faces/${fid}`, { method: 'DELETE' }), onSuccess: onDone })
  return (
    <Card className="p-5">
      <h2 className="mb-3 font-semibold">Yuzlar ({p.faces.length})</h2>
      {p.faces.length === 0 ? (
        <p className="text-sm text-zinc-500">Hali yuz yo'q.</p>
      ) : (
        <div className="grid grid-cols-3 gap-3 sm:grid-cols-4 md:grid-cols-6">
          {p.faces.map((f) => (
            <div key={f.id} className="group relative">
              {f.has_image ? (
                <img src={`/api/persons/${p.id}/faces/${f.id}/image`} alt="" className="aspect-square w-full rounded-md object-cover" loading="lazy" />
              ) : (
                <div className="aspect-square w-full rounded-md bg-zinc-200 dark:bg-zinc-800" />
              )}
              <div className="mt-1 text-xs">
                {poseLabel[f.pose] ?? f.pose} · {Math.round(f.quality * 100)}%
                <div className="text-zinc-500">{f.source === 'auto' ? `avto${f.camera_id ? `, ${f.camera_id}` : ''}` : 'qo\'lda'}</div>
              </div>
              {canEdit && (
                <button
                  className="absolute top-1 right-1 hidden rounded bg-black/60 p-1 text-white group-hover:block"
                  title="O'chirish"
                  onClick={() => del.mutate(f.id)}
                >
                  <Trash2 className="size-3.5" />
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </Card>
  )
}

function Info({ p, onSaved }: { p: PersonDetail; onSaved: (d: PersonDetail) => void }) {
  const [name, setName] = useState(p.name)
  const [role, setRole] = useState<PersonRole>(p.role)
  const [note, setNote] = useState(p.note)
  const [thr, setThr] = useState(p.face_threshold?.toString() ?? '')
  const save = useMutation({
    mutationFn: () =>
      api<PersonDetail>(`/api/persons/${p.id}`, {
        method: 'PATCH',
        json: { name, role, note, ...(thr ? { face_threshold: Number(thr) } : { clear_threshold: true }) },
      }),
    onSuccess: onSaved,
  })
  return (
    <Card className="h-fit space-y-3 p-5">
      <h2 className="font-semibold">Ma'lumot</h2>
      <label className="block"><Label>Ism</Label><Input value={name} onChange={(e) => setName(e.target.value)} /></label>
      <label className="block">
        <Label>Rol</Label>
        <Select value={role} onChange={(e) => setRole(e.target.value as PersonRole)}>
          {(Object.keys(personRoleLabel) as PersonRole[]).map((r) => <option key={r} value={r}>{personRoleLabel[r]}</option>)}
        </Select>
      </label>
      <label className="block"><Label>Izoh</Label><Input value={note} onChange={(e) => setNote(e.target.value)} /></label>
      <label className="block">
        <Label hint="(bo'sh: umumiy ovoz chegarasi)">Yuz chegarasi</Label>
        <Input type="number" step="0.01" min="0.2" max="0.9" value={thr} onChange={(e) => setThr(e.target.value)} />
      </label>
      {save.isError && <Alert tone="red">{save.error.message}</Alert>}
      <Button onClick={() => save.mutate()} loading={save.isPending} disabled={!name.trim()}><Save className="size-4" /> Saqlash</Button>
    </Card>
  )
}

function Sessions({ p }: { p: PersonDetail }) {
  return (
    <Card className="p-5">
      <h2 className="mb-3 font-semibold">Sessiyalar ({p.session_count})</h2>
      {p.sessions.length === 0 ? (
        <p className="text-sm text-zinc-500">Hali sessiya yo'q.</p>
      ) : (
        <ul className="divide-y divide-zinc-100 text-sm dark:divide-zinc-800">
          {p.sessions.map((s) => (
            <li key={s.id} className="flex items-center justify-between py-1.5">
              <Link className="hover:underline" to={`/sessions/${s.id}`}>#{s.id} · {fmtDate(s.started_at)}{s.ended_at ? ` — ${fmtDate(s.ended_at)}` : ''}</Link>
              <span className="flex gap-1">
                {s.ambiguous && <Badge tone="amber">Noaniq</Badge>}
                {s.status === 'open' ? <Badge tone="green">Ochiq</Badge> : <Badge>Yopilgan</Badge>}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

function Manage({ p }: { p: PersonDetail }) {
  const nav = useNavigate()
  const qc = useQueryClient()
  const [q, setQ] = useState('')
  const [picked, setPicked] = useState<Person[]>([])
  const [merging, setMerging] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const found = useQuery({
    queryKey: ['persons', 'search', q],
    queryFn: () => api<Person[]>(`/api/persons?q=${encodeURIComponent(q)}&limit=10`),
    enabled: q.trim().length > 0,
  })
  const del = useMutation({
    mutationFn: () => api(`/api/persons/${p.id}`, { method: 'DELETE' }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['persons'] }); nav(p.role === 'mehmon' ? '/persons' : '/staff') },
  })
  return (
    <Card className="h-fit space-y-3 p-5">
      <h2 className="font-semibold">Birlashtirish va o'chirish</h2>
      <label className="block">
        <Label hint="(shu odamning dublikati)">Boshqa yozuvni qidirish</Label>
        <Input value={q} placeholder="Masalan: Mehmon #12" onChange={(e) => setQ(e.target.value)} />
      </label>
      {found.data && (
        <ul className="space-y-1 text-sm">
          {found.data.filter((x) => x.id !== p.id && !picked.some((y) => y.id === x.id)).map((x) => (
            <li key={x.id}>
              <button className="text-sky-600 hover:underline" onClick={() => setPicked([...picked, x])}>+ {x.name} ({x.face_count} ta yuz)</button>
            </li>
          ))}
        </ul>
      )}
      {picked.length > 0 && (
        <div className="text-sm">
          Tanlangan: {picked.map((x) => x.name).join(', ')}{' '}
          <button className="text-zinc-500 hover:underline" onClick={() => setPicked([])}>tozalash</button>
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" disabled={!picked.length} onClick={() => setMerging(true)}><Merge className="size-4" /> Shu shaxsga birlashtirish</Button>
        <Button variant="secondary" onClick={() => setDeleting(true)}><Trash2 className="size-4" /> O'chirish</Button>
      </div>
      {merging && (
        <MergeModal persons={[p, ...picked]} onClose={() => setMerging(false)}
          onDone={(d) => { setMerging(false); setPicked([]); nav(personPath(d)) }} />
      )}
      <Modal open={deleting} onClose={() => setDeleting(false)} title="Shaxsni o'chirish">
        <div className="space-y-3 text-sm">
          <p><b>{p.name}</b> o'chiriladi: {p.face_count} ta yuz vektori va rasmi butunlay o'chadi, bu odam endi tanilmaydi. Sessiya va hodisalar tarix uchun qoladi.</p>
          {del.isError && <Alert tone="red">{del.error.message}</Alert>}
          <div className="flex justify-end gap-2">
            <Button variant="secondary" onClick={() => setDeleting(false)}>Bekor</Button>
            <Button onClick={() => del.mutate()} loading={del.isPending}>O'chirish</Button>
          </div>
        </div>
      </Modal>
    </Card>
  )
}
