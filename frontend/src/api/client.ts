// API so'rovlari: cookie orqali sessiya, o'zgartiruvchi so'rovlarda CSRF sarlavhasi.

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function csrfToken(): string {
  const m = document.cookie.match(/(?:^|;\s*)kassa3_csrf=([^;]+)/)
  return m ? decodeURIComponent(m[1]) : ''
}

export async function api<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, headers, ...rest } = init
  const method = (rest.method ?? (json !== undefined ? 'POST' : 'GET')).toUpperCase()
  const h = new Headers(headers)
  if (json !== undefined) h.set('Content-Type', 'application/json')
  if (!['GET', 'HEAD', 'OPTIONS'].includes(method)) h.set('X-CSRF-Token', csrfToken())
  const res = await fetch(path, {
    ...rest,
    method,
    headers: h,
    credentials: 'same-origin',
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  })
  if (res.status === 204) return undefined as T
  const data = res.headers.get('content-type')?.includes('json') ? await res.json() : await res.text()
  if (!res.ok) {
    const detail = typeof data === 'object' && data && 'detail' in data ? data.detail : data
    const msg = Array.isArray(detail)
      ? detail.map((d: { msg?: string }) => d.msg).join('; ')
      : String(detail || res.statusText)
    throw new ApiError(res.status, msg)
  }
  return data as T
}

export type Role = 'admin' | 'kuzatuvchi'

export interface Me {
  id: number
  username: string
  full_name: string
  role: Role
  must_change_password: boolean
  csrf: string
}

export interface User {
  id: number
  username: string
  full_name: string
  role: Role
  is_active: boolean
  must_change_password: boolean
  last_login_at: string | null
  created_at: string
}

// Panelga kirib turgan brauzer: qaysi foydalanuvchi, qaysi kompyuterdan (IP)
export interface Connection {
  id: string; user_id: number; username: string; full_name: string; role: Role
  ip: string; device: string; agent: string; last_seen_at: string; login_at: string
  online: boolean; current: boolean
}

export const roleLabel: Record<Role, string> = { admin: 'Admin', kuzatuvchi: 'Kuzatuvchi' }

export type CameraRole = 'general' | 'customer' | 'cashier'
export type SourceKind = 'rtsp' | 'file' | 'webcam'

export interface CameraIn {
  name: string
  role: CameraRole
  till: number | null
  source_kind: SourceKind
  host: string | null
  channel: number
  port: number
  rtsp_url: string | null
  rtsp_path_main: string | null
  rtsp_path_sub: string | null
  source_path: string | null
  enabled: boolean
  record: boolean
  description: string
}

export interface Camera extends CameraIn {
  id: string
  created_at: string
  info: Record<string, unknown> | null
  stream_url: string | null
  credentials_source: string
  status: { snapshot_ok?: boolean; snapshot_at?: number; error?: string | null } | null
}

export const cameraRoleLabel: Record<CameraRole, string> = {
  general: 'Umumiy',
  customer: 'Mijoz yuzi',
  cashier: 'Kassirga qaratilgan',
}

export type ZoneKind = 'polygon' | 'line'
export interface Zone {
  id?: number
  name: string
  purpose: string
  kind: ZoneKind
  points: [number, number][]
  auto?: boolean
}

export const zonePurposes: { value: string; label: string; kind: ZoneKind; color: string }[] = [
  { value: 'door', label: 'Eshik zonasi', kind: 'polygon', color: '#8b5cf6' },
  { value: 'entry_line', label: "Kirish/chiqish chizig'i", kind: 'line', color: '#ef4444' },
  { value: 'desk', label: 'Stol yuzasi', kind: 'polygon', color: '#f59e0b' },
  { value: 'cashier_side', label: 'Kassir tomoni', kind: 'polygon', color: '#0ea5e9' },
  { value: 'customer_side', label: 'Mijoz tomoni', kind: 'polygon', color: '#10b981' },
  { value: 'cashier_seat', label: 'Kassir joyi', kind: 'polygon', color: '#6366f1' },
  { value: 'waiting', label: 'Kutish joyi', kind: 'polygon', color: '#14b8a6' },
  { value: 'ignore', label: "E'tiborsiz joy", kind: 'polygon', color: '#71717a' },
  { value: 'desk_divider', label: "Stol o'rtasi", kind: 'line', color: '#f97316' },
  { value: 'custom', label: 'Boshqa', kind: 'polygon', color: '#ec4899' },
]

// --- Xona chizmasi ---
export interface Door { id: string; kind: 'customer' | 'staff'; x1: number; y1: number; x2: number; y2: number; depth: number }
export interface Desk {
  id: string; till: number; x: number; y: number; w: number; h: number; rotation: number
  height: number; cashier_side: 'top' | 'bottom'; side_depth: number
}
export interface Column { x: number; y: number; w: number; h: number }
export interface Wall { x1: number; y1: number; x2: number; y2: number }
export interface CameraPlacement { camera_id: string; x: number; y: number; height: number; yaw: number; fov: number; range: number; model?: Record<string, number> | null }
export interface FloorplanData {
  room: { width: number; height: number }
  walls: Wall[]
  columns: Column[]
  doors: Door[]
  desks: Desk[]
  cameras: CameraPlacement[]
}
export interface Floorplan { id: number | null; version: number; is_active: boolean; data: FloorplanData; comment: string; created_at: string | null }
export interface Coverage {
  cell_w: number; cell_h: number; grid: number[][]; uncovered_ratio: number; single_ratio: number
  per_camera: Record<string, number>; gaps: { area_m2: number; x: number; y: number; w: number; h: number }[]
}
export interface Calibration {
  camera_id: string; plane: 'floor' | 'desk'; plane_height_m: number
  image_points: [number, number][]; plan_points: [number, number][]; homography: number[][]
  error_m: number; max_error_m: number | null; per_point_m: number[] | null; method: string | null; ok: boolean; error_known?: boolean
}

// --- Shaxslar va yuzlar ---
export type PersonRole = 'kassir' | 'kassa_xodimi' | 'mehmon'
export const personRoleLabel: Record<PersonRole, string> = { kassir: 'Kassir', kassa_xodimi: 'Kassa xodimi', mehmon: 'Mehmon' }
export interface Person {
  id: number
  name: string
  role: PersonRole
  note: string
  face_threshold: number | null
  face_count: number
  photo_face_id: number | null
  merged_into_id: number | null
  enrollment_complete: boolean | null
  first_seen_at: string | null
  last_seen_at: string | null
  created_at: string | null
}
export interface Face { id: number; quality: number; pose: string; camera_id: string | null; source: string; has_image: boolean; created_at: string | null }
export interface Enrollment { count: number; poses: Record<string, number>; required_poses: string[]; missing_poses: string[]; min_faces: number; complete: boolean }
export const faceUrl = (pid: number, fid: number) => `/api/persons/${pid}/faces/${fid}/image`
export const personPath = (p: { id: number; role: PersonRole }) => (p.role === 'mehmon' ? `/persons/${p.id}` : `/staff/${p.id}`)
export interface SessionBrief { id: number; started_at: string; ended_at: string | null; status: 'open' | 'closed'; ambiguous: boolean }
export interface PersonDetail extends Person {
  faces: Face[]; enrollment: Enrollment; sessions: SessionBrief[]; session_count: number; event_count: number
}
export interface FaceAddResult { filename: string; ok: boolean; error: string | null; face: Face | null }
export const poseLabel: Record<string, string> = {
  old: 'Old', chap: 'Chap', "o'ng": "O'ng", yuqori: 'Yuqoridan', past: 'Pastdan', "ko'zoynak": "Ko'zoynak",
}
export interface FaceSettings {
  vote: number; vote_margin: number; votes_to_accept: number; dominance: number; unknown: number; new_frames: number
  revoke_below: number; revoke_frames: number; min_quality: number; min_norm: number; gallery_norm: number
  sface_shift: number; ensemble: boolean; auto_add: boolean; max_auto_vectors: number
}

/** Sozlamalar → "Ma'lumot yig'ish va video" (`/api/settings/capture`). */
export interface CaptureSettings { label_images: boolean; staged_videos: boolean; session_video: boolean }

export interface AppearanceSettings {
  threshold: number; margin: number; reid_weight: number; color_veto: number; min_quality: number; add_quality: number
  add_max_similar: number; max_samples: number; samples_to_decide: number; memory_s: number
}

// --- Sessiyalar va hodisalar ---
export type EventType =
  | 'session_open' | 'session_close' | 'desk_take' | 'desk_put' | 'desk_pass' | 'desk_cross' | 'stranger' | 'hand_contact' | 'money_transfer'
  | 'handshake' | 'item_transfer' | 'after_hours' | 'camera_offline' | 'camera_blocked' | 'camera_frozen' | 'camera_moved'
export const eventTypeLabel: Record<EventType, string> = {
  session_open: 'Sessiya ochildi', session_close: 'Sessiya tugadi', desk_take: 'Mijoz stoldan oldi', desk_put: "Mijoz stolga qo'ydi", desk_pass: "Stol orqali o'tkazish", desk_cross: 'Kassir tomoniga o\'tish', stranger: 'Begona odam kassir joyida',
  hand_contact: "Qo'llar uchrashdi", money_transfer: 'Pul oldi-berdi', handshake: "So'rashish", item_transfer: 'Narsa uzatish',
  after_hours: 'Ishdan tashqari vaqtda', camera_offline: 'Kamera uzildi', camera_blocked: 'Kamera to\'sildi',
  camera_frozen: 'Kadr qotdi', camera_moved: 'Kamera surildi',
}
export type EventStatus = 'pending' | 'confirmed' | 'changed' | 'rejected'
export const eventStatusLabel: Record<EventStatus, string> = {
  pending: 'Tekshirilmoqda', confirmed: 'Tasdiqlangan', changed: "O'zgartirilgan", rejected: 'Rad etilgan',
}
export const closeReasonLabel: Record<string, string> = {
  exit_line: 'Eshikdan chiqdi', timeout: "Ko'rinmay qoldi", split: "Bo'lindi", merged: 'Birlashtirildi', manual: "Qo'lda / to'xtatildi",
}
export const methodLabel: Record<string, string> = {
  YUZ: 'Yuz', KIYIM: 'Kiyim', POL: 'Joylashuv', TANA: 'Tana', KUZATUV: 'Kuzatuv', JOY: 'Joy va vaqt', "QO'LDA": "Qo'lda", NOANIQ: 'Noaniq',
}
export interface SessionRow {
  id: number; status: 'open' | 'closed'; started_at: string; ended_at: string | null; duration_s: number | null
  close_reason: string | null; person_id: number | null; person_name: string | null; person_role: PersonRole | null; photo_face_id: number | null
  faceless: boolean; ambiguous: boolean; split_from_id: number | null; methods: string[]; event_count: number
  till: number | null; cashier_id: number | null; cashier_name: string | null; entered_at: string | null; left_at: string | null
}
export interface Review { id?: number; correct: boolean; comment: string; user: string | null; at: string | null; moved_to_session_id: number | null }
export interface EventRow {
  id: number; type: EventType; at: string; ended_at: string | null; camera_id: string | null; till: number | null
  session_id: number | null; person_id: number | null; person_name: string | null; methods: string[] | null
  confidence: number; severity: number; status: EventStatus; silent: boolean; has_image: boolean; has_clip: boolean
  data: Record<string, unknown> | null; review: Review | null
}
export interface EventDetail extends EventRow {
  reviews: Review[]; candidate_session_ids: number[] | null; counterpart_session_id: number | null; stage2_result: Record<string, unknown> | null
}
export interface SessionLinkRow {
  id: number; at: string; camera_id: string | null; person_id: number | null; methods: string[]; confidence: number
  candidates: Record<string, unknown>[] | null; superseded: boolean; unlinked_reason: string | null; by_user: string | null
  evidence: { gid?: number; cameras?: Record<string, number> } | null
}
export interface SessionDetailT extends SessionRow {
  links: SessionLinkRow[]
  samples: { id: number; camera_id: string | null; view: string; full_body: boolean; captured_at: string; has_image: boolean }[]
  tracks: { id: number; camera_id: string; local_id: number; started_at: string; ended_at: string | null }[]
  events: EventRow[]
  splits: number[]
}
export interface SessionVideoT { name: string; camera_id: string; part: number; size: number; start: string | null }

// qo'l uchrashuvini belgilash (Telegram tugmalari bilan bir xil)
export const HAND_TYPES: EventType[] = ['hand_contact', 'money_transfer', 'handshake', 'item_transfer']
export const LABEL_CODES: { code: 'm' | 'h' | 'o' | 'x'; label: string; type: EventType | null }[] = [
  { code: 'm', label: '💵 Pul', type: 'money_transfer' },
  { code: 'h', label: '🤝 Salomlashish', type: 'handshake' },
  { code: 'o', label: '📦 Boshqa', type: 'item_transfer' },
  { code: 'x', label: '❌ Xato', type: null },
]
const SEEN: Record<string, string> = { cashier: 'faqat kassir kamerasi', customer: 'faqat mijoz kamerasi' }
/** Hodisani qaysi kamera ko'rgani va kim bergani (kassir bo'lmasa). */
export function eventNote(e: EventRow): string {
  const d = (e.data ?? {}) as { views?: string[]; from_role?: string; missed?: boolean; ambiguous?: boolean; after_hours?: boolean }
  const out: string[] = []
  if (d.missed) out.push("qo'lda qo'shilgan")
  if (d.views?.length) out.push(d.views.length > 1 ? 'ikkala kamera' : SEEN[d.views[0]] ?? '')
  if (HAND_TYPES.includes(e.type) && d.from_role === 'other') out.push('⚠️ bergan: kassir emas')
  if (HAND_TYPES.includes(e.type) && d.from_role === 'staff') out.push('bergan: xodim')
  if (d.ambiguous) out.push('kimniki ekani noaniq')
  if (d.after_hours) out.push('ishdan tashqari')
  return out.filter(Boolean).join(' · ')
}
export interface Page<T> { total: number; items: T[] }
export function fmtDuration(s: number | null | undefined) {
  if (s == null) return '—'
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60
  return h ? `${h} soat ${m} daq` : m ? `${m} daq ${sec} s` : `${sec} s`
}
