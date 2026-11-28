// API so'rovlari: cookie orqali sessiya, o'zgartiruvchi so'rovlarda CSRF sarlavhasi.

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function csrfToken(): string {
  const m = document.cookie.match(/(?:^|;\s*)kassa_csrf=([^;]+)/)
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
  { value: 'ignore', label: "E'tiborsiz joy", kind: 'polygon', color: '#71717a' },
  { value: 'custom', label: 'Boshqa', kind: 'polygon', color: '#ec4899' },
]
