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
