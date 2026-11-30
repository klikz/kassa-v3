import {
  Activity, BarChart3, Bell, CalendarClock, Camera, ClipboardList, LayoutDashboard, Map, ScrollText,
  Clapperboard, Images, Settings, ShieldCheck, UserCog, Users, Video,
  type LucideIcon,
} from 'lucide-react'
import type { Role } from '@/api/client'

export interface NavItem {
  to: string
  label: string
  icon: LucideIcon
  roles: Role[]
  group: string
}

const all: Role[] = ['admin', 'kuzatuvchi']
const admin: Role[] = ['admin']

export const navItems: NavItem[] = [
  { to: '/', label: 'Boshqaruv paneli', icon: LayoutDashboard, roles: all, group: 'Kuzatuv' },
  { to: '/live', label: 'Jonli kuzatuv', icon: Video, roles: all, group: 'Kuzatuv' },
  { to: '/sessions', label: 'Sessiyalar', icon: Activity, roles: all, group: 'Kuzatuv' },
  { to: '/events', label: 'Hodisalar', icon: Bell, roles: all, group: 'Kuzatuv' },
  { to: '/persons', label: 'Shaxslar', icon: Users, roles: all, group: 'Odamlar' },
  { to: '/staff', label: 'Xodimlar', icon: ClipboardList, roles: all, group: 'Odamlar' },
  { to: '/accuracy', label: 'Aniqlik', icon: BarChart3, roles: all, group: 'Odamlar' },
  { to: '/floorplan', label: 'Xona chizmasi', icon: Map, roles: all, group: 'Sozlash' },
  { to: '/cameras', label: 'Kameralar', icon: Camera, roles: admin, group: 'Sozlash' },
  { to: '/schedule', label: 'Ish jadvali', icon: CalendarClock, roles: admin, group: 'Sozlash' },
  { to: '/staged', label: 'Sahnalashtirish', icon: Clapperboard, roles: admin, group: 'Sozlash' },
  { to: '/labeling', label: 'Rasm belgilash', icon: Images, roles: admin, group: 'Sozlash' },
  { to: '/settings', label: 'Sozlamalar', icon: Settings, roles: admin, group: 'Sozlash' },
  { to: '/users', label: 'Foydalanuvchilar', icon: UserCog, roles: admin, group: 'Tizim' },
  { to: '/audit', label: 'Amallar jurnali', icon: ScrollText, roles: admin, group: 'Tizim' },
  { to: '/profile', label: 'Profil', icon: ShieldCheck, roles: all, group: 'Tizim' },
]

export function navFor(role: Role | undefined): NavItem[] {
  return role ? navItems.filter((n) => n.roles.includes(role)) : []
}
