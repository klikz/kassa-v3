import { useState } from 'react'
import { Link, NavLink, Outlet } from 'react-router-dom'
import { LogOut, Menu, Moon, ScanFace, Sun, X } from 'lucide-react'
import { roleLabel } from '@/api/client'
import { useLogout, useMe } from '@/hooks/auth'
import { useTheme } from '@/hooks/theme'
import { cn } from '@/lib/utils'
import { navFor } from './nav'
import { Alert, Button } from './ui'

export default function Layout() {
  const { data: me } = useMe()
  const logout = useLogout()
  const { theme, toggle } = useTheme()
  const [open, setOpen] = useState(false)
  const items = navFor(me?.role)
  const groups = [...new Set(items.map((i) => i.group))]

  const sidebar = (
    <nav className="flex h-full flex-col gap-4 overflow-y-auto p-3">
      <Link to="/" className="flex items-center gap-2 px-2 py-1 text-base font-semibold" onClick={() => setOpen(false)}>
        <ScanFace className="size-5" /> Kassa nazorati
      </Link>
      {groups.map((g) => (
        <div key={g}>
          <div className="px-2 pb-1 text-xs font-medium tracking-wide text-zinc-400 uppercase">{g}</div>
          {items
            .filter((i) => i.group === g)
            .map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                onClick={() => setOpen(false)}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-2 rounded-md px-2 py-1.5 text-sm text-zinc-600 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-zinc-800',
                    isActive && 'bg-zinc-100 font-medium text-zinc-900 dark:bg-zinc-800 dark:text-zinc-100',
                  )
                }
              >
                <Icon className="size-4" />
                {label}
              </NavLink>
            ))}
        </div>
      ))}
    </nav>
  )

  return (
    <div className="flex min-h-svh">
      <aside className="sticky top-0 hidden h-svh w-60 shrink-0 border-r border-zinc-200 bg-white lg:block dark:border-zinc-800 dark:bg-zinc-900">
        {sidebar}
      </aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden" onClick={() => setOpen(false)}>
          <div className="absolute inset-0 bg-black/40" />
          <aside
            className="absolute inset-y-0 left-0 w-64 bg-white shadow-xl dark:bg-zinc-900"
            onClick={(e) => e.stopPropagation()}
          >
            {sidebar}
          </aside>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-2 border-b border-zinc-200 bg-white/80 px-4 backdrop-blur dark:border-zinc-800 dark:bg-zinc-950/80">
          <Button variant="ghost" className="lg:hidden" onClick={() => setOpen(!open)} aria-label="Menyu">
            {open ? <X className="size-5" /> : <Menu className="size-5" />}
          </Button>
          <div className="flex-1" />
          <Button variant="ghost" onClick={toggle} aria-label="Mavzuni almashtirish" title="Mavzu">
            {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </Button>
          {me && (
            <div className="hidden text-right text-sm leading-tight sm:block">
              <div className="font-medium">{me.full_name || me.username}</div>
              <div className="text-xs text-zinc-500">{roleLabel[me.role]}</div>
            </div>
          )}
          <Button variant="ghost" onClick={logout} aria-label="Chiqish" title="Chiqish">
            <LogOut className="size-4" />
          </Button>
        </header>
        {/* flex-col: sahifadagi `flex-1` blok ekranning qolgan balandligini egallaydi */}
        <main className="flex w-full flex-1 flex-col p-4 sm:p-6">
          {me && me.role !== 'admin' && (
            <div className="mb-3"><Alert tone="amber">Faqat ko'rish rejimi: o'zgartirish uchun admin huquqi kerak.</Alert></div>
          )}
          {me?.must_change_password && me.role === 'admin' && (
            <div className="mb-4">
              <Alert>
                Standart parol ishlatilmoqda. <Link className="font-medium underline" to="/profile">Profil</Link> sahifasida
                parolni almashtiring.
              </Alert>
            </div>
          )}
          <Outlet />
        </main>
      </div>
    </div>
  )
}
