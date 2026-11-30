import { lazy, Suspense, type ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Navigate, Outlet, Route, Routes, useLocation } from 'react-router-dom'
import { ApiError, type Role } from '@/api/client'
import Layout from '@/components/Layout'
import { ErrorState, Loading } from '@/components/ui'
import { useMe } from '@/hooks/auth'
import Cameras from '@/pages/Cameras'
import Login from '@/pages/Login'
import NotFound from '@/pages/NotFound'
import Profile from '@/pages/Profile'
import Schedule from '@/pages/Schedule'
import Settings from '@/pages/Settings'
import UserDetail from '@/pages/UserDetail'
import Users from '@/pages/Users'

const Zones = lazy(() => import('@/pages/Zones'))
const Staff = lazy(() => import('@/pages/Staff'))
const StaffDetail = lazy(() => import('@/pages/StaffDetail'))
const Persons = lazy(() => import('@/pages/Persons'))
const Live = lazy(() => import('@/pages/Live'))
const Sessions = lazy(() => import('@/pages/Sessions'))
const Dashboard = lazy(() => import('@/pages/Dashboard'))
const Audit = lazy(() => import('@/pages/Audit'))
const Staged = lazy(() => import('@/pages/Staged'))
const Labeling = lazy(() => import('@/pages/Labeling'))
const Accuracy = lazy(() => import('@/pages/Accuracy'))
const SessionDetail = lazy(() => import('@/pages/SessionDetail'))
const Events = lazy(() => import('@/pages/Events'))
const EventDetail = lazy(() => import('@/pages/EventDetail'))
const Floorplan = lazy(() => import('@/pages/Floorplan'))

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (n, e) => !(e instanceof ApiError && [401, 403, 404].includes(e.status)) && n < 2,
      refetchOnWindowFocus: false,
    },
  },
})

function RequireAuth() {
  const me = useMe()
  const loc = useLocation()
  if (me.isPending) return <Loading />
  if (me.isError) return <ErrorState error={me.error} onRetry={() => me.refetch()} />
  if (!me.data) return <Navigate to="/login" replace state={{ from: loc.pathname + loc.search }} />
  return <Outlet />
}

function RequireRole({ role, children }: { role: Role; children: ReactNode }) {
  const { data } = useMe()
  if (data?.role !== role) return <ErrorState error={new Error("Bu sahifa faqat admin uchun")} />
  return <>{children}</>
}

const admin = (el: ReactNode) => <RequireRole role="admin">{el}</RequireRole>

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route element={<RequireAuth />}>
            <Route element={<Layout />}>
              <Route index element={<Suspense fallback={<Loading />}><Dashboard /></Suspense>} />
              <Route path="live" element={<Suspense fallback={<Loading />}><Live /></Suspense>} />
              <Route path="live/:cameraId" element={<Suspense fallback={<Loading />}><Live /></Suspense>} />
              <Route path="sessions" element={<Suspense fallback={<Loading />}><Sessions /></Suspense>} />
              <Route path="sessions/:id" element={<Suspense fallback={<Loading />}><SessionDetail /></Suspense>} />
              <Route path="events" element={<Suspense fallback={<Loading />}><Events /></Suspense>} />
              <Route path="events/:id" element={<Suspense fallback={<Loading />}><EventDetail /></Suspense>} />
              <Route path="persons" element={<Suspense fallback={<Loading />}><Persons /></Suspense>} />
              <Route path="persons/:id" element={<Suspense fallback={<Loading />}><StaffDetail /></Suspense>} />
              <Route path="staff" element={<Suspense fallback={<Loading />}><Staff /></Suspense>} />
              <Route path="staff/:id" element={<Suspense fallback={<Loading />}><StaffDetail /></Suspense>} />
              <Route path="floorplan" element={<Suspense fallback={<Loading />}><Floorplan /></Suspense>} />
              <Route path="accuracy" element={<Suspense fallback={<Loading />}><Accuracy /></Suspense>} />
              <Route path="cameras" element={admin(<Cameras />)} />
              <Route path="cameras/:id/zones" element={admin(<Suspense fallback={<Loading />}><Zones /></Suspense>)} />
              <Route path="schedule" element={admin(<Schedule />)} />
              <Route path="settings" element={admin(<Settings />)} />
              <Route path="users" element={admin(<Users />)} />
              <Route path="users/:id" element={admin(<UserDetail />)} />
              <Route path="staged" element={admin(<Suspense fallback={<Loading />}><Staged /></Suspense>)} />
              <Route path="labeling" element={admin(<Suspense fallback={<Loading />}><Labeling /></Suspense>)} />
              <Route path="audit" element={admin(<Suspense fallback={<Loading />}><Audit /></Suspense>)} />
              <Route path="profile" element={<Profile />} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Route>
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
