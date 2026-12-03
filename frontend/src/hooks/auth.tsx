import { useQuery, useQueryClient } from '@tanstack/react-query'
import { api, ApiError, type Me } from '@/api/client'

export function useMe() {
  return useQuery<Me | null>({
    queryKey: ['me'],
    queryFn: async () => {
      try {
        return await api<Me>('/api/auth/me')
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return null
        throw e
      }
    },
    staleTime: 60_000,
    // server kim ulanganini shu so'rovlardan biladi (foydalanuvchilar sahifasi, "Ulangan")
    refetchInterval: 30_000,
    refetchIntervalInBackground: true,
  })
}

export function useIsAdmin() {
  return useMe().data?.role === 'admin'
}

export function useLogout() {
  const qc = useQueryClient()
  return async () => {
    await api('/api/auth/logout', { method: 'POST' })
    qc.clear()
    qc.setQueryData(['me'], null)
  }
}
