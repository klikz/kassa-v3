import { useQuery } from '@tanstack/react-query'
import { api, type CaptureSettings } from '@/api/client'

export const CAPTURE_KEY = ['settings', 'capture']

/** Ma'lumot yig'ish va video saqlash sozlamasi (yuklanguncha `undefined`). */
export function useCapture() {
  return useQuery({ queryKey: CAPTURE_KEY, queryFn: () => api<CaptureSettings>('/api/settings/capture'), staleTime: 60_000 }).data
}
