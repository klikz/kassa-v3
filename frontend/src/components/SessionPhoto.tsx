import { useState } from 'react'
import type { SessionRow } from '@/api/client'
import { FaceThumb } from '@/components/FaceThumb'
import { PhotoModal } from '@/components/PhotoModal'

// Sessiyadagi odamning yuzi; bosilsa kattalashadi. Yuzsiz sessiyada odam belgisi.
export function SessionPhoto({ session: s }: { session: SessionRow }) {
  const [open, setOpen] = useState(false)
  const thumb = <FaceThumb person={{ id: s.person_id ?? 0, photo_face_id: s.photo_face_id }} />
  if (!s.person_id || !s.person_role || !s.photo_face_id) return thumb
  const person = { id: s.person_id, name: s.person_name ?? '', role: s.person_role, photo_face_id: s.photo_face_id }
  return (
    <>
      <button type="button" className="block shrink-0 cursor-zoom-in" aria-label={`${person.name} rasmini ko'rish`} onClick={() => setOpen(true)}>
        {thumb}
      </button>
      {open && <PhotoModal person={person} onClose={() => setOpen(false)} />}
    </>
  )
}
