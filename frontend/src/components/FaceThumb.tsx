import { UserRound } from 'lucide-react'
import { faceUrl, type Person } from '@/api/client'

// Shaxsning kichik rasmi; rasmi bo'lmasa odam belgisi.
export function FaceThumb({ person }: { person: Pick<Person, 'id' | 'photo_face_id'> }) {
  return person.photo_face_id ? (
    <img src={faceUrl(person.id, person.photo_face_id)} alt="" loading="lazy" className="size-14 shrink-0 rounded-md object-cover" />
  ) : (
    <span className="flex size-14 shrink-0 items-center justify-center rounded-md bg-zinc-100 text-zinc-400 dark:bg-zinc-800" title="Rasm yo'q"><UserRound className="size-6" /></span>
  )
}
