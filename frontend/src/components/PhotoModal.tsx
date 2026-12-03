import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api, faceUrl, personPath, type Person, type PersonDetail } from '@/api/client'
import { Alert, Button, Modal } from '@/components/ui'

type PhotoPerson = Pick<Person, 'id' | 'name' | 'role' | 'photo_face_id'>

// Katta rasm; shaxsning boshqa yuzlari pastda, bosib almashtiriladi.
export function PhotoModal({ person, onClose }: { person: PhotoPerson; onClose: () => void }) {
  const [face, setFace] = useState(person.photo_face_id!)
  const detail = useQuery({ queryKey: ['person', person.id], queryFn: () => api<PersonDetail>(`/api/persons/${person.id}`) })
  const faces = detail.data?.faces.filter((f) => f.has_image) ?? []
  return (
    <Modal open onClose={onClose} title={person.name}>
      <div className="space-y-3">
        <img src={faceUrl(person.id, face)} alt={person.name} className="aspect-square w-full rounded-md bg-zinc-100 object-contain dark:bg-zinc-800" />
        {detail.isError && <Alert tone="red">{detail.error.message}</Alert>}
        {faces.length > 1 && (
          <div className="grid max-h-40 grid-cols-6 gap-2 overflow-y-auto p-1">
            {faces.map((f) => (
              <button key={f.id} type="button" aria-label={`Yuz #${f.id}`} onClick={() => setFace(f.id)}
                className={`rounded-md ${f.id === face ? 'ring-2 ring-sky-600' : ''}`}>
                <img src={faceUrl(person.id, f.id)} alt="" loading="lazy" className="aspect-square w-full rounded-md object-cover" />
              </button>
            ))}
          </div>
        )}
        <div className="flex justify-end gap-2">
          <Link className="inline-flex h-9 items-center px-3 text-sm text-sky-600 hover:underline" to={personPath(person)}>Batafsil</Link>
          <Button variant="secondary" onClick={onClose}>Yopish</Button>
        </div>
      </div>
    </Modal>
  )
}
