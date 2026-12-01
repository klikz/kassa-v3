import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Check, MoveRight, X } from 'lucide-react'
import { api, eventTypeLabel, methodLabel, type EventDetail as EventDetailT } from '@/api/client'
import { useIsAdmin } from '@/hooks/auth'
import { fmtDate } from '@/lib/utils'
import { StatusBadge } from '@/pages/Events'
import { Alert, Badge, Button, Card, ErrorState, Input, Label, Loading, PageHeader } from '@/components/ui'

export default function EventDetail() {
  const { id } = useParams()
  const isAdmin = useIsAdmin()
  const qc = useQueryClient()
  const key = ['event', id]
  const q = useQuery({ queryKey: key, queryFn: () => api<EventDetailT>(`/api/events/${id}`) })
  const [comment, setComment] = useState('')
  const [target, setTarget] = useState('')
  const done = (d: EventDetailT) => { qc.setQueryData(key, d); qc.invalidateQueries({ queryKey: ['events'] }); setComment(''); setTarget('') }
  const review = useMutation({ mutationFn: (correct: boolean) => api<EventDetailT>(`/api/events/${id}/review`, { json: { correct, comment } }), onSuccess: done })
  const move = useMutation({ mutationFn: () => api<EventDetailT>(`/api/events/${id}/move`, { json: { session_id: Number(target), comment } }), onSuccess: done })
  if (q.isPending) return <Loading />
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />
  const e = q.data
  return (
    <>
      <Link to="/events" className="self-start mb-2 inline-flex items-center gap-1 text-sm text-zinc-500 hover:underline"><ArrowLeft className="size-4" /> Hodisalar</Link>
      <PageHeader title={eventTypeLabel[e.type]} description={`${fmtDate(e.at)}${e.camera_id ? ` · ${e.camera_id}` : ''}${e.till ? ` · ${e.till}-kassa` : ''}`} actions={<StatusBadge e={e} />} />
      <div className="grid flex-1 gap-4 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-2">
          {e.has_clip && <Card className="p-3"><video controls preload="metadata" className="max-h-[calc(100svh-14rem)] w-full rounded" src={`/api/events/${e.id}/clip`} /></Card>}
          {e.has_image && <Card className="p-3"><img alt="Hodisa kadri" className="max-h-[calc(100svh-14rem)] w-full rounded object-contain" src={`/api/events/${e.id}/image`} /></Card>}
          {!e.has_clip && !e.has_image && <Card className="p-5 text-sm text-zinc-500">Bu hodisa uchun rasm yoki klip saqlanmagan.</Card>}
        </div>
        <div className="space-y-4">
          <Card className="space-y-2 p-5 text-sm">
            <div>Kim: {e.person_id ? <Link className="font-medium hover:underline" to={`/persons/${e.person_id}`}>{e.person_name}</Link> : <span className="text-zinc-500">noma'lum</span>}</div>
            <div>Sessiya: {e.session_id ? <Link className="hover:underline" to={`/sessions/${e.session_id}`}>S{e.session_id}</Link> : '—'}</div>
            {e.counterpart_session_id && <div>Ikkinchi tomon: <Link className="hover:underline" to={`/sessions/${e.counterpart_session_id}`}>S{e.counterpart_session_id}</Link></div>}
            {e.candidate_session_ids && e.candidate_session_ids.length > 0 && (
              <div>Nomzod sessiyalar: {e.candidate_session_ids.map((x) => <Link key={x} className="mr-1 hover:underline" to={`/sessions/${x}`}>S{x}</Link>)}</div>
            )}
            {e.confidence > 0 && <div>Ishonch: {Math.round(e.confidence * 100)}%</div>}
            {e.methods && <div className="flex flex-wrap gap-1">{e.methods.map((m) => <Badge key={m}>{methodLabel[m] ?? m}</Badge>)}</div>}
            {e.silent && <div className="text-zinc-500">Ovozsiz rejimda yozilgan (xabar yuborilmagan).</div>}
          </Card>
          {isAdmin && (
            <Card className="space-y-3 p-5">
              <h2 className="text-sm font-semibold">Tekshiruv</h2>
              <label className="block"><Label hint="(ixtiyoriy)">Izoh</Label><Input value={comment} onChange={(ev) => setComment(ev.target.value)} /></label>
              <div className="flex gap-2">
                <Button onClick={() => review.mutate(true)} loading={review.isPending && review.variables}><Check className="size-4" /> To'g'ri</Button>
                <Button variant="secondary" onClick={() => review.mutate(false)} loading={review.isPending && !review.variables}><X className="size-4" /> Noto'g'ri</Button>
              </div>
              <form className="flex items-end gap-2" onSubmit={(ev) => { ev.preventDefault(); if (target) move.mutate() }}>
                <label className="block flex-1"><Label hint="(sessiya raqami)">Boshqa sessiyaga ko'chirish</Label><Input type="number" min={1} placeholder="Masalan 12" value={target} onChange={(ev) => setTarget(ev.target.value)} /></label>
                <Button type="submit" variant="secondary" disabled={!target} loading={move.isPending}><MoveRight className="size-4" /> Ko'chirish</Button>
              </form>
              {(review.isError || move.isError) && <Alert tone="red">{(review.error ?? move.error)?.message}</Alert>}
            </Card>
          )}
          {e.reviews.length > 0 && (
            <Card className="p-5">
              <h2 className="mb-2 text-sm font-semibold">Belgilar tarixi</h2>
              <ul className="space-y-1 text-sm">
                {e.reviews.map((r, i) => (
                  <li key={r.id ?? i}>
                    {r.moved_to_session_id ? <>S{r.moved_to_session_id} ga ko'chirildi</> : r.correct ? <Badge tone="green">To'g'ri</Badge> : <Badge tone="red">Noto'g'ri</Badge>}
                    <span className="text-zinc-500"> · {r.user} · {fmtDate(r.at)}</span>
                    {r.comment && <div className="text-zinc-600 dark:text-zinc-400">{r.comment}</div>}
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      </div>
    </>
  )
}
