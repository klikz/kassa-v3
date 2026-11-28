import { Construction } from 'lucide-react'
import { Card, PageHeader } from '@/components/ui'

export default function Placeholder({ title, task }: { title: string; task: string }) {
  return (
    <>
      <PageHeader title={title} />
      <Card className="flex flex-col items-center gap-2 py-16 text-center text-sm text-zinc-500">
        <Construction className="size-8 text-zinc-300 dark:text-zinc-700" />
        <div className="font-medium text-zinc-700 dark:text-zinc-300">Bu sahifa hali tayyor emas</div>
        <div>Rejadagi task: {task}</div>
      </Card>
    </>
  )
}
