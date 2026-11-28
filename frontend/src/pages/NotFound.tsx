import { Link } from 'react-router-dom'
import { Button } from '@/components/ui'

export default function NotFound() {
  return (
    <div className="flex flex-col items-center gap-3 py-24 text-center">
      <div className="text-5xl font-semibold text-zinc-300 dark:text-zinc-700">404</div>
      <div className="text-sm text-zinc-500">Sahifa topilmadi</div>
      <Link to="/">
        <Button variant="secondary">Bosh sahifa</Button>
      </Link>
    </div>
  )
}
