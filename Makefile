# Kassa: asosiy buyruqlar
#   make start    - barcha xizmatlar: PostgreSQL/Redis tekshiruvi, migratsiya, frontend build,
#                   web (backend + panel, :8801), vision, desk, recorder, notifier
#   make stop     - ishga tushirilgan xizmatlarni to'xtatish
#   make status | restart | logs
#   make autostart - tizim yonganda o'zi ishga tushsin (autostart-off: bekor qilish)
# Faqat ba'zi xizmatlar: make start SERVICES="web notifier"
#   make push   - barcha o'zgarishlarni commit qilib GitHub'ga yuklash (default comment: ".")
#   make update - GitHub'dan oxirgi versiyani PC'ga yuklab olish

SERVICES ?= web vision desk recorder notifier
export SERVICES

.PHONY: autostart autostart-off start stop restart status logs install build test lint dev-frontend push update

start:
	@deploy/run.sh start

stop:
	@deploy/run.sh stop

restart:
	@deploy/run.sh restart

status:
	@deploy/run.sh status

logs:
	@deploy/run.sh logs

autostart:
	@deploy/autostart.sh install

autostart-off:
	@deploy/autostart.sh remove

install:  ## Python va frontend kutubxonalari
	uv sync
	cd frontend && npm ci --no-audit --no-fund

build:  ## frontend build
	cd frontend && npm run build

test:
	uv run pytest -q
	cd frontend && npx vitest run

lint:
	uv run ruff check . && uv run ruff format --check app tools tests train
	cd frontend && npx oxlint src && npx tsc -b

dev-frontend:  ## frontend ishlab chiqish serveri (:5173, API -> :8801)
	cd frontend && npm run dev

push:  ## barcha o'zgarishlarni commit qilib, GitHub'ga yuklash (MSG="..." bilan comment berish mumkin)
	git add -A
	git diff --cached --quiet || git commit -m "$${MSG:-.}"
	git push origin HEAD

update:  ## GitHub'dagi oxirgi versiyani PC'ga yuklash
	git pull --ff-only
