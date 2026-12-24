.DEFAULT_GOAL := help

PYTHON ?= python3
INPUTS ?= inputs
OUT ?=
JOBS ?= 1
RUN ?=

export PYTHON INPUTS OUT JOBS RUN
export PYTHONPATH := $(CURDIR)/src

export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export CUDA_VISIBLE_DEVICES :=

CLI = "$$PYTHON" -B -m relu_jump

.PHONY: help reproduce verify-data tables smoke replay grid preflight train
.PHONY: formulas test lint typecheck check compare replay-weights
.PHONY: population check-population

help:
	@printf '%s\n' \
	  'make reproduce                     - четыре таблицы статьи без обучения' \
	  'make reproduce OUT=runs/report     - сохранить таблицы в новом каталоге' \
	  'make verify-data                   - проверить ошибки, спектры и контрольные направления'

	@printf '%s\n' \
	  'make population OUT=runs/population JOBS=4 - сравнить 64 шага в каждой из 3909 точек' \
	  'make check-population              - проверить ошибки для всех шагов автоматическим дифференцированием'

	@printf '%s\n' \
	  'make replay-weights OUT=runs/weights - пересчитать таблицы по весам' \
	  'make compare INPUTS=inputs OUT=runs/compare - пересчитать таблицы с обучением' \
	  'Для одного запуска укажите RUN=A-digits-11001, для параллельных — JOBS=4.'

	@printf '%s\n' \
	  'make tables OUT=runs/details       - подробные таблицы CSV и TeX' \
	  'make smoke OUT=runs/demo           - шесть синтетических примеров' \
	  'make replay OUT=runs/demo          - повторить расчёт по результату smoke'

	@printf '%s\n' \
	  'make verify-recordings             - контрольные суммы всех 20 архивов' \
	  'make replay-recordings OUT=runs/probes - пересчитать измерения без обучения' \
	  'make retrain-recordings OUT=runs/fit   - восстановить архивы из исходных данных' \
	  'Для одного архива укажите RUN=digits-101; JOBS задаёт число процессов (1–4).'

	@printf '%s\n' \
	  'make grid                          - план опытов без чтения изображений' \
	  'make preflight INPUTS=inputs       - проверить наборы данных и контрольные панели' \
	  'make train RUN=A-digits-11001 OUT=runs/one - обучить одну сеть и проверить измерения'

	@printf '%s\n' \
	  'make formulas                      - независимые расчёты на синтетических сетях' \
	  'make test-training INPUTS=inputs   - проверить запуск train на digits' \
	  'make test                          - тесты пакета'

	@printf '%s\n' \
	  'make lint / typecheck / check      - Ruff, mypy или весь набор проверок' \
	  'PYTHON задаёт интерпретатор. Для train требуются RUN и новый каталог OUT.'

reproduce:
	@if test -n "$$OUT"; then $(CLI) reproduce --output "$$OUT"; else $(CLI) reproduce; fi

verify-data:
	@$(CLI) verify-data

tables:
	@$(CLI) tables --out "$${OUT:-runs/tables}"

smoke:
	@$(CLI) smoke run --out "$${OUT:-runs}/smoke"

replay:
	@$(CLI) smoke replay --input "$${OUT:-runs}/smoke" --out "$${OUT:-runs}/replay"

grid:
	@$(CLI) grid dry-run --design 3x3 --out "$${OUT:-runs}/plan.json"

preflight:
	@$(CLI) grid preflight --design 3x3 --inputs "$$INPUTS" --out "$${OUT:-runs}/grid.json"

population:
	@test -n "$$OUT" || { echo 'Укажите новый каталог OUT' >&2; exit 2; }
	@$(CLI) population --output "$$OUT" --jobs "$$JOBS"

check-population:
	@$(CLI) check-population

replay-weights:
	@test -n "$$OUT" || { echo 'Укажите новый каталог OUT' >&2; exit 2; }
	@$(CLI) compare --weights --output "$$OUT" --jobs "$$JOBS" $${RUN:+--run "$$RUN"}

compare:
	@test -n "$$OUT" || { echo 'Укажите новый каталог OUT' >&2; exit 2; }
	@$(CLI) compare --inputs "$$INPUTS" --output "$$OUT" --jobs "$$JOBS" $${RUN:+--run "$$RUN"}

train:
	@test -n "$$OUT" && test -n "$$RUN" || { echo 'Укажите RUN и новый каталог OUT' >&2; exit 2; }
	@$(CLI) train --inputs "$$INPUTS" --output "$$OUT" --run "$$RUN" --jobs "$$JOBS"

.PHONY: verify-recordings replay-recordings retrain-recordings
verify-recordings:
	@$(CLI) diagnostic verify $${RUN:+--run "$$RUN"}

replay-recordings:
	@test -n "$$OUT" || { echo 'Укажите новый каталог OUT' >&2; exit 2; }
	@$(CLI) diagnostic replay --output "$$OUT" --jobs "$$JOBS" $${RUN:+--run "$$RUN"}

retrain-recordings:
	@test -n "$$OUT" || { echo 'Укажите новый каталог OUT' >&2; exit 2; }
	@$(CLI) diagnostic retrain --inputs "$$INPUTS" --output "$$OUT" --jobs "$$JOBS" $${RUN:+--run "$$RUN"}

formulas:
	@$(CLI) check-formulas

test:
	"$$PYTHON" -B -m pytest -q

lint:
	"$$PYTHON" -m ruff check src tests
	"$$PYTHON" -m ruff format --check src tests

typecheck:
	"$$PYTHON" -m mypy src tests

check: lint typecheck test reproduce verify-data

.PHONY: test-training
test-training:
	@test -f "$$INPUTS/digits/digits.csv.gz" || { echo 'Не найден файл digits/digits.csv.gz в INPUTS' >&2; exit 2; }
	RELU_TRAIN_INPUTS="$$INPUTS" "$$PYTHON" -B -m pytest -q tests/test_public_cli.py::test_public_training_from_original_digits
