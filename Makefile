PYTHON    := .venv/bin/python
LOG_DIR   := logs
LOG       := $(LOG_DIR)/recognizer.log
PID       := $(LOG_DIR)/recognizer.pid

# Optional overrides: make run DEVICE="EDIFIER" THRESHOLD=0.6 MARGIN=0.2 MIN_RMS=0.002
# Webhooks live in webhooks.toml (loaded automatically by run/start):
#           make webhook-add URL=https://example.com/hook SOUNDS="pull-up terrain"
#           make webhook-add URL=... SECRET_ENV=HOOK_SECRET MIN_SCORE=0.6
# One-off extra URLs without touching the file: make start WEBHOOK="https://..."
DEVICE    ?= HyperX
THRESHOLD ?=
MARGIN    ?=
MIN_RMS   ?=
WEBHOOK   ?=
URL       ?=
SOUNDS    ?=
SECRET_ENV ?=
MIN_SCORE ?=
ARGS := $(if $(DEVICE),--device $(DEVICE)) \
        $(if $(THRESHOLD),--threshold $(THRESHOLD)) \
        $(if $(MARGIN),--margin $(MARGIN)) \
        $(if $(MIN_RMS),--min-rms $(MIN_RMS)) \
        $(foreach url,$(WEBHOOK),--webhook $(url))

# Training: make train OUTPUT="Mac mini Speakers" TAKES=5
#           make train-manual SOUND=pull-up SECONDS=8
OUTPUT    ?=
TAKES     ?= 5
SOUND     ?=
SECONDS   ?= 6
TRAIN_ARGS := $(if $(DEVICE),--device $(DEVICE)) $(if $(OUTPUT),--output "$(OUTPUT)")

.DEFAULT_GOAL := help
.PHONY: help setup test devices run verbose start stop status logs clean \
        train train-noise train-manual untrain \
        webhooks webhook-add webhook-test

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "} {printf "  make %-13s %s\n", $$1, $$2}'

setup: .venv ## Create the venv and install dependencies
.venv: requirements.txt
	python3 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt
	@touch .venv

test: .venv ## Run the test suite
	$(PYTHON) -m pytest -q tests

devices: .venv ## List audio input/output devices
	$(PYTHON) recognizer.py --list-devices

train: .venv ## Record room noise + TAKES of each sound played on OUTPUT
	$(PYTHON) train.py $(TRAIN_ARGS) --takes $(TAKES)

train-noise: .venv ## Re-record only the room noise (when the room changes)
	$(PYTHON) train.py $(TRAIN_ARGS) --noise-only

train-manual: .venv ## Record one take of SOUND while you play it from your source
	@test -n "$(SOUND)" || (echo "usage: make train-manual SOUND=pull-up" && exit 1)
	$(PYTHON) train.py $(TRAIN_ARGS) --manual $(SOUND) --seconds $(SECONDS)

untrain: ## Delete all recorded takes and noise (back to the clean assets only)
	rm -rf train

run: .venv ## Listen in the foreground (Ctrl+C to stop), also writing logs/recognizer.log
	@mkdir -p $(LOG_DIR)
	$(PYTHON) -u recognizer.py $(ARGS) 2>&1 | tee -a $(LOG)

webhooks: .venv ## List the webhooks in webhooks.toml
	@$(PYTHON) webhooks.py list

webhook-add: .venv ## Add URL to webhooks.toml (optional SOUNDS, SECRET_ENV, MIN_SCORE)
	@test -n "$(URL)" || (echo "usage: make webhook-add URL=https://... [SOUNDS=\"pull-up terrain\"] [SECRET_ENV=VAR] [MIN_SCORE=0.6]" && exit 1)
	@$(PYTHON) webhooks.py add "$(URL)" \
		$(foreach s,$(SOUNDS),--sound $(s)) \
		$(if $(SECRET_ENV),--secret-env $(SECRET_ENV)) \
		$(if $(MIN_SCORE),--min-score $(MIN_SCORE))

webhook-test: .venv ## Send one TEST event to every configured webhook (and WEBHOOK)
	@$(PYTHON) recognizer.py --webhook-test $(foreach url,$(WEBHOOK),--webhook $(url))

verbose: .venv ## Listen in the foreground showing live scores for every sound
	$(PYTHON) recognizer.py --verbose $(ARGS)

start: .venv ## Listen in the background (see: make logs / make stop)
	@mkdir -p $(LOG_DIR)
	@if [ -f $(PID) ] && kill -0 $$(cat $(PID)) 2>/dev/null; then \
		echo "already running (pid $$(cat $(PID)))"; \
	else \
		nohup $(PYTHON) -u recognizer.py $(ARGS) >> $(LOG) 2>&1 & echo $$! > $(PID); \
		echo "started (pid $$(cat $(PID))), logging to $(LOG)"; \
	fi

stop: ## Stop the background listener
	@if [ -f $(PID) ] && kill $$(cat $(PID)) 2>/dev/null; then \
		echo "stopped"; else echo "not running"; fi
	@rm -f $(PID)

status: ## Show whether the background listener is running
	@if [ -f $(PID) ] && kill -0 $$(cat $(PID)) 2>/dev/null; then \
		echo "running (pid $$(cat $(PID)))"; else echo "not running"; fi

logs: ## Follow the log (Ctrl+C to exit)
	@mkdir -p $(LOG_DIR) && touch $(LOG)
	tail -n 50 -f $(LOG)

clean: stop ## Stop the listener and delete logs
	rm -rf $(LOG_DIR)
