# TinyLlama Math Assistant
# Usage:
#   make run          # venv + deps + download Chroma DB if missing + Gradio
#   make download-db  # fetch Chroma DB from GitHub Releases
#   make package-db   # build dist/chroma_db.tar.gz for upload

VENV ?= .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
UV := $(shell command -v uv 2>/dev/null)
UV_CACHE_DIR ?= $(HOME)/.cache/uv
APP := report/code/ui/app.py
HOST ?= 127.0.0.1
PORT ?= 7860

CHROMA_DIR := report/chroma_db
CHROMA_ARCHIVE := dist/chroma_db.tar.gz
CHROMA_RELEASE_TAG ?= chroma-v1
CHROMA_URL ?= https://github.com/PierreGuilbertF/TinyLLamaMathAssistant/releases/download/$(CHROMA_RELEASE_TAG)/chroma_db.tar.gz

.PHONY: run venv install download-db package-db clean

run: $(VENV)/.installed download-db
	@echo "Launching Gradio UI at http://$(HOST):$(PORT)"
	$(PYTHON) $(APP) --host $(HOST) --port $(PORT) --inbrowser

venv: $(PYTHON)

$(PYTHON):
ifdef UV
	UV_CACHE_DIR=$(UV_CACHE_DIR) uv venv $(VENV)
else
	python3 -m venv $(VENV)
endif

install: $(VENV)/.installed

$(VENV)/.installed: requirements.txt | $(PYTHON)
ifdef UV
	UV_CACHE_DIR=$(UV_CACHE_DIR) uv pip install -r requirements.txt
else
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt
endif
	@touch $@

download-db:
	@if [ -f "$(CHROMA_DIR)/chroma.sqlite3" ]; then \
		echo "Chroma DB already present at $(CHROMA_DIR)"; \
	else \
		echo "Downloading Chroma DB from $(CHROMA_URL)"; \
		mkdir -p dist report; \
		curl -L --fail --progress-bar -o $(CHROMA_ARCHIVE) "$(CHROMA_URL)"; \
		tar -C report -xzf $(CHROMA_ARCHIVE); \
		echo "Chroma DB ready at $(CHROMA_DIR)"; \
	fi

package-db: $(CHROMA_ARCHIVE)

$(CHROMA_ARCHIVE):
	@test -d "$(CHROMA_DIR)" || (echo "Missing $(CHROMA_DIR). Build or copy the DB first." && exit 1)
	mkdir -p dist
	tar -C report -czf $(CHROMA_ARCHIVE) chroma_db
	@ls -lh $(CHROMA_ARCHIVE)
	@echo "Upload this file to GitHub Release tag $(CHROMA_RELEASE_TAG) as chroma_db.tar.gz"

clean:
	rm -rf $(VENV)
