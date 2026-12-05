# Linux / macOS shortcuts. On Windows use:  python run_pipeline.py
PYTHON ?= python

.PHONY: help install all split train evaluate drift robustness demo benchmark test serve diagram docker-build docker-run

help:
	@echo "make install     install pinned dependencies"
	@echo "make all         full pipeline (needs data/creditcard.csv)"
	@echo "make serve       run the API on http://127.0.0.1:8000 (docs at /docs)"
	@echo "make test        run the test suite"
	@echo "stages: split train evaluate drift robustness demo benchmark diagram"

install:    ; $(PYTHON) -m pip install -r requirements.txt
all:        ; $(PYTHON) run_pipeline.py
split:      ; $(PYTHON) -m src.data_pipeline
train:      ; $(PYTHON) -m src.train
evaluate:   ; $(PYTHON) -m src.evaluate
drift:      ; $(PYTHON) -m src.monitoring.drift --current data/processed/test.csv --simulate-shift
robustness: ; $(PYTHON) -m src.serving.robustness
demo:       ; $(PYTHON) scripts/capture_demo.py
benchmark:  ; $(PYTHON) -m src.serving.benchmark --spawn
diagram:    ; $(PYTHON) scripts/draw_architecture.py
test:       ; $(PYTHON) -m pytest -q
serve:      ; uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
docker-build: ; docker build -t fraud-api .
docker-run:   ; docker run -p 8000:8000 fraud-api
