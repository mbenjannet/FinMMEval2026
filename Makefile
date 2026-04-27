PYTHON   := python3.12
VENV     := .venv
PIP      := $(VENV)/bin/pip
PYTHON_V := $(VENV)/bin/python

.PHONY: venv install run clean

## Create the virtual environment
venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip setuptools wheel

## Install all dependencies
install: venv
	$(PIP) install -r requirements.txt
	$(PIP) install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

HOST     := 192.168.10.230
PORT     := 8505

## Start the FastAPI server
run:
	$(VENV)/bin/uvicorn main:app --host $(HOST) --port $(PORT)

## Remove the virtual environment
clean:
	rm -rf $(VENV)
