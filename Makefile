PYTHON ?= python

.PHONY: all full setup smoke download variants sanity threads speed quality tasks kv roofline report status doctor models test

# Definition of done: regenerate every table and plot from raw results.
all:
	$(PYTHON) make.py report

full:
	$(PYTHON) make.py full

setup:
	$(PYTHON) make.py setup

smoke:
	$(PYTHON) make.py smoke

download:
	$(PYTHON) make.py download

variants:
	$(PYTHON) make.py variants

sanity:
	$(PYTHON) make.py sanity

threads:
	$(PYTHON) make.py threads

speed:
	$(PYTHON) make.py speed

quality:
	$(PYTHON) make.py quality

tasks:
	$(PYTHON) make.py tasks

kv:
	$(PYTHON) make.py kv

roofline:
	$(PYTHON) make.py roofline

report:
	$(PYTHON) make.py report

status:
	$(PYTHON) make.py status

doctor:
	$(PYTHON) lab.py doctor

models:
	$(PYTHON) lab.py models

test:
	$(PYTHON) -m unittest discover -s tests -v
