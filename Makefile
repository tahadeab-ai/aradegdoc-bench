.PHONY: lint test report check-report

lint:
	ruff check .

test:
	pytest -v

report:
	python -m aradegdoc.report

check-report:
	python -m aradegdoc.report --check
