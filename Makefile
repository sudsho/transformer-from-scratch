PY := python

.PHONY: install fmt lint test train translate clean

install:
	pip install -r requirements.txt

fmt:
	black src tests
	isort src tests

lint:
	black --check src tests
	isort --check src tests

test:
	pytest -q

train:
	$(PY) -m src.train --config configs/default.yaml

translate:
	$(PY) -m src.translate --model artifacts/best.pt --src "$(SRC)"

clean:
	rm -rf artifacts mlruns __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
