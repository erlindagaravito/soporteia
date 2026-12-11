.PHONY: install data train test lint run all

install:
	pip install -r requirements-dev.txt

data:
	python scripts/generate_raw_data.py
	python scripts/clean_data.py

train:
	python scripts/train_classifier.py

test:
	pytest

lint:
	ruff check .

run:
	streamlit run app.py

all: data train test
