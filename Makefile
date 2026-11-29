Makefile

.PHONY: pipeline test lint clean demo-fail

## Lance le pipeline complet (extract + windowing)
pipeline:
	dvc repro

## Lance tous les tests
test:
	pytest -v

## Vérifie le style du code
lint:
	ruff check src/ tests/

## Simule un échec de test qualité (pour la démonstration)
demo-fail:
	python -c "import yaml, sys; \
		p = yaml.safe_load(open('configs/params.yaml')); \
		p['MAX_SPEED'] = -1.0; \
		yaml.dump(p, open('configs/params.yaml','w')); \
		print('MAX_SPEED mis à -1.0 — les tests vont échouer')"
	-pytest -v
	python -c "import yaml; \
		p = yaml.safe_load(open('configs/params.yaml')); \
		p['MAX_SPEED'] = 40.0; \
		yaml.dump(p, open('configs/params.yaml','w')); \
		print('MAX_SPEED restauré à 40.0')"

## Supprime les fichiers temporaires Python
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
