security:
	bandit -r src main.py pipeline_prefect.py -ll
	pip-audit -r requirements.txt

validate-data:
	pytest tests/test_data_validation.py -v

ci: security validate-data
	pytest tests/ -v
