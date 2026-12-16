.PHONY: report reproduce

report:
	@python3 analysis/report.py

reproduce:
	@test -x .venv/bin/python || uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -r requirements.txt
	.venv/bin/python run.py starter --smoke
	.venv/bin/python run.py full_disclosure --preset s128_easy --rule both
	.venv/bin/python -m unittest discover -s tests
