.PHONY: test demo bench fault-replay fragment-replay fragment-bench serve
test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m servo_ratio_rank.cli demo

bench:
	PYTHONPATH=src python3 -m servo_ratio_rank.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=src python3 -m servo_ratio_rank.cli fault-replay

fragment-replay:
	PYTHONPATH=src python3 -m servo_ratio_rank.cli fragment-replay

fragment-bench:
	PYTHONPATH=src python3 -m servo_ratio_rank.cli fragment-bench --items 1500 --fragment-count 10 --batch-size 50

serve:
	PYTHONPATH=src python3 -m servo_ratio_rank.cli serve --host 0.0.0.0 --port 8000
