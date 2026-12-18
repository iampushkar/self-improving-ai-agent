.PHONY: check demo eval test
check:
	python3 main.py check
demo:
	python3 main.py demo
eval:
	python3 main.py eval
test:
	python3 -m unittest -v
