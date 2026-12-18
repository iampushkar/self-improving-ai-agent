.PHONY: demo eval test
demo:
	python3 agent.py demo
eval:
	python3 agent.py eval
test:
	python3 -m unittest -v
