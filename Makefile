.PHONY: repl chat test

repl:
	.venv/bin/python -m mps_talkie.repl --model talkie-1930-13b-it --cache-dir .hf-cache

chat:
	.venv/bin/python -m mps_talkie.chat --model talkie-1930-13b-it --cache-dir .hf-cache --prompt "Hello"

test:
	.venv/bin/python -m pytest mps_talkie/tests -q
