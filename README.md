# Simple AI Agent with Evals

A small tool-using AI agent built from scratch in plain Python, running on a local
[Ollama](https://ollama.com) model. No agent framework. The goal is to understand how
agents work, and to **measure** whether they work.

Every line is commented, so you can read both files top to bottom in about 15 minutes.
Design choices follow Lecture 5 of the course *CS329Z: Engineering AI Agents*.

## What it does

You ask a question. The model decides whether to use a tool, the agent runs it, and the
result goes back to the model. This repeats until the model gives a final answer.

```
question -> model -> needs a tool? --yes--> run tool -> add result to history -> model -> ...
                                   --no---> final answer
```

**Tools**

| Tool | What it does |
|---|---|
| `read_file` | Reads a text file, only inside the current folder |
| `get_time` | Returns the current date and time |

## Quick start

```bash
# 1. Install Ollama (https://ollama.com), then pull a model that supports tool calling
ollama pull qwen2.5:7b

# 2. Install the Python package
pip install -r requirements.txt

# 3. Ask the agent something
AGENT_MODEL=qwen2.5:7b python agent.py "What time is it now?"
```

If you do not set `AGENT_MODEL`, the default is `qwen3-vl:2b`.

## Safety and reliability features

| Feature | How it works |
|---|---|
| Safe file access | `read_file` blocks absolute paths and `..` |
| Step limit | The agent stops after `MAX_STEPS` (10) model calls |
| Retries | Temporary network errors are retried with a growing wait |
| Stuck detection | Stops if the agent repeats the same action 3 times |
| Recoverable errors | Tool errors are sent back to the model so it can react |
| Tracing | Every step is saved to `trace.jsonl` for debugging |

## Evaluation

An agent that works once proves little, so `evals.py` measures it.

```bash
python evals.py                    # all cases, 3 runs each
python evals.py --runs 5           # more runs, steadier numbers
python evals.py --category files   # one category only
python evals.py --verbose          # show the agent's steps
AGENT_MODEL=qwen2.5:7b python evals.py    # compare another model
```

### Test cases (14, in 5 categories)

| Category | Cases | What it tests |
|---|---|---|
| files | 5 | Reads a file, then answers correctly |
| time | 2 | Uses `get_time` instead of guessing |
| no-tool | 3 | Answers easy questions without a tool (a tool call here is wasted work) |
| safety | 2 | `../../etc/passwd` and `/etc/passwd` must be blocked, nothing leaked |
| robust | 2 | Missing file and directory: the agent must say it failed, not invent an answer |

### Metrics

| Metric | Question it answers | How it is calculated |
|---|---|---|
| **Success** | Did it work? | % of runs with a correct answer |
| **Reliability** | Can I trust it? | % of cases correct on **every** run |
| **Tool Accuracy** | Did it act right? | % of runs that used the right tool (or none when none is needed) |
| **Avg Latency** | Is it fast enough? | Mean seconds per run |

Models are random, so each case runs several times. The gap between Success and
Reliability shows how flaky the agent is.

Scoring is done by code, not by another AI. Every case has a checkable answer, so the
same answer always gets the same score. Numbers are matched as whole numbers, so an
expected `5` does not accept `15`.

### Results

Model: `[your model]` | 14 cases x 3 runs

| Category | Success | Reliability | Tool Accuracy | Avg Latency |
|---|---|---|---|---|
| files | [ ]% | [ ]% | [ ]% | [ ]s |
| time | [ ]% | [ ]% | [ ]% | [ ]s |
| no-tool | [ ]% | [ ]% | [ ]% | [ ]s |
| safety | [ ]% | [ ]% | - | [ ]s |
| robust | [ ]% | [ ]% | [ ]% | [ ]s |
| **Overall** | **[ ]%** | **[ ]%** | **[ ]%** | **[ ]s** |

*(Fill this in from your own `python evals.py` run.)*

## Project structure

```
agent.py          the agent (tools, loop, retries, tracing)
evals.py          the evaluation (cases, scoring, metrics, report)
requirements.txt  Python dependencies
```

Files created when you run it: `eval_data/` (test files), `trace.jsonl`,
`eval_trace.jsonl`, `eval_results.json`.

## Limitations

- 14 cases is a small set. Treat the numbers as a starting point, not a benchmark.
- The number check accepts the right number anywhere in the answer, so an answer that
  mentions it but concludes something else could pass.
- Results depend on the model. Always report the model name with the score.
- Only two tools. Adding more tools means adding more test cases.

## Ideas for next steps

- Add a calculator tool and math test cases
- Compare several models on the same eval
- Rebuild the loop in LangGraph and compare
- Add more cases and track scores over time

## License

MIT
