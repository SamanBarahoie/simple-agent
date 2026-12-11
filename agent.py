"""
A simple AI agent. One file, easy to read.
It uses a local Ollama model and has two tools: read_file and get_time.

HOW IT WORKS (the whole idea in 4 lines):
  1. Send the question to the model with the list of tools.
  2. The model either answers or asks to use a tool.
  3. If it asks for a tool we run it and send the result back to the model.
  4. Repeat until the model answers (or we hit a safety limit).

Run it:
    pip install ollama
    ollama pull qwen2.5:7b
    python agent.py "What time is it now?"
"""

import json                      # to read/write JSON text
import os                        # to check file paths and read environment variables
import sys                       # to read what you type after "python agent.py"
import time                      # for sleep() when we retry
from datetime import datetime    # to get the current time

import httpx                     # the library Ollama uses for network calls
from ollama import Client        # the Ollama client that talks to the model

# SETTINGS (change these at the top, nowhere else)
# ---------------------------------------------------------------
# Use the AGENT_MODEL environment variable if it is set, otherwise use "qwen3-vl:2b".
# Example:  AGENT_MODEL=qwen2.5:7b python agent.py "hi"

MODEL = os.environ.get("AGENT_MODEL", "qwen3-vl:2b")
MAX_STEPS = 10          # the agent may talk to the model at most 10 times per question
MAX_RETRIES = 3         # if the network fails, try at most 3 times
MAX_TOKENS = 1000       # the model may write at most 1000 tokens per reply
TRACE_FILE = "trace.jsonl"   # every step is saved here, so you can debug later
VERBOSE = True          # True = print each step on screen. Evals turn this off.

# Only these errors are worth retrying. They are temporary network problems.
# Any other error is probably a bug in our code, so we let it crash and fix it.
NETWORK_ERRORS = (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout,
                  httpx.RemoteProtocolError, ConnectionError)

# The instructions that the model always sees first.
SYSTEM_PROMPT = ("You are a helpful assistant. Use tools when they help. "
                 "When you know the answer, reply with it directly and stop.")

# One client object, reused for every call to Ollama.
# trust_env=False means: ignore proxy settings on this computer.
client = Client(trust_env=False)


# TOOLS: normal Python functions the model is allowed to ask for
def read_file(path):
    """Read a text file. Only files inside the current folder are allowed."""
    # os.path.isabs(path) is True for paths like /etc/passwd or C:\secret.txt
    # ".." in path catches tricks like ../../etc/passwd
    if os.path.isabs(path) or ".." in path:
        raise ValueError("Only files inside the current folder are allowed")
    with open(path, encoding="utf-8") as f:    # open the file for reading
        return f.read()                        # return everything inside it


def get_time():
    """Return the current date and time as text, like 2026-12-11T14:05:00."""
    return datetime.now().isoformat(timespec="seconds")


# A dictionary: tool name (text) -> the Python function to call.
# When the model says "use read_file", we look the name up here.
TOOL_FUNCTIONS = {
    "read_file": read_file,
    "get_time": get_time,
}

# The "menu" we show the model: each tool's name, what it does, what inputs it needs.
# The model never sees our Python code, only this description.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file in the current folder.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},   # one input called "path"
                "required": ["path"],                         # and it is required
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}},   # no inputs
        },
    },
]


# TRACE: write down everything that happens (for debugging)
# ---------------------------------------------------------------
def trace(event, **data):
    """Save one event (like 'tool_call') to the trace file, and maybe print it."""
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        **data,                     # add all the extra details (tool name, answer, ...)
    }
    if VERBOSE:
        short = json.dumps(data, ensure_ascii=False, default=str)[:200]   # cut at 200 chars
        print(f"[{event}] {short}")
    with open(TRACE_FILE, "a", encoding="utf-8") as f:    # "a" = add to the end of the file
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")



# TALKING TO THE MODEL (with retries)
# ---------------------------------------------------------------
def ask_model(messages):
    """Send the conversation to Ollama. If the network fails, wait and try again."""
    for attempt in range(1, MAX_RETRIES + 1):          # attempt = 1, 2, 3
        try:
            return client.chat(
                model=MODEL,
                messages=messages,                      # the whole conversation so far
                tools=TOOL_SCHEMAS,                     # the tool menu
                options={"num_predict": MAX_TOKENS},    # limit the reply length
            )
        except NETWORK_ERRORS as error:
            trace("model_error", attempt=attempt, error=repr(error))
            if attempt == MAX_RETRIES:                  # last try failed: give up
                raise
            time.sleep(2 ** attempt)                    # wait 2 seconds, then 4 seconds


# RESULT: a box that holds everything about one run
# ---------------------------------------------------------------
class Result:
    def __init__(self):
        self.answer = ""     # the final text answer
        self.steps = 0       # how many times we asked the model
        self.tools = []      # list of (tool_name, had_error), in the order they ran
        self.stopped = ""    # "" = finished normally, or "stuck" / "step_limit"


# TOOL HELPERS
# ---------------------------------------------------------------
def parse_tool_args(raw):
    """The model's tool inputs may be a dict or a JSON string. Always return a dict."""
    if isinstance(raw, str):              # it is text like '{"path": "a.txt"}'
        try:
            return json.loads(raw)        # turn the text into a dict
        except json.JSONDecodeError:      # the text was broken JSON
            return {}                     # use empty inputs; the tool will report an error
    return raw or {}                      # already a dict (or None -> empty dict)


def run_tool(name, args):
    """Run one tool. Returns (output_text, had_error). Never crashes the agent."""
    try:
        function = TOOL_FUNCTIONS[name]              # find the function by name
        return str(function(**args)), False          # call it with the inputs
    except KeyError:                                 # name not in TOOL_FUNCTIONS
        return f"Error: unknown tool '{name}'", True
    except Exception as error:                       # the tool itself failed
        # We do NOT crash. We send the error text to the model so it can react.
        return f"Error: {error}", True


# THE AGENT LOOP
# ---------------------------------------------------------------
def run_agent(question):
    """Answer one question. Returns a Result."""
    result = Result()
    # The conversation is just a list. Every step adds to the end of it.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    recent_actions = []     # remember what the agent did, to detect endless loops

    for step in range(1, MAX_STEPS + 1):               # step = 1, 2, 3, ... up to 10
        result.steps = step

        # 1) Ask the model what to do next.
        response = ask_model(messages)
        message = response.message
        # Save the model's reply in the conversation so it remembers what it said.
        messages.append(message.model_dump(exclude_none=True))

        # 2) Did the model ask for any tools?  (the "or []" handles None)
        tool_calls = message.tool_calls or []
        if len(tool_calls) == 0:
            # No tools requested -> this is the final answer. We are done.
            result.answer = message.content or ""
            trace("final_answer", step=step, answer=result.answer)
            return result

        # 3) The model asked for one or more tools. Run each one.
        for call in tool_calls:
            name = call.function.name
            args = parse_tool_args(call.function.arguments)
            trace("tool_call", step=step, tool=name, input=args)

            # Stuck check: remember this action, and look at the last 3 actions.
            # If all 3 are identical, the agent is looping forever, so we stop it.
            action = (name, json.dumps(args, sort_keys=True, default=str))
            recent_actions.append(action)
            if recent_actions[-3:].count(action) == 3:
                trace("stuck", action=action)
                result.answer = "Stopped: the agent kept repeating the same action."
                result.stopped = "stuck"
                return result

            # Run the tool, remember it, and give the output back to the model.
            output, had_error = run_tool(name, args)
            result.tools.append((name, had_error))
            trace("tool_result", step=step, output=output, is_error=had_error)
            messages.append({"role": "tool", "tool_name": name, "content": output})

    # If we get here, the for-loop ended: we used all MAX_STEPS without a final answer.
    result.answer = f"Stopped: reached the limit of {MAX_STEPS} steps."
    result.stopped = "step_limit"
    return result


# This part runs only when you start the file directly: python agent.py "question"
if __name__ == "__main__":
    # Join everything you typed after the file name into one question.
    # If you typed nothing, use a default question.
    question = " ".join(sys.argv[1:]) or "What time is it now, and what's in eval_data/secret_code.txt?"
    result = run_agent(question)
    print(f"\nANSWER ({result.steps} steps, stopped={result.stopped or 'ok'}): {result.answer}")
    if result.tools:
        print("Tools used:", result.tools)
