# Personal Agent

A Turkish command-line assistant that can call Python functions and pick up a conversation after a restart. I built it to explore how a model, a tool executor and persistent conversation history fit together.

## Run locally

Use Python 3.13 and uv. From the repository root, run `uv sync --locked` and copy `.env.example` to `.env`. Set `OPENAI_API_KEY` and choose an `OPENAI_MODEL` available to your account that supports the Responses API, function calls and low reasoning effort.

```sh
uv run run_agent.py
```

Try asking “18 kutunun her birinde 24 kalem var. Toplam kaç kalem var?” Then restart the program and ask “Bunları 12 kişiye eşit bölersem kişi başına kaç kalem düşer?” The expected answers are 432 and 36. Type `exit` to quit.

## How a turn works

1. The CLI loads recent messages from SQLite and passes them to the OpenAI adapter.
2. The model can request arithmetic or word counting. The registry describes the available functions and the executor returns their results to the model.
3. The loop stops on a final answer or after five iterations by default. See [the control loop](agent/core.py) and [configuration](agent/config.py).

The CLI uses one fixed user and session. Anyone using the same database shares that history. Messages are stored locally in plain text in `agent.db`. Prompts, recent history and tool results go to OpenAI and API usage may incur charges. Use sample data.

The vector store and rank fusion modules are separate retrieval experiments. The CLI uses conversation history.

## Test offline

```sh
uv run python -m unittest discover -s tests
```

The tests cover tool execution, failure handling, memory isolation, vector storage and SDK requests using a mock transport.
