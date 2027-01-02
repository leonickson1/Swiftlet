# swiftlet-server

One process serves one model at `http://127.0.0.1:8080/v1` by default.
Choose **Chat Completions** in clients that support several OpenAI APIs.
Requests to `/v1/responses` return 404.

[Request fields](#request-fields) · [Streaming](#streaming) ·
[Python clients](#python-clients) · [Errors](#errors)

## Start the server

[Install Swiftlet](../INSTALL.md) and put `swiftlet-server` on your `PATH`.
Set `MODEL` to the path of your [.qpack directory](qpack.md). The examples
use [Qwen3.6-35B-A3B][model].

```sh
swiftlet-server --model "$MODEL" --port 8080 --cache-gb 2
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | Required | Directory containing the model and tokenizer. |
| `--model-name` | Directory name without `.qpack` | ID reported by `/v1/models` and in every chat response. A blank value exits with status 2. |
| `--port` | `8080` | Integer from 1 through 65535. |
| `--cache-gb` | `2` | Expert cache budget in GiB. Accepts a positive number up to 8e9. Other weights and the KV cache also use memory. |
| `--no-startup-fill` | Off | Takes no value. Skips filling free expert cache slots from the SSD after loading. Without it, the fill runs in the background and requests take priority. |

Pass each flag and its value as separate arguments. The first value wins
for repeated flags. `-h`, `--help` and `--version` print and exit.
An unknown flag, missing argument or invalid number exits with status 2.

On stderr, `loading model + tokenizer...` starts the load. If the host
memory probe succeeds, the next memory line reports total and available
memory. A budget warning is advisory. The `memory-pressure source registered`
line gives the cache targets. Warning or critical pressure shrinks the cache
to at most 0.40 GiB and normal pressure restores the configured budget.
Wait for `swiftlet-server listening on ...` on **stdout**. It includes the
base URL and model ID. A completed chat logs its ID, prompt and generated
token counts, time to first token (`ttft`) and tokens per second on stderr.

A failed startup prints `swiftlet-server: startup failed (kind): reason`
on stderr. Exit codes are 3 for `container` (check the directory), 4 for
`config` (check the named field), 5 for `resource` (cache budget, allocation
or port in use) and 6 for `backend` (Metal device or kernels).

Ctrl-C or SIGTERM closes the listener and cancels generation. A second
signal or failure to drain within five seconds exits with status 1.

### Who can connect?

The listener binds to 127.0.0.1 only. There is no API key check. Any client
that can reach it can use the model and reset the shared conversation.

A browser can send requests to local services, even from a remote page.
The server checks two headers to guard against cross-site requests and DNS
rebinding, where a remote name resolves to a local address.

- A nonempty `Origin` must parse as a URL with a loopback host. The check
  compares the host, regardless of port. Loopback names include `localhost`,
  `::1` and four-part IPv4 addresses in 127/8.
- A nonempty `Host` must name a loopback host or one of two container
  aliases, `host.docker.internal` and `host.containers.internal`. The check
  ignores the port and accepts bracketed IPv6. The aliases apply only to
  `Host`. Reachability from a container depends on its networking.

## Endpoints

Use the exact method and path. A trailing slash or query string changes
the route.

**GET /v1/models** returns a list with one entry owned by `swiftlet`.
Read `data[0].id` for the model ID. The server uses that same ID in the
`model` field of each chat response and every streamed chunk, even if your
request named a different model. Run the client examples in another terminal.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
```

**POST /v1/chat/completions** takes a JSON object. Send the conversation
history with each request. Generation runs one request at a time, and a
disconnect cancels that client's queued or active generation.

For JSON output, ask for it in the prompt and validate it in your client.
Setting both penalties and the n-gram block to zero lets keys and punctuation
repeat. A zero minimum lets the model finish a short answer. These settings
do not enforce a grammar.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-35b",
    "messages": [{"role":"user","content":"Return only a JSON object with keys a and b, both set to 1. No code fence."}],
    "temperature": 0, "max_completion_tokens": 48,
    "presence_penalty": 0, "frequency_penalty": 0,
    "no_repeat_ngram": 0, "min_tokens": 0
  }'
```

The response is a `chat.completion` with `id`, `created` (Unix seconds),
`model`, one choice at index 0 and `usage`. Read `choices[0].message.content`
for the assistant's text. A tool-only reply has `content: null` and
`message.tool_calls`. See [Streaming](#streaming) for finish reasons and
token counts.

**GET /v1/cache/stats** reads the expert cache without interrupting a
reply or clearing the conversation. It waits for the current generation
or startup fill batch to finish. Other clients can still reach the server.

```sh
curl -fsS http://127.0.0.1:8080/v1/cache/stats
```

```json
{
  "budget_gb": 0.4, "configured_budget_gb": 2,
  "resident_experts": 96, "total_experts": 10240,
  "hits": 288, "misses": 96, "hit_rate": 0.75,
  "startup_fill": {"state": "done", "filled": 0}
}
```

Both budgets are in GiB. Here memory pressure shrank the cache after
startup. A resize replaces the cache, resetting its residents, counters
and fill count. `total_experts` is layers × experts per layer.
`hit_rate` is hits divided by all lookups, or 0 before the first lookup.

The startup pass can be `disabled` (`--no-startup-fill`), `running`,
`done` or `failed`. `filled` counts experts loaded by that pass into the
current cache, including any later evicted. Without an expert cache the
state is `unavailable` and all numbers except `configured_budget_gb` are 0.

**POST /v1/cache/flush** cancels an active generation, waits for the
conversation reset and returns `{"status":"ok","flushed":true}`. The body
is ignored. The model stays loaded. This affects every client.

```sh
curl -fsS -X POST http://127.0.0.1:8080/v1/cache/flush
```

## Request fields

`messages` is required. For optional fields, omission and JSON `null` use
the defaults. Send JSON numbers for numeric fields. A value that fails
decoding can return 400 before any range checks.

### Messages and tools

| Field | Accepted values and behavior |
| --- | --- |
| `messages` | Array of objects, in conversation order. The checkpoint's template formats the prompt. |
| `messages[].role` | Required string. Use `system`, `user`, `assistant` and `tool`. If the chat template doesn't mention `developer`, Swiftlet converts that role to `system`. Other strings pass through. |
| `messages[].content` | String, array of text parts, or `null` for empty text. Each part needs a `text` string. Its `type` may be `"text"`, absent or null. Parts join with no separator. Only an assistant message with nonempty `tool_calls` may omit `content`. |
| `tools` | No functions by default. Array of objects with `type: "function"` and a `function` object with a nonempty string `name`. Include `description` and a `parameters` schema to guide the model. |
| `tool_choice` | `"auto"` by default. `"none"` disables tools. Forcing a function or requiring a call returns 400. |
| `messages[].reasoning_content` | Optional string. Return it with the assistant message to preserve reasoning across thinking turns. |
| `messages[].tool_calls` | Optional array of previous calls. Each needs a string `id`, `type: "function"`, and `function` with string `name` and `arguments`. The latter is a **string encoding a JSON object**. |
| `messages[].tool_call_id` | Optional string. On a tool result, send the corresponding call's `id`. |

The server returns calls. The client decides whether to execute them.
For a manual tool loop, check the function and arguments, append the
assistant message with its calls, then append a `tool` message for each
result before requesting another completion.

### Generation

| Field | Default | Effect |
| --- | --- | --- |
| `chat_template_kwargs` | `{}` | Only `enable_thinking` is supported. It takes a boolean and defaults to `false`. Other keys return 400. |
| `stream` | `false` | Boolean. Set to `true` for server-sent events. |
| `n`, `best_of` | `1` | Each must equal 1. |
| `max_tokens`, `max_completion_tokens` | `512` if both absent | Positive integers. Both are checked. `max_tokens` wins if both are present. Remaining context limits the actual budget. |
| `temperature` | `0.7` | Positive values sample from the top 20. Zero or negative selects greedy decoding. |
| `top_p` | `0.8` | In sampling mode, keep candidates through this cumulative probability. Values ≤ 0 keep one and values ≥ 1 skip this cutoff. Greedy ignores it. |
| `presence_penalty` | `1.5`, or `0` for greedy | Subtracted once from each already generated token's logit. |
| `frequency_penalty` | `0.5` | Also subtract this times the token's count in the current reply. Both penalties accept signed numbers without clamping. |
| `seed` | Random | Signed 64-bit integer. Negative values use the same bits as an unsigned seed. Greedy doesn't sample. |
| `stop` | No custom stops | String or array of strings. Empty strings and exact duplicates are ignored. Matching uses Unicode scalars across token boundaries. The first match ends output and is left out of the reply. |
| `no_repeat_ngram` | `3`, or `0` with active tools | Swiftlet extension. Integer ≥ 2 blocks repeated runs of that many tokens. Values below 2 disable the block. |
| `min_tokens` | `8` | Swiftlet extension. Integer minimum before an end-of-sequence token (EOS) is allowed. Negative values become zero. See below. |

With the default minimum, the model can stop early after at least one
token if its EOS probability reaches 0.5. Setting `min_tokens` explicitly
disables that exception. Once the minimum is met, EOS is eligible at a
newline or sentence ending (`. ! ? 。 ！ ？`), when EOS is the top prediction,
or after 300 tokens. Custom stops and the token budget still apply.

Four compatibility fields accept only their neutral values. Any other
setting returns 400.

| Field | Accepted if set |
| --- | --- |
| `response_format` | Exactly `{"type":"text"}`, with no extra keys |
| `logprobs` | `false` |
| `top_logprobs` | `0` |
| `logit_bias` | `{}` |

Unknown fields are ignored. This includes `model` (the process already
loaded one), `user`, `top_k`, `stream_options`, `parallel_tool_calls` and
`metadata`. Some SDKs require `model`, so use the ID from `/v1/models`.

### Thinking

On Qwen3.6 or Qwen4, add `"chat_template_kwargs": {"enable_thinking": true}`
to the JSON body. In the OpenAI Python client, pass
`extra_body={"chat_template_kwargs": {"enable_thinking": True}}` to
`chat.completions.create`. Unsupported templates return 400 before streaming.

Read `message.reasoning_content` separately from the answer in
`message.content`. Both count toward the completion limit. If the limit
arrives during reasoning, the message has null content and the choice has
`finish_reason: "length"`. Repetition guards start over for the answer.
When sampling, thinking defaults to temperature 1 and top-p 0.95, with
presence penalty 1.5 for Qwen3.6 and 0 for Qwen4. You can override them.

Send the full assistant message back with your next user turn. Keeping
reasoning in the prompt costs context but allows reuse when the rendered
history starts with the exact tokens already processed. If the history
changes, even to a different encoding of the same text, Swiftlet prefills
from the start. `usage.prompt_tokens` counts tokens processed on this turn.

## Streaming

Use `-N` to turn off curl's output buffering.

```sh
curl -fsS -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-35b",
    "messages": [{"role":"user","content":"Reply with just the word violet."}],
    "stream": true, "temperature": 0, "max_tokens": 16
  }'
```

The server sends HTTP 200 with `Content-Type: text/event-stream`. A blank
line ends each event. Read `data: ` lines as JSON until `data: [DONE]`.

- Each `chat.completion.chunk` carries the request ID, model, creation
  time and one choice. Append `choices[0].delta.content` to build the text.
  Thinking chunks carry `delta.reasoning_content` before any answer.
  Tool deltas carry `delta.tool_calls` with an `index` per call.
  `finish_reason` is null while output is arriving.
- Ignore comment lines. The server sends `: ping` after 15 seconds and
  every 15 seconds while waiting, keeping idle connections alive during
  long prompt prefills.
- The finish chunk has `delta.content` set to `""`. The choice's
  `finish_reason` is `stop` for EOS or a stop sequence, `length` for a
  token limit or cancellation, or `tool_calls` for a reply with calls.
  The top-level `usage` includes `prompt_tokens`, `completion_tokens` and
  `total_tokens` even without `stream_options`.
- Check each JSON event for `error` before reading `choices`. A generation
  failure after HTTP 200 sends the error and `data: [DONE]` in place of a
  normal finish.

## Python clients

Install the [OpenAI Python SDK][python] (`openai`) for the first example.
Pass a placeholder as the API key.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local") as client:
    model = client.models.list().data[0].id
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "What is the capital of Spain?"}],
        temperature=0,
        max_tokens=32,
    )
    print(reply.choices[0].message.content)
```

For the second example, install the [OpenAI Agents SDK][agents]
(`openai-agents`). Select `OpenAIChatCompletionsModel` and disable tracing
to keep the example local. The sample tool uses a fixed reading so the
full round trip works offline.

```python
import asyncio
from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, Runner
from agents import function_tool, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)

@function_tool
def get_temperature(city: str) -> str:
    """Look up the sample temperature in Celsius for a city."""
    return "17 C" if city.casefold() == "kyoto" else "No reading"

async def main():
    async with AsyncOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local") as client:
        model = (await client.models.list()).data[0].id
        agent = Agent(
            name="Weather",
            instructions="Use get_temperature before answering. Give a short answer.",
            model=OpenAIChatCompletionsModel(model=model, openai_client=client),
            model_settings=ModelSettings(temperature=0, max_tokens=96),
            tools=[get_temperature],
        )
        result = await Runner.run(agent, "What is the temperature in Kyoto?", max_turns=3)
        print(result.final_output)

asyncio.run(main())
```

## Errors

Read `error.message`, `error.type`, `error.param` (field path or null) and
`error.code`. The type is `invalid_request_error` for 4xx and `server_error`
for 5xx. Chat request validation happens before the stream opens.
Generation errors use the same object inside an open stream.

The tables show message templates. Angle brackets mark values supplied at
runtime. The body limit is 256 MiB (268435456 bytes), including for chunked
uploads. A header or size refusal closes the connection.

| HTTP | Code | Message |
| --- | --- | --- |
| 400 | `malformed_request` | `malformed Content-Length "<value>"` |
| 403 | `forbidden_origin` | `Origin "<value>" is not this server's own page; cross-site requests are refused` |
| 403 | `forbidden_host` | `Host "<value>" is not a loopback name; this server answers only 127.0.0.1, localhost, ::1 and host.docker.internal` |
| 404 | `not_found` | `not found` |
| 413 | `payload_too_large` | `Content-Length <size> exceeds this server's request body limit of 268435456 bytes` |
| 413 | `payload_too_large` | `request body exceeds this server's limit of 268435456 bytes` |
| 500 | `generation_failed` | The underlying generation error's description |
| 503 | `shutting_down` | `server is shutting down` |

For malformed JSON, a missing key or a wrong type, expect 400 with code
`malformed_request`. The server prefixes the decoder's explanation with a
path when available, as in `messages[0].role: missing` or
`messages[0].content: content part has no text`. Broken JSON can have just
the parser message. The fallback is `malformed request`.

These refusals all use HTTP 400 and code `unsupported_value`.

| Field | Message |
| --- | --- |
| `messages` | `unsupported content part type "<type>": this server accepts text parts only` |
| `messages` | `tool_calls must be functions with JSON object arguments` |
| `tools` | `tools must be named functions, got <type>` |
| `tool_choice` | `unsupported tool_choice "<mode or name>": use auto or none` |
| `n`, `best_of` | `<field> must be 1, got <value>` |
| `max_tokens`, `max_completion_tokens` | `<field> must be a positive integer, got <value>` |
| `seed` | `seed must be an integer, got <value>` |
| `response_format` | `response_format must be {"type": "text"}, got <value>` |
| `logprobs` | `logprobs must be false, got <value>` |
| `top_logprobs` | `top_logprobs must be 0, got <value>` |
| `logit_bias` | `logit_bias must be {}, got <value>` |

The value can be a summary such as `type "json_object"` or
`an object with 1 entry`. Context checks also return 400. Shorten the
history if the prompt leaves no room for a reply.

| Code | Message |
| --- | --- |
| `context_length_exceeded` | `context window exceeded: <processed> processed + <incoming> incoming tokens, maximum <maximum>` |
| `context_length_exceeded` | `no context capacity remains for generation after <processed> processed + <incoming> incoming tokens (maximum <maximum>)` |
| `unsupported_value` | `at least one input token is required` |
| `unsupported_value` | `context window must be positive (got <value>)` |
| `unsupported_value` | `<name> must be nonnegative (got <value>)` |

[model]: https://huggingface.co/Leonickson/Qwen3.6-35B-A3B-qpack/tree/a7bfb551f3a703a804fd0ab190274b745af7305d
[python]: https://github.com/openai/openai-python
[agents]: https://openai.github.io/openai-agents-python/models/
