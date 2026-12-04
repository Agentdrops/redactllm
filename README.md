# redactllm

**Keep personal data out of LLM APIs, and put it back in the answer.**

Your users type names, addresses, phone numbers, emails, Aadhaar and PAN numbers, card numbers and API keys into
your AI app, and all of it goes straight to OpenAI, Anthropic or Google. redactllm masks it before
the request leaves your server and restores it in the response, so your app works exactly as before
and the provider never sees the real values.

```
Your app:   "I'm Ravi, Aadhaar 2345 6789 0124, call 98450 12345"
To the API: "I'm <PERSON_1>, Aadhaar <AADHAAR_1>, call <PHONE_1>"
Model:      "Thanks! We'll call <PHONE_1> today."
Your app:   "Thanks! We'll call 98450 12345 today."
```

- **One line:** `redactllm.install()`. Your client code doesn't change.
- **Works with streaming:** placeholders split across stream chunks are put back correctly.
- **OpenAI, Anthropic and Gemini formats:** Chat Completions, Responses API, Messages API,
  `generateContent`. Covers sync and async calls, tool-call arguments and tool results.
- **India first:** Aadhaar (Verhoeff checksum), PAN, GSTIN (checksum), IFSC, UPI IDs, Indian phone
  formats, passport and voter ID, names (honorifics, "my name is…", S/o, D/o, W/o, Indian name lists) and
  Indian postal addresses (flat/house no, sector, nagar, road, near/opp., PIN codes, cities). Numbers
  written in Hindi and other Indic digits (२३४५…) are caught too.
- **No LLMs, no models, no network calls:** detection is regex + checksums + context rules.
  It's fast (well under a millisecond for a typical prompt), deterministic and easy to audit.
- **Safe to adopt in production:** dry-run mode, an explicit failure policy, an environment-variable
  off switch, and an audit log that records counts, never values.
- **Zero dependencies.** Uses the `httpx`/`httpx2` your SDK already has, and works with current
  SDKs (`httpx2`) and older ones (`httpx`). Python 3.10+. Apache-2.0.

## Install

```bash
pip install redactllm
```

## Quick start

```python
import redactllm

redactllm.install()  # protects every OpenAI / Anthropic client created afterwards

from openai import OpenAI

client = OpenAI()  # unchanged
client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": user_text}])
```

Prefer to be explicit? Protect one client, or pass a protected HTTP client:

```python
client = redactllm.wrap(OpenAI())  # an existing client
client = OpenAI(http_client=redactllm.http_client())  # full control
aclient = AsyncAnthropic(http_client=redactllm.async_http_client())
```

`install()` covers `OpenAI`, `AsyncOpenAI`, `AzureOpenAI`, `Anthropic` and `AsyncAnthropic`,
including clients created inside frameworks that use these SDKs. Clients created *before*
`install()` aren't affected; use `wrap()` for those.

### LangChain agents

```bash
pip install "redactllm[langchain]"
```

```python
from langchain.agents import create_agent
from redactllm.integrations.langchain import RedactionMiddleware

agent = create_agent(model="google_genai:gemini-3-pro", tools=[send_sms], middleware=[RedactionMiddleware()])
```

Works with any chat model LangChain supports (Gemini, Bedrock, Ollama, Mistral...), not only
OpenAI and Anthropic. The model sees `<PHONE_1>`; the agent's state keeps the real values, and the
model's reply, its tool-call arguments and structured output are restored before your tools run, so
`send_sms` gets the real number. Needs LangChain 1.0 or newer.

### LiteLLM

```bash
pip install "redactllm[litellm]"
```

**SDK:** use redactllm's `completion` / `acompletion` in place of LiteLLM's. Same arguments, any
provider, streaming included:

```python
from redactllm.integrations import litellm as rl

resp = rl.completion(model="bedrock/anthropic.claude-sonnet-5-5", messages=[...])
async_resp = await rl.acompletion(model="gemini/gemini-3-pro", messages=[...], stream=True)
```

**Proxy:** add the guardrail to your LiteLLM Proxy `config.yaml` (redactllm must be installed where
the proxy runs). Every `/chat/completions` request is masked before it reaches the provider and the
response is restored, streamed or not:

```yaml
guardrails:
  - guardrail_name: redactllm
    litellm_params:
      guardrail: redactllm.integrations.litellm.RedactLLMGuardrail
      mode: [pre_call, post_call]   # both: pre_call masks, post_call restores
      default_on: true
```

Each proxy request gets its own placeholder numbering, so one caller's values can never be
restored into another caller's response.

All integrations follow the same settings as the rest of redactllm: policies, custom patterns,
`mode`, `on_error` (a blocked request raises `redactllm.RedactionError`), audit callbacks, and the
off switches.

### Google ADK

```bash
pip install "redactllm[google-adk]"
```

```python
from google.adk.agents import Agent
from google.adk.apps import App
from redactllm.integrations.google_adk import RedactionPlugin

agent = Agent(name="support", model="gemini-3-pro", tools=[send_sms])
app = App(name="support", root_agent=agent, plugins=[RedactionPlugin()])
```

Or pass it to a runner: `Runner(..., plugins=[RedactionPlugin()])`. One plugin covers every agent in the
app and every model ADK calls, Gemini or others through `LiteLlm`. The model sees `<PHONE_1>`; session
history keeps the real values. The model's reply and its function-call arguments are restored before
ADK records them, so `send_sms` gets the real number. Streamed (SSE) replies are restored chunk by chunk.
Each model call gets its own placeholder numbering, so on a server shared by many users one user's values
can never be restored into another user's reply. Needs google-adk 1.14 or newer.

### Plain text

```python
r = redactllm.redact("call 98450 12345, mail ravi@example.com")
r.text  # 'call <PHONE_1>, mail <EMAIL_1>'
r.counts  # {'PHONE': 1, 'EMAIL': 1}
redactllm.restore("We'll call <PHONE_1>")  # "We'll call 98450 12345"
```

```bash
echo "call 98450 12345" | redactllm          # try it from the terminal
```

### Restore with part of each value hidden

Showing the answer to someone who shouldn't see the full number (a support agent, a log, a screen
share)? `restore_partial()` puts values back with most characters starred, chosen per label:

```python
redactllm.restore_partial("Thanks <PERSON_1>, we'll call <PHONE_1> and mail <EMAIL_1>")
# "Thanks Ravi, we'll call ***** *2345 and mail r***@example.com"
```

| Label | Shown as |
|---|---|
| `PHONE`, `AADHAAR`, `CREDIT_CARD`, `IBAN`, `PAN`, `GSTIN`, `VOTER_ID` | last 4: `**** **** 0124` |
| `PASSPORT` | last 3 |
| `EMAIL`, `UPI_ID` | first letter + domain: `r***@okhdfcbank` |
| `IFSC` | bank code: `HDFC*******` |
| `API_KEY`, `IP_ADDRESS` | first 4 / first 3 characters |
| `PERSON`, `ADDRESS`, your own labels | in full |

Spaces, dashes and `+` are kept, so values keep their shape. Change any label with a function, an int
(keep that many last characters), `"show"` or `"hide"`, and pick another mask character:

```python
from redactllm.reveal import keep_first

redactllm.restore_partial(text, rules={"PHONE": 2, "PERSON": "hide", "EMPLOYEE_ID": keep_first(3)}, char="X")
```

## What it detects

| Label | Examples | How it's validated |
|---|---|---|
| `EMAIL` | ravi.k@example.co.in | format |
| `PHONE` | +91 98450 12345, 098450-12345, 984-501-2345, +44 20 7946 0958 | Indian mobile rules, international length |
| `CREDIT_CARD` | 4111 1111 1111 1111 | Luhn checksum |
| `IBAN` | GB82 WEST 1234 5698 7654 32 | mod-97 checksum |
| `IP_ADDRESS` | 203.0.113.9, 2001:db8::1 | real IPv4/IPv6 (not localhost) |
| `API_KEY` | OpenAI, Anthropic, AWS, GitHub, Slack, Google, Hugging Face keys | known prefixes |
| `AADHAAR` | 2345 6789 0124 | 12 digits, first digit 2-9, **Verhoeff checksum** |
| `PAN` | AAPFU0939F | structure + valid holder-type letter |
| `GSTIN` | 27AAPFU0939F1ZV | state code + embedded PAN + **check character** |
| `IFSC` | HDFC0001234 | structure |
| `UPI_ID` | ravi@okhdfcbank, 9845012345@ybl | known UPI handles, or any handle near the word "UPI" |
| `PASSPORT` | K1234567 | format + the word "passport" nearby |
| `VOTER_ID` | ABC1234567 | format + "voter"/"EPIC" nearby |
| `PERSON` | Mr. Ravi Kumar, Smt. Lakshmi, S/o Ramesh Kumar, "my name is Priya", Anitha Sharma | cue words + Indian name lists (see below) |
| `ADDRESS` | Flat 302, Sai Residency, Koramangala, Bengaluru 560034 | Indian address structure (see below) |

Checksums and context words matter: an order number that merely *looks* like an Aadhaar or a card
fails the checksum and is left alone, so your prompts aren't over-redacted.

### Names and addresses, without models

`PERSON` is found from cues, never from a model:

- **Honorifics:** Mr./Mrs./Ms./Dr./Prof., Shri/Sri/Smt./Kumari, Thiru/Thirumathi... `Mr. <PERSON_1>`
  keeps the title so the model can still address the person politely.
- **Self-introductions:** "my name is…", "myself…", "mera naam…", form labels like `Name:`,
  `Father's name:`, `Patient name -`. Weaker cues ("I'm…", "this is…", "call me…") count only when
  the word is a known name, so "I'm happy" and "this is great" are left alone.
- **Relations:** S/o, D/o, W/o, C/o, "son of"... both the name after the marker and the one before it
  (`Ravi Kumar S/o Ramesh Kumar`).
- **Name lists:** capitalised runs that start with a common Indian given name or end with a common
  surname (`Priya Venkataraman`, `Anitha Sharma`), initials with a name (`K.S. Ramesh`), and a name
  followed by `ji`, `sir`, `garu`, `here` or `speaking`.

Runs followed by a street or organisation word (`Rajiv Gandhi Road`, `Indira Gandhi Airport`,
`Ganesh Chaturthi`) are place or festival names and are left alone. Teach it your users' names:

```python
redactllm.add_names(first_names=["Abhiram"], surnames=["Venkatachalam"])
```

`ADDRESS` is found from the structure of Indian addresses. Each part adds weight: flat, house or plot
numbers (`Flat 302`, `H.No 12-3-456`, `#45`), 6-digit PIN codes, streets and areas (`MG Road`,
`Indira Nagar`, `Sector 21`, `4th Cross`, `Sai Residency`), landmarks (`near Shiv Mandir`,
`opp. SBI`), cities and states. Parts that sit together and add up to a house-level address are
masked as one value; a cue like `Address:`, `R/o`, `I live at` or `deliver to` makes it easier.
A street or a city on its own (`MG Road, Bengaluru`, `Mumbai 400001`) is not someone's address and
is left alone, and so is a 6-digit number on its own (an OTP).

```python
redactllm.redact("Ravi Kumar S/o Ramesh Kumar, R/o Flat 302, Sai Residency, Indiranagar, Bengaluru 560038").text
# '<PERSON_1> S/o <PERSON_2>, R/o <ADDRESS_1>'
```

Don't want them? `redactllm.set_policy({"PERSON": "allow", "ADDRESS": "allow"})`.

### Add your own

```python
redactllm.add_pattern("EMPLOYEE_ID", r"\bEMP-\d{6}\b")  # your ID formats
redactllm.add_terms("PROJECT", ["Project Falcon"])  # names, codenames, hostnames
redactllm.allow_terms(["support@acme.com"])  # never redact these
```

### Values your app already knows

If your app has the user's record, tell redactllm exactly what to hide. Names are covered without
any model, in any spacing, case or digit script:

```python
with redactllm.context(known={"PERSON": [user.name], "PHONE": [user.phone]}):
    client.chat.completions.create(...)
```

## Policies

Every label is **masked** (reversible) by default. Change it per label:

```python
redactllm.set_policy(
    {
        "EMAIL": "hash",  # <EMAIL#1f3a9c2e>: stable, not reversible
        "API_KEY": "drop",  # <API_KEY>: removed, not reversible
        "IP_ADDRESS": "allow",  # sent as-is
    }
)
```

The same value always gets the same placeholder (`+91 98450 12345` and `98450-12345` are both
`<PHONE_1>`), so the model can tell they're the same. Restore uses the first spelling it saw.
Use `with redactllm.session():` to give one conversation its own numbering.

## Production safety

**Roll out in stages:**

```python
redactllm.configure(mode="detect")  # 1. dry run: logs what it WOULD redact, changes nothing
redactllm.configure(mode="redact")  # 2. enforce (the default)
```

**Turn it off completely**, with no code change, by adding one line to your `.env` file
(or setting it as an environment variable):

```dotenv
REDACTLLM_ENABLED=false
```

When it is off, `install()` and `wrap()` patch nothing, the LangChain, LiteLLM and Google ADK integrations pass requests
through unchanged, and `redact()` returns the text as it is. Remove the line, or set it to `true`, to turn
protection back on. redactllm reads the first `.env` it finds in the current folder or a folder above it,
once, at the first call; restart your app after you change the file. A real environment variable wins over
`.env`. Values other than `true`/`false` (`1`/`0`, `yes`/`no`, `on`/`off`) are ignored with a warning, and
protection stays on. `REDACTLLM_MODE=off` (or `detect`) also works, in the environment or in `.env`, and only
stops requests from being rewritten.

**Decide what happens on failure:**

| `on_error=` | If redaction itself fails |
|---|---|
| `"block"` (default) | Nothing is sent. Your SDK raises its normal `BadRequestError` with a message starting "redactllm blocked this request". |
| `"passthrough"` | The original request is sent and a warning is logged. |

**Audit without leaking:** the `redactllm` logger and `on_redact` callbacks report counts, never values:

```python
@redactllm.on_redact
def audit(event):
    metrics.increment("pii.redacted", tags=event["counts"])  # {"PHONE": 1, "EMAIL": 1}
```

**Other guarantees:**
- Only user text is rewritten: message content, system prompts, tool results and tool-call
  arguments. Model names, roles, IDs, tool schemas and images are never touched.
- Unknown endpoints (files, models, batches...) and non-JSON requests pass through unchanged.
- The vault (placeholder ↔ original value) lives in your process memory with a size cap. Nothing is
  written to disk or sent anywhere.
- When streaming, at most a few characters (a possible partial placeholder) are held back, and
  always released before the end of the text.

## How it works

redactllm wraps the transport of the `httpx`/`httpx2` client that the OpenAI and Anthropic SDKs use.
It reads each outgoing request, rewrites only the text fields for that API format, and restores
placeholders in the JSON response or in each server-sent event of a stream. Because it works at the
HTTP layer rather than patching SDK methods, it keeps working when the SDKs change.

## Limits (v0.1)

- **Names and addresses** are found from cues and structure, not a model. A name with no cue that
  isn't in the name lists ("Zorawar said...") is missed, and so are names written in Indic scripts and
  addresses outside India's format. Well-known people (`Sachin Tendulkar`) are masked like anyone else.
  For values you already know, `context(known=...)` is exact; use `add_names()` and `add_terms()` for
  the rest.
- **The google-genai SDK** isn't hooked by `install()` yet. The Gemini request format is supported
  when you call the REST API through an httpx client wrapped with `wrap()`/`http_client()`.
- **LiteLLM:** `install()` only sees LiteLLM calls that go through the OpenAI SDK. For every other
  provider use `redactllm.integrations.litellm.completion()` or the Proxy guardrail. The guardrail
  covers `/chat/completions`; other Proxy endpoints (`/v1/messages`, `/responses`, embeddings)
  pass through unchanged for now.
- **LangChain streaming:** with `RedactionMiddleware`, tokens streamed while the model is still
  answering (`stream_mode="messages"`) show placeholders. The final messages in the agent's state
  are restored.
- **Google ADK:** `RedactionPlugin` masks the request as the plugins see it. Text that an agent's own
  `before_model_callback` adds afterwards is not masked; put that logic in a plugin listed before
  `RedactionPlugin`. Live (bidirectional audio/video) sessions via `run_live` are not covered.
- Detection is rule-based: it catches the formats listed above, not every possible personal detail.
  Test with `mode="detect"` on your real traffic before relying on it for compliance.

## Roadmap

- google-genai integration
- LiteLLM Proxy: `/v1/messages` and `/responses` endpoints
- Optional local NER taggers (`redactllm[ner]`), never LLMs and never remote calls
- Health and finance presets (ABHA numbers, clinical field labels, date shifting)

## License

[Apache-2.0](LICENSE). Free for personal and commercial use.
