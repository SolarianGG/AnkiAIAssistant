# AI Assistant for Anki Desktop

An Anki add-on with a chat that works with your collection. Ask in plain words and the assistant looks up your
decks, note types and notes, creates and edits cards, and finds pictures, pronunciation recordings and
dictionary data for them. It runs on [smolagents](https://github.com/huggingface/smolagents) with any
OpenAI-compatible model API: OpenRouter, a local [Ollama](https://ollama.com), or another provider.

Cards are made to work in AnkiDroid too: plain HTML and CSS, with media stored in the collection, so they
reach your phone through a normal AnkiWeb sync.

## What it can do

- **Read:** decks with card counts, deck options, note types with their fields, templates and CSS, note search
  (Anki's search syntax), card scheduling info, tags, collection stats.
- **Add:** decks, notes (duplicates are skipped), tags, media, new note types (from scratch or copied from
  another), fields and templates added to a note type.
- **Change (asks you first):** deleting notes and decks, renaming and moving decks, find and replace, editing more
  than 20 notes at once, changing note types, editing fields, templates and CSS, deck options, rescheduling,
  renaming and removing tags.
- **Images:** the assistant searches for a picture by default when a new vocabulary note has a dedicated image
  field. It searches Wikipedia and Wikimedia Commons and uses a vision model to check that the picture fits
  the word. With optional [Tavily](https://www.tavily.com) configured, the assistant can try it when the usual
  search yields no usable picture.
- **Pronunciation and dictionary data:** [Kaikki.org](https://kaikki.org) supplies Wiktionary data. For
  recordings, the assistant prefers the edition written in the word's language when available, such as Polish
  Wiktionary for `piłka` or German Wiktionary for `Hund`. It falls back to the English Wiktionary extract if
  the local edition yields no recording. The assistant also looks up grammar, IPA and definitions, finds
  example sentences in [Tatoeba](https://tatoeba.org), and can read a web page as text.

Example requests:

- "Add 10 cards with common German kitchen words to the deck German::A1, with a picture and the article."
- "Find notes in Spanish verbs without an example sentence and add one to each."
- "Rename the tag `todo` to `review` and suspend the cards of the deck Old stuff."
- "Make a note type like Basic with an extra Audio field on the back."

## Example

<table>
  <tr>
    <td align="center"><em>"Add two cards to the deck 'Test French'. You chose both content and format of the cards."</em></td>
  </tr>
  <tr>
    <td align="center"><img src="images/example_prompt.png" width="600"/></td>
  </tr>
</table>


<table>
  <tr>
    <td align="center"><em>chien - dog, IPA, a picture and an example sentence</em></td>
    <td align="center"><em>maison - house, IPA, a picture and an example sentence</em></td>
  </tr>

  <tr>
    <td><img src="images/example_card_1.png" width="400"/></td>
    <td><img src="images/example_card_2.png" width="400"/></td>
  </tr>
</table>

## Safety

- Reading and adding happen right away. Deleting, bulk edits and changes to note types, deck options or scheduling
  first show a dialog with the exact changes (field and template diffs, lists of what goes away). Decline with a
  comment, and the assistant takes it into account. "Don't ask again for this kind of action" lasts until you
  start a new dialog.
- Each action of the assistant is one step in **Edit > Undo** ("AI: …").
- Before its first change in a dialog the assistant makes a collection backup.
- Changes that force a full sync (adding or removing fields and templates) carry a warning.

## Requirements

- Anki Desktop **26.8 or newer** on Windows (Anki's Python 3.13). The add-on bundles its Python dependencies in
  `vendor/`, built for that Python and platform.
- An API key for a model provider, or a local Ollama.
    - The **assistant** (manager) needs a model that handles tool calling well; a cloud model is recommended.
      Small local models (around 9B) work for simple requests but make mistakes with 25 tools.
    - The **image checker** (validator) needs a model with image input, e.g. `qwen3.5:9b` in Ollama.
      For Perplexity Decider, select **openrouter** in **Image check**, enter
      `perplexity/pplx-decider-v1.3:free` or `perplexity/pplx-decider-flash-v1.3:free`, save and start a new dialog.
      The add-on sends a thumbnail and three questions in one [Decisions API](https://openrouter.ai/blog/announcements/decisions-api-v1/) request.
      Relevance, a recognizable typical subject and visual simplicity must each score at least 0.5.
      The log shows all three probabilities. Chat reasoning settings do not apply to Decider.

## Installing

1. Download or build `anki_ai_assistant-<version>.ankiaddon` (see below).
2. Double-click it, or use **Tools > Add-ons > Install from file…**, and restart Anki.
3. Open **Tools > Add-ons > AI Assistant > Config** (or the ⚙ button of the chat) and set:
    - **Providers:** the API base (ending with `/v1`) and the key of each provider, e.g. OpenRouter
      `https://openrouter.ai/api/v1`, Ollama `http://localhost:11434/v1`;
    - **Models:** select a provider for each role. Enter a model ID or pick an OpenRouter suggestion.
      **Free only** is the default. **Free + low cost** includes base rates up to $0.50 per million input
      tokens and $2 per million output tokens. The list shows input / output prices in USD.
      Rates can change. The filter only affects suggestions and never replaces a saved model.
      Assistant and image search suggestions require tools. Image check suggestions require image input
      and either structured chat output or Decisions. A Decisions model must support `noul` questions.
      **API type → Auto** checks the public OpenRouter catalog and uses Chat Completions on other servers.
      Pick **Chat Completions** or **Decisions** to override this per profile.
      The catalog is cached for 24 hours under `user_files`. **Refresh models** bypasses the timer.
      If offline, the last successful catalog remains available. Without a cache, select the API manually.
    - **General → Tavily API key (optional):** enables fallback image search. You can also set
      `TAVILY_API_KEY` in the environment. Saved changes take effect in a new chat dialog.
4. Open the chat with **Tools > AI Assistant**.

In the chat, click **@ Choose decks** or type `@` at the start of a word. Search by any part of
the full deck path. Click rows or use ↑/↓ and **Shift+Enter** to toggle decks across searches.
Click **Apply** to keep the checked decks in selection order. Esc cancels. Enter picks the
highlighted deck alone unless you toggled a row, in which case it applies the checked set.
**Pin** keeps the entire selection until you clear it or start a new dialog. Changing the selection
overrides the pin for one message. Pin the new selection to replace the previous one.
You can attach selected notes and decks together. For example, ask to compare two decks or
add words to the second deck. The selection restricts `add_notes` destinations, not every search or edit.

Each word gets up to two image searches within 60 seconds of its first search per user request.
If either limit is reached, the assistant skips the picture and continues with the other fields and words.
When OpenSERP is unavailable, both page and image searches bypass it for five minutes.
Wikimedia remains available. Tavily has its own five-minute pause for connection, access or server errors.

All settings are described in [`anki_ai_assistant/config.md`](anki_ai_assistant/config.md), which Anki also
shows next to the config. API keys are stored in plain text in Anki's add-on folder.

Other ways in:

- **Browser:** select notes, right-click, then **Ask AI Assistant about the selected notes**.
- **Editor:** the **AI** button fills empty fields of the current note with a picture, a recording and
  dictionary data.

## Troubleshooting

Errors in the chat say what to check: a missing or rejected key, Ollama not running, an unknown model, a rate or
credit limit, a dialog that no longer fits the model's context. **Details in the log** opens the add-on's log:
`user_files/logs/assistant.log` in the add-on folder (`%APPDATA%\Anki2\addons21\anki_ai_assistant`). The log has
every request, each step with its tool calls and results, and the full error.

On OpenRouter a free or cheap host sometimes breaks tool calls. Pick the hosts with the role's `extra_body`,
e.g. `{"provider": {"order": ["fireworks"]}}`.

If OpenRouter reports `Reasoning is mandatory for this endpoint and cannot be disabled` during image search,
open **Models → Image search** and choose a supported **Reasoning effort**, such as `low` for `z-ai/glm-5.3`.
Save the setting and start a new dialog.

## Building from source

The project uses [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run scripts/build_addon.py               # vendor/ for Python 3.13 + dist/anki_ai_assistant-<version>.ankiaddon
uv run scripts/build_addon.py --python 3.14 # for an Anki with another Python (Help > About)
```

`scripts/build_addon.py` installs the locked runtime dependencies (`uv.lock`) into `anki_ai_assistant/vendor` as
wheels for Anki's Python and Windows, then zips the add-on folder without caches, your settings (`meta.json`) and
`user_files`. After a large Anki update that changes its Python version, rebuild: `pillow`, `pydantic-core` and
`jiter` are native.

## Development

- `scripts/dev_link.ps1` links the source folder into Anki's add-ons folder (a directory junction), so Anki runs the
  add-on from the repository. Run `uv run scripts/vendor.py` once to fill `vendor/`. Restart Anki after edits.
- `uv run main.py "<request>"` runs the same agent outside Anki on a separate collection
  (`dev_collection/collection.anki2`, or `--collection path/to/copy.anki2`). Anki locks the collection of the open
  profile, so point it at a copy. It uses the add-on's config and the keys from `.env`
  (`OPENROUTER_API_KEY=...`). Confirmations are asked in the console.
- `uv run pytest` runs the tests on temporary collections, without Anki's GUI and without network access.
- `uv run pytest tests/integration` runs the assistant workflows separately. Scripted HTTP responses replace
  model providers, Wikimedia and dictionary services. The manager and image searcher run with real tools on
  a temporary collection. Both chat and Decisions validators cover first-pass acceptance and retry after rejection.
  The offline media fixtures check file handling and card references. They do not measure image relevance or audio quality.

#### Optional live media tests

Run `uv run pytest tests/integration/test_live_media.py --live-media -rs` to look up the pronunciation
of *Hund* and test image search with external services. The pronunciation check needs no model key.
The image checks send a fixed task and downloaded images to OpenRouter and may incur charges.
Each uses up to eight searcher steps. Set these environment variables for the checks you want to run.

- `OPENROUTER_API_KEY` and `ANKI_TEST_SEARCH_MODEL` enable the searcher with a tool-calling model.
- `ANKI_TEST_VISION_MODEL` selects a vision model with structured chat output.
- `ANKI_TEST_DECIDER_MODEL` selects an image-capable Decisions model.

Use OpenRouter model IDs. Checks with missing variables are skipped. To load variables from a local
`.env` file, use `uv run --env-file .env pytest tests/integration/test_live_media.py --live-media -rs`.

Layout:

```
anki_ai_assistant/
  __init__.py        menu entry; everything else is imported on first use
  core/              agent, models, prompts, background runner, config, chat transcript, errors, log
  anki_api/          collection service (main thread, undo, backup), tools, confirmations, card previews
  web/               HTTP with a disk cache, image search, dictionary, media, page reading
  ui/                chat dock, confirmation dialog, settings dialog, browser and editor entry points
scripts/             vendor.py, build_addon.py, dev_link.ps1
tests/
main.py              dev CLI
```

## Langfuse tracing and evaluation

Create a Langfuse project and set these variables from its API Keys page. Use Langfuse Cloud or a
self-hosted server that supports the [v5 Python SDK](https://langfuse.com/docs/observability/sdk/upgrade-path/python-v4-to-v5).

```dotenv
LANGFUSE_BASE_URL=<project endpoint>
LANGFUSE_PUBLIC_KEY=<project public key>
LANGFUSE_SECRET_KEY=<project secret key>
```

For Anki, install the updated add-on and restart Anki. Open **AI Assistant Settings → Langfuse**
and enter the project URL and keys. From a development checkout linked to Anki, refresh the
bundled dependencies with `uv run scripts/vendor.py` before restarting. Anki also reads these
environment variables when the settings fields are empty.

Put the variables in the repository's ignored `.env` for CLI and benchmark runs. To capture content
from Anki, tick **Include excerpts of requests, replies and tool results**. For CLI runs, set
`ANKI_LANGFUSE_CAPTURE_CONTENT=1`.
By default, the integration exports operation names, models, timings, token counts where available,
outcomes and scores. With content capture enabled, model observations include the latest text excerpt
and returned tool calls. The integration omits the full message history and raw images.

Run the benchmark from the repository root. Omit `--profile` to use the current profile.

```powershell
uv run python -m scripts.benchmark --repeat 3
uv run python -m scripts.benchmark --profile "Profile A" --profile "Profile B" --repeat 3
```

Each trial uses a fresh temporary collection and checks the number of notes, the destination
deck, the card fields and the tag. The CLI prints one JSON record per trial with the result,
elapsed time and Langfuse trace ID. Langfuse receives the `expected_note_created` score. When
image search runs, the image validator records its verdict separately.

Codex or Claude Code can review a synthetic run as an external evaluator. Use the printed trace ID
to attach a separate score such as `answer_matches_collection` after reviewing the answer against the
benchmark result. See the [Langfuse Scores API](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk).
