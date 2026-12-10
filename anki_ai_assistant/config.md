Tools > Add-ons > Config and the ⚙ button of the chat open the add-on's settings dialog; this file describes the settings it saves.

**providers**: OpenAI-compatible endpoints, any number of them. `api_base` must end with `/v1` (Ollama: `http://localhost:11434/v1`). The key is stored in plain text. An empty `api_key` falls back to the environment variable `<PROVIDER>_API_KEY`, e.g. `OPENROUTER_API_KEY`.

**roles**: which provider and model each agent uses.
- `manager`: the chat assistant that works with your collection. A cloud model is recommended.
- `searcher`: finds and downloads images for a word.
- `validator`: checks the found images, so its model must accept image input.

`reasoning_effort` is passed to the API as is (`none`, `low`, `medium`, `high`); leave it empty to use the model's default. With Ollama, `none` turns thinking off, which makes reasoning models like qwen3.5 several times faster.

`max_steps` limits the agent's steps per request.

`extra_body` (optional) adds fields to every request of the role. On OpenRouter it picks who serves the model: the cheapest hosts often break tool calls, so the assistant fails to act. For example `"extra_body": {"provider": {"order": ["fireworks", "together", "deepinfra"]}}` tries those hosts first; add `"allow_fallbacks": false` to use only them.

**profiles**: saved sets of the three roles, to switch all three models at once in the chat without opening the settings. `roles` is the profile in use and `profile_name` its name; `profiles` holds the others, each `{"name": "...", "roles": {"manager": {...}, "searcher": {...}, "validator": {...}}}` with role configs as above. In the settings dialog, "Profile" at the top of the Models tab lists them: pick one to edit it, "New" saves another one (a copy of the shown one to change), and the one shown when you save is used. A profile without a name is shown as its assistant's "provider / model". When you pick one in the chat, the one used before is saved with its settings, so switching back restores them; the new models answer from the next request of the same dialog.

**openserp_base_url**: a self-hosted OpenSERP server, tried first for image search. Images come from Wikipedia and Wikimedia Commons without it (and when it is not running), so it can stay empty.

**tavily_api_key**: optional fallback for image search when the existing sources yield no usable image. Set it in AI Assistant settings under General, or use the `TAVILY_API_KEY` environment variable (the development CLI also reads it from `.env`). A key saved in Anki's add-on config is stored in plain text. For a comparison, run the same image requests with and without the key in fresh dialogs and count how many produce a downloaded image that passes validation.

`llm_timeout` is the per-request timeout in seconds, `llm_max_retries` how many times a failed request is resent.

`context_length` (optional, Ollama only; other providers ignore it) is the model's context window in tokens; `0` or no value uses the Ollama server's default (`OLLAMA_CONTEXT_LENGTH`, often 4096 or 8192). The assistant's instructions and tools alone take about 5500 tokens, so 16384 is the minimum for the manager and 32768 is recommended for longer dialogs; a larger context needs more memory. Ollama's OpenAI endpoint cannot set the context per request, so the add-on creates a model `<model>-ctx<N>` in Ollama once: it uses the same weights, nothing is downloaded, and it appears in `ollama list`. When the dialog outgrows the context, the assistant stops with an error instead of answering nonsense.

Changes take effect in the next dialog.
