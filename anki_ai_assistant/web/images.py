"""image_searcher: a managed agent that finds, downloads and validates a picture for one word."""

import base64
import importlib.resources
import json
import threading
from concurrent.futures import Future, wait
from contextvars import copy_context
from time import monotonic
from io import BytesIO
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from smolagents import Model, Tool, ToolCallingAgent
from smolagents.agents import RunResult, populate_template
from smolagents.models import ChatMessage, MessageRole

from ..core.catalog import validator_api
from ..core.history import NativeToolHistory
from ..core.logs import log, log_step, short
from ..core.telemetry import observation, payload, score, update
from .download import DownloadFileTool
from .net import WebCache
from .search import OpenSERPWebPageSearchTool, SearchCooldown, TavilyImageSearchTool, WebImageSearchTool

WORD_TIMEOUT = 60
MAX_ATTEMPTS = 2

SEARCHER_INSTRUCTIONS = """You are a web image search agent. You get ONE word or concept and must find a picture that clearly depicts it.
1. Call web_image_search with ONLY the English translation, e.g. query='dog' for 'Hund (dog)'.
   Never put the foreign word into the query: it is often a false friend in English (Hund -> "hound").
   It returns a list of results with 'title', 'image_url' and 'thumbnail_url'.
   Pick a result whose title suggests ONE typical example of the thing. Skip titles with
   "types", "breeds", "chart", "collage", "set", "infographic", "meme", "vs", "list".
   The lead image of the Wikipedia article about the thing itself (e.g. "Wikipedia article 'Dog'", not a film,
   band or company of that name) is usually a good typical example.
2. Call download_file with the chosen result's image_url and a file name, e.g. filename='hund.jpg'.
   If the download fails (403, 404, hotlinking), call download_file with its thumbnail_url or try the next result.
3. Only after download_file has returned the saved path, call final_answer with word, image_url and that image_path.
Call one tool per step and wait for its result: never call download_file and final_answer in the same step.
Your answer is checked by an image validator. If it rejects the image, read the reason and try another image."""

TAVILY_INSTRUCTIONS = """
If web_image_search returns no usable candidate, or its candidates cannot be downloaded or pass validation,
call tavily_image_search with the English meaning. Add context to distinguish ambiguous words.
Download and submit a Tavily candidate for the same validation before giving up, if one is available."""

# Replaces smolagents' default managed agent task, which asks for a free-form 3-section report
SEARCHER_TASK_TEMPLATE = """You're '{{name}}', a helper agent. Your manager submitted this task:
---
{{task}}
---
Finish by calling final_answer with word, image_url and image_path.
If you cannot find a suitable image, call final_answer with word and error="<what went wrong>" instead."""

SEARCHER_DESCRIPTION = (
    "Finds, downloads and validates an image for ONE word. Pass the word and its English translation, "
    "e.g. word='Hund', meaning='dog'. Never retry a skipped word. Returns a dict with 'word', 'image_url' and "
    "'image_path' (a local file to store in the collection media), or with 'word' and 'error'."
)


class SearcherFinalAnswerTool(Tool):
    """Replaces the default final_answer, whose 'any' answer smolagents exposes to the model as a string:
    the model then cannot pass a dict and writes free-form text instead."""

    name = "final_answer"
    description = ("Provides the final answer: the found image, or an error if no suitable image was found. "
                   "Pass either image_url and image_path, or error.")
    inputs = {
        "word": {"type": "string", "description": "The word the image was searched for, e.g. 'Hund'."},
        "image_url": {"type": "string", "description": "URL the image was downloaded from.", "nullable": True},
        "image_path": {"type": "string", "description": "Local path returned by download_file.", "nullable": True},
        "error": {"type": "string", "description": "What went wrong, if no suitable image was found.",
                  "nullable": True},
    }
    output_type = "object"

    def forward(self, word: str, image_url: str | None = None, image_path: str | None = None,
                error: str | None = None) -> dict:
        image_url, image_path, error = _given(image_url), _given(image_path), _given(error)
        # Models fill every argument, e.g. error="None" next to a found image: the image wins
        if image_path or not error:
            return {"word": word, "image_url": image_url, "image_path": image_path}
        return {"word": word, "error": error}


def _given(value: Any) -> str | None:
    """None for an argument the model left empty in words: "", "None", "null", "n/a"."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in ("", "none", "null", "n/a", "-") else text


class DictManagedAgent(NativeToolHistory, ToolCallingAgent):
    """A managed agent that hands its final_answer to the manager as is.

    smolagents wraps a managed agent's answer into "Here is the final answer from your managed agent ...: {...}",
    and the manager then wastes steps parsing the dict back out of that text.

    The manager often calls it for several words in one step, and smolagents runs such calls in parallel threads
    on this one agent: they shared its memory and step counter, mixed their histories and broke smolagents' loop
    ("cannot access local variable 'final_answer'"). So the calls run one after another."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._call_lock = threading.Lock()

        self.reset_limits()
        self._pending = None

    def reset_limits(self):
        self._limits = {}

    def __call__(self, word: str | None = None, meaning: str | None = None, **kwargs):
        # Standalone callers also use the original smolagents task="Hund (dog)" API.
        task = word or kwargs.pop("task", "")
        if not task.strip():
            raise ValueError("Provide the original word or phrase.")
        # Parallel calls queue here. Waiting for another word does not spend a new word's minute.
        with self._call_lock:
            key = " ".join(task.partition("(")[0].casefold().split()) or task.casefold()
            attempts, deadline = self._limits.get(key, (0, monotonic() + WORD_TIMEOUT))
            if monotonic() >= deadline:
                return self._skip(task, "Time limit reached")
            if attempts >= MAX_ATTEMPTS:
                return self._skip(task, "Attempt limit reached")
            self._limits[key] = attempts + 1, deadline
            # A timed-out HTTP request may still be unwinding. Never share agent memory with it.
            if self._pending and not self._pending.done():
                wait([self._pending], timeout=max(0, deadline - monotonic()))
                if not self._pending.done() or monotonic() >= deadline:
                    return self._skip(task, "Previous search still busy")

            query = f"{task} ({meaning})" if meaning else task
            future = self._pending = Future()

            def run_search():
                try:
                    future.set_result(self._search(query, **kwargs))
                except Exception as exc:
                    future.set_exception(exc)

            threading.Thread(target=copy_context().run, args=(run_search,), daemon=True).start()
            wait([future], timeout=max(0, deadline - monotonic()))
            if not future.done() or monotonic() >= deadline:
                self.interrupt()
                return self._skip(task, "Time limit reached")
            answer = future.result()
            if "error" in answer and attempts + 1 >= MAX_ATTEMPTS:
                return self._skip(task, answer["error"])
            return answer

    def process_tool_calls(self, chat_message, memory_step):
        # An in-flight model response can arrive after interrupt(). Discard its tool calls.
        if self.interrupt_switch:
            raise TimeoutError("Image search interrupted")
        yield from super().process_tool_calls(chat_message, memory_step)

    def provide_final_answer(self, task):
        if self.interrupt_switch:
            raise TimeoutError("Image search interrupted")
        return super().provide_final_answer(task)

    def _skip(self, task, reason):
        log.info("Skipping image for %r: %s", task, reason)
        return {"word": task, "skipped": True,
                "error": f"{reason}. Skip this image. Do not retry. Continue with the remaining fields and words."}

    def _search(self, task, **kwargs):
        self.manager_task = task
        log.info("%s task: %s", self.name, task)
        full_task = populate_template(self.prompt_templates["managed_agent"]["task"],
                                      variables=dict(name=self.name, task=task))
        result = self.run(full_task, **kwargs)
        answer = result.output if isinstance(result, RunResult) else result
        if isinstance(answer, str):
            try:
                answer = json.loads(answer)
            except json.JSONDecodeError:
                pass
        if not isinstance(answer, dict):
            # After max_steps smolagents asks the model for an answer without tools: free text, or a list of
            # text parts. As the result it looked like a call or an image to the manager
            # The model's own words then are often a call written as text: the manager needs the real reasons
            answer = {"word": task, "error": "image_searcher used all its steps without an image. "
                                             + (self._last_errors() or "No errors were reported.")}
        return answer

    def _last_errors(self, count: int = 3) -> str:
        """The last distinct errors of the run: failed downloads, rejected images."""
        errors = []
        for step in reversed(getattr(self.memory, "steps", [])):
            error = getattr(step, "error", None)
            if error is None or "max steps" in str(error).lower():
                continue
            text = str(error).strip().replace("\n", " ")[:250]
            if text not in errors:
                errors.append(text)
            if len(errors) == count:
                break
        return " Last errors: " + " | ".join(reversed(errors)) if errors else ""


def _searcher_prompt_templates() -> dict:
    templates = yaml.safe_load(
        importlib.resources.files("smolagents.prompts").joinpath("toolcalling_agent.yaml").read_text(encoding="utf-8"))
    templates["managed_agent"]["task"] = SEARCHER_TASK_TEMPLATE
    return templates


# Free-form answers drift into describing the image without a clear verdict; a JSON schema forces one.
# The reason goes first so the model looks at the image before it decides
VERDICT_FORMAT = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": ["YES", "NO"]}},
    "required": ["reason", "verdict"],
}}}

VALIDATOR_PROMPT = """Is the image above a good picture for a vocabulary flashcard for '{task}'?
It must show ONE typical, instantly recognizable example of the thing as the main subject. Photos and clear drawings or clipart are both fine.
Reject (NO) if it is any of:
- a collage, grid, chart, infographic or diagram with several items or variants;
- mostly text or labels, or a screenshot;
- an unusual or specific variant instead of a typical one (a rare breed, a meme or parody);
- the thing is tiny or hard to make out.
A background, a close-up or a slightly blurred backdrop is fine.
Give a short reason and the verdict YES or NO."""

ANSWER_FORMAT_ERROR = "final_answer must be a dict with keys 'word', 'image_url', 'image_path', or 'word' and 'error'."

# Searches without a single download after which giving up is accepted: the search finds nothing usable
GIVE_UP_AFTER_SEARCHES = 3


def _decider_verdict(model, image: Image.Image, task: str) -> tuple[str, str]:
    """Ask independent yes/no questions in one OpenRouter Decisions request."""
    criteria = {
        "match": f"The image clearly illustrates the vocabulary concept '{task}'.",
        "typical": "One typical, instantly recognizable example is the main subject. "
                   "It is large enough to see clearly and is not a rare variant, meme or parody.",
        "simple": "This is a single photo or illustration, free of distracting text, labels, "
                  "screenshots, collages, grids and multi-item diagrams.",
    }
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    log.info("Image validation via Decisions model=%s", model.model_id)
    response = model.client.post("/decisions", cast_to=dict[str, Any], body={
        "model": model.model_id,
        "state": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}],
        "questions": {key: {"type": "noul", "instructions": text} for key, text in criteria.items()},
    })
    answers = response.get("answers") if isinstance(response, dict) else None
    scores = {}
    for key in criteria:
        answer = answers.get(key) if isinstance(answers, dict) else None
        value = answer.get("noul") if isinstance(answer, dict) and answer.get("type") == "noul" else None
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise RuntimeError(f"Decisions API returned no valid probability for '{key}'.")
        scores[key] = value
    failed = [criteria[key] for key, value in scores.items() if value < 0.5]
    reason = ", ".join(f"{key}={value:.3f}" for key, value in scores.items())
    if failed:
        return "NO", reason + ". Unmet criteria: " + " ".join(failed)
    return "YES", reason


def _chat_verdict(model, image: Image.Image, task: str) -> tuple[str, str]:
    response = model.generate([ChatMessage(role=MessageRole.USER, content=[
        {"type": "image", "image": image},
        {"type": "text", "text": VALIDATOR_PROMPT.format(task=task)},
    ])], response_format=VERDICT_FORMAT)
    text = response.content if isinstance(response.content, str) else str(response.content)
    try:
        answer = json.loads(text)
        return answer["verdict"], answer["reason"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "NO", f"unreadable validator answer {text.strip()[:200]!r}"


def _tool_calls(memory: Any) -> list[str]:
    """Names of the tools the agent called in this run (the step being checked is not in memory yet)."""
    return [call.name for step in getattr(memory, "steps", []) for call in (getattr(step, "tool_calls", None) or [])]


def make_image_validator(model: Model, download_dir: Path, tavily_enabled: bool = False):
    """Build a final_answer check for image_searcher. It raises with a reason the agent can act upon."""
    download_dir = Path(download_dir).resolve()

    def validate_image(final_answer: Any, memory: Any, agent: Any = None) -> bool:
        if isinstance(final_answer, str):
            try:
                final_answer = json.loads(final_answer)
            except json.JSONDecodeError:
                raise ValueError(ANSWER_FORMAT_ERROR)
        if not isinstance(final_answer, dict) or not ({"word", "image_path"} <= final_answer.keys()
                                                      or "error" in final_answer):
            raise ValueError(ANSWER_FORMAT_ERROR)
        if "error" in final_answer:
            # Let the searcher give up and report to the manager instead of looping until max_steps,
            # but only after it really tried: models give up with an invented reason before any download
            calls = _tool_calls(memory)
            tavily = getattr(agent, "tools", {}).get(TavilyImageSearchTool.name)
            if tavily_enabled and (not tavily or tavily.cooldown.available()) and TavilyImageSearchTool.name not in calls:
                if "download_file" in calls or "web_image_search" in calls:
                    raise ValueError("Try tavily_image_search before giving up. Download and submit a usable result.")
            if "download_file" in calls or calls.count("web_image_search") >= GIVE_UP_AFTER_SEARCHES:
                return True
            if tavily_enabled and TavilyImageSearchTool.name in calls:
                return True
            raise ValueError("Do not give up yet: call web_image_search, then download_file with a result's "
                             "image_url (or its thumbnail_url), and answer with the path download_file returns.")
        word, path = final_answer["word"], final_answer["image_path"]
        # Models invent paths like /tmp/x.jpg instead of downloading
        if not path or not Path(path).resolve().is_relative_to(download_dir) or not Path(path).is_file():
            raise ValueError(f"'{path}' is not a downloaded file. Call download_file with the image_url and a "
                             "filename, and pass exactly the path it returns as image_path.")

        try:
            image = Image.open(path)
            image.load()
        except Exception as e:
            raise ValueError(f"Cannot open image '{path}' ({e}). It may be an HTML page, not an image: "
                             "download another result or its thumbnail.")
        image = image.convert("RGB")
        image.thumbnail((512, 512))

        # The manager's task holds the word as asked (e.g. 'Hund (dog)'), not as the searcher echoed it.
        # Not agent.task: that is the whole searcher prompt, and with it the model describes the image
        # instead of giving a verdict
        task = getattr(agent, "manager_task", None) or word
        with observation("image_validation", as_type="evaluator", input=payload(task)) as span:
            base = str(getattr(getattr(model, "client", None), "base_url", ""))
            api = validator_api(base, getattr(model, "model_id", ""), getattr(model, "validator_api_type", "auto"))
            check = _decider_verdict if api == "decisions" else _chat_verdict
            verdict, reason = check(model, image, task)
            update(span, metadata={"accepted": verdict == "YES"}, output=payload(reason))
            score(span, "image_validator_accepted", verdict == "YES")
        log.info("validator %s for %r, %s: %s", verdict, task, path, short(reason, 500))
        if verdict != "YES":
            raise ValueError(f"Image validator rejected '{path}' for '{word}': {reason}. "
                             "Find and download another image that avoids this problem.")
        return True

    return validate_image


def build_image_searcher(model: Model, validator_model: Model, download_dir: Path, cache: WebCache,
                         max_steps: int, verbosity_level: int, openserp_base_url: str = "",
                         tavily_api_key: str = "") -> DictManagedAgent:
    """Try Wikimedia or OpenSERP first, with Tavily available as a fallback."""
    tools: list[Tool] = []
    cooldown = SearchCooldown()
    client = None
    if openserp_base_url:
        from openserp import OpenSERP

        client = OpenSERP(base_url=openserp_base_url)
        tools.append(OpenSERPWebPageSearchTool(client, cooldown))
    tools += [WebImageSearchTool(cache, client, cooldown), DownloadFileTool(download_dir), SearcherFinalAnswerTool()]
    tavily_api_key = tavily_api_key.strip()
    instructions = SEARCHER_INSTRUCTIONS
    if tavily_api_key:
        tools.append(TavilyImageSearchTool(cache, tavily_api_key))
        instructions += TAVILY_INSTRUCTIONS
    return DictManagedAgent(
        model=model,
        tools=tools,
        name="image_searcher",
        description=SEARCHER_DESCRIPTION,
        instructions=instructions,
        prompt_templates=_searcher_prompt_templates(),
        max_steps=max_steps,
        final_answer_checks=[make_image_validator(validator_model, download_dir, bool(tavily_api_key))],
        # The manager's log shows only the call and its result: the searches, downloads and rejections go here
        step_callbacks=[log_step],
        verbosity_level=verbosity_level,
    )
