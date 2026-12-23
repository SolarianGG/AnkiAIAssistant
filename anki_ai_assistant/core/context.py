"""What the user's request is about, when it comes from Anki's browser or editor rather than the chat alone."""

import json
from dataclasses import dataclass

MAX_CONTEXT_IDS = 200


@dataclass(frozen=True)
class DeckRef:
    id: int
    name: str


@dataclass
class DeckSelection:
    once: tuple[DeckRef, ...] = ()
    pinned: tuple[DeckRef, ...] = ()

    @property
    def active(self) -> tuple[DeckRef, ...]:
        return self.once or self.pinned

    def resolve(self, col) -> tuple[DeckRef, ...]:
        resolved = []
        for deck in self.active:
            current = col.decks.get(deck.id, default=False)
            if current is None:
                raise ValueError(f'Deck "{deck.name}" no longer exists. Review your deck selection.')
            resolved.append(DeckRef(deck.id, current["name"]))
        return tuple(resolved)


@dataclass(frozen=True)
class NotesContext:
    note_ids: tuple[int, ...]
    source: str  # "browser" or "editor"

    @property
    def label(self) -> str:
        """Shown in the chat next to the request."""
        count = len(self.note_ids)
        if self.source == "editor":
            return "the note in the editor"
        return f"{count} selected note" + ("" if count == 1 else "s")


ENRICH_REQUEST = ("Enrich this note: fill its empty fields (e.g. a translation, grammar, an example sentence) "
                  "with dictionary_lookup, and add a picture and a pronunciation recording if the note type has fields "
                  "for them. Do not change fields that are filled.")


def task_with_context(task: str, context: NotesContext | None, decks: tuple[DeckRef, ...] = ()) -> str:
    details = []
    if context and context.note_ids:
        details.append(_notes_description(context))
    if decks:
        names = json.dumps([{"name": d.name, "id": d.id} for d in decks], ensure_ascii=False)
        details.append(
            f"Selected Anki decks for this request only, in selection order: {names}. "
            "Use their exact full names. For add_notes use the sole selected deck by default. "
            "With multiple decks, ask which destination to use if unclear. Add to multiple decks "
            "only if explicitly requested. If the request conflicts with the selection, ask before acting."
        )
    return "\n".join(details) + "\n\nRequest: " + task if details else task


def _notes_description(context: NotesContext) -> str:
    ids = list(context.note_ids[:MAX_CONTEXT_IDS])
    if context.source == "editor":
        where = "The user is editing this note in Anki's editor"
    else:
        where = "The user selected these notes in Anki's browser"
    text = f"{where}: note ids {ids}."
    if len(context.note_ids) > MAX_CONTEXT_IDS:
        text += f" Only the first {MAX_CONTEXT_IDS} of {len(context.note_ids)} are listed."
    text += " Look them up with search_notes (e.g. query \"nid:1,2\") before acting on them."
    return text
