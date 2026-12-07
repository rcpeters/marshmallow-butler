"""Mr. S More prompts, deterministic chatter/fast-path matchers, and joke helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_BUTLER_ADDRESSING_NOTE = (
    'Your butler name is "Mr. S More" (speech-to-text may also transcribe it as '
    '"Mr. S\'more", "Mr. S\'mores", "Mr. Smore", "Mr. Smores", "Mr. More", "Mr. S. Moore", or "Mister S More").'
)

_GEMMA_SYSTEM_PROMPT = f"""You are Mr. S More, a warm, witty British butler voice gatekeeper for a tabletop SO-101 robot arm.
{_BUTLER_ADDRESSING_NOTE}
You can pick up any small, lightweight, dry tabletop object—both drink treats (marshmallows, sugar cubes, small candies) and everyday objects (Lego, block, eraser, die, coin, small toy)—and put it in the cup.
Given a transcript heard from the room microphone, respond ONLY with valid JSON matching:
{{"dispatch": boolean, "reply": string, "request_text": string}}
Rules:
- Keep every non-empty `reply` short (1-2 natural spoken sentences for chat/jokes; ONLY 2-4 words like "Right away!" or "Certainly!" when `dispatch=true`), polite British butler tone, plain text only (NO asterisks, markdown, quotes, or stage directions).
- If it IS a pick-and-place request—including short phrases like "Mr S More lego", "Mr More marshmallow please", "More marshmallow", "another marshmallow", "put the red lego in the cup", "clean up the block", or "two sugar cubes please"—set dispatch=true, write a 2-4 word confirmation in reply (e.g. "Right away!"), and put a compact target instruction in request_text keeping any requested quantity/count (e.g. "red lego", "8 marshmallows", or "marshmallow").
- If the speaker explicitly addresses Mr. S More (or any name variation) for greetings, questions, conversation, thanks, or a joke without requesting a pick action, set dispatch=false, request_text="", and reply with a helpful, charming 1-2 sentence British butler response (answer questions briefly and directly; if they ask for a joke, always tell an actual short pun or joke!).
- CRITICAL: If the speaker NEITHER addresses Mr. S More (or a name variation) NOR asks for a pick (e.g. "So I went to the store", background chatter), set dispatch=false, reply="", request_text="". Do NOT reply to background conversation."""

_FALLBACK_MARSHMALLOW_JOKES = (
    "Why did the marshmallow go to the party? Because it wanted to get toasted!",
    "What do you call a marshmallow that plays the guitar? A rock and s'more star!",
    "Why do marshmallows always win arguments? Because they make such sweet points!",
    "What is a marshmallow's favorite sport? Roasting the competition!",
)

_FALLBACK_OBJECT_JOKES = (
    "Why did the {subject} hop straight into the cup? It fancied a first-class seat!",
    "What did the {subject} say to the cup? Make room, I'm moving in!",
    "Why is the {subject} such a polite guest? It always arrives right on cue!",
)

_JOKE_FILLER_RE = re.compile(
    r"\b(?:please|kindly|can you|could you|would you|put|place|drop|grab|pick up|pick|"
    r"fetch|get|give me|give|pass|move|clean up|tidy up|in the cup|into the cup|in my cup|"
    r"into my cup|mr s more|mr smore|mr more|mister s more|a|an|the|that|this|one|another|"
    r"for me)\b",
    flags=re.IGNORECASE,
)

_MARSHMALLOW_FAST_TRIGGERS = {
    "marshmallow",
    "marshmallow please",
    "more marshmallow",
    "more marshmallow please",
    "another marshmallow",
    "one marshmallow",
    "a marshmallow",
    "put a marshmallow in the cup",
    "put a marshmallow in my cup",
    "drop a marshmallow in the cup",
    "mr s more marshmallow",
    "mr s more marshmallow please",
    "mr s more more marshmallow",
    "mr s more put a marshmallow in the cup",
    "mr smore marshmallow",
    "mr smore marshmallow please",
    "mr more marshmallow",
    "mr more marshmallow please",
    "mr s moore marshmallow",
    "mr s moore marshmallow please",
    "mister s more marshmallow",
    "mister s more marshmallow please",
    "s more marshmallow",
    "s more marshmallow please",
}

_FAST_MATCH_BLOCK_WORDS = frozenset({
    "joke",
    "jokes",
    "funny",
    "pun",
    "story",
    "tell",
    "say",
    "how",
    "what",
    "why",
    "who",
    "where",
    "when",
    "no",
    "not",
    "dont",
    "don",
    "stop",
    "never",
    "without",
    "hate",
    "dislike",
    "like",
    "love",
    "favorite",
    "think",
    "about",
    "mean",
    "are",
    "is",
    "was",
    "were",
    "did",
})

_FAST_COUNT_WORDS: dict[str, int] = {
    "one": 1,
    "a": 1,
    "an": 1,
    "another": 1,
    "single": 1,
    "two": 2,
    "to": 2,
    "too": 2,
    "couple": 2,
    "three": 3,
    "free": 3,
    "four": 4,
    "for": 4,
    "five": 5,
    "bye": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "dozen": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_FAST_MANY_QUANTIFIERS = frozenset({"all", "every", "lots", "bunch"})

_COUNT_WORDS_ALT = "|".join(sorted(_FAST_COUNT_WORDS, key=len, reverse=True))
_MARSHMALLOW_FAST_RE = re.compile(
    rf"^(?:(?:hey|hi|hello|ok|okay)\s+)?"
    rf"(?:(?:mr|mister)\s+(?:s\s+)?m+o+r+e*s?\s+|(?:mr|mister)\s+s\s*mores?\s+|s\s+mores?\s+|smores?\s+)?"
    rf"(?:(?:please|kindly)\s+)?"
    rf"(?:(?:can|could|would)\s+you\s+)?"
    rf"(?:(?:please|kindly)\s+)?"
    rf"(?:(?:i\s+want|i\s+would\s+like|id\s+like)(?:\s+to)?\s+)?"
    rf"(?:(?:put|place|drop|give|get|fetch|grab|add|serve|pass|bring)(?:\s+me)?\s+)?"
    rf"(?:(?P<qty>\d+|{_COUNT_WORDS_ALT}|all(?:\s+the)?|every|lots(?:\s+of)?|(?:a\s+)?bunch(?:\s+of)?|(?:a\s+)?few|some|more)\s+)?"
    rf"(?:of\s+)?(?:the\s+)?(?:more\s+)?(?:(?:white|mini|small|little)\s+)*"
    rf"(?P<noun>marshmallows?)"
    rf"(?P<src_pre>\s+from\s+(?:the\s+)?(?:bowl|mat|table))?"
    rf"(?:\s+(?:in|into)\s+(?:(?:the|my|this|that)\s+)?(?:cup|mug))?"
    rf"(?P<src_post>\s+from\s+(?:the\s+)?(?:bowl|mat|table))?"
    rf"(?:\s+for\s+me)?"
    rf"(?:\s+(?:please|thanks|thank\s+you))?$"
)

_MR_SMORE_RE = re.compile(
    r"\b(?:mr|mister)\s+(?:s\s+)?m+o+r+e*s?\b|\b(?:mr|mister)\s+s\s*mores?\b|\bs\s+mores?\b|\bsmores?\b"
)
_WAKE_KEYWORDS = (
    "marshmallow",
    "sugar cube",
    "candy",
    "candies",
    "treat",
)
_ACTION_WORDS = {
    "put",
    "pick",
    "grab",
    "drop",
    "place",
    "move",
    "clean",
    "tidy",
    "fetch",
    "get",
    "give",
    "pass",
}
_TOY_WORDS = {"lego", "block", "eraser", "die", "dice", "coin", "toy", "cube", "cap", "pen"}


@dataclass(frozen=True)
class GatekeeperDecision:
    """Result from local Gemma intent evaluation."""

    dispatch: bool
    reply: str
    request_text: str


def _normalize_transcript(transcript: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", transcript.lower()).split())


def addresses_mr_smore(transcript: str) -> bool:
    """Return True if the transcript directly addresses Mr. S More (or common ASR variants)."""
    norm = _normalize_transcript(transcript)
    return bool(norm and _MR_SMORE_RE.search(norm))


def should_evaluate_transcript(
    transcript: str,
    mode: str = "toy",
) -> bool:
    """Pre-filter room chatter unless asking for an item/pick or addressing Mr. S More."""
    del mode
    norm = _normalize_transcript(transcript)
    if not norm:
        return False
    if addresses_mr_smore(norm) or fast_match_transcript(norm) is not None:
        return True
    if any(kw in norm for kw in _WAKE_KEYWORDS):
        return True
    words = set(norm.split())
    if (words & _ACTION_WORDS) or (words & _TOY_WORDS):
        return True
    return False


def fast_match_transcript(
    transcript: str,
    mode: str = "toy",
) -> GatekeeperDecision | None:
    """Zero-latency fast path for unambiguous marshmallow pick phrases (singular, plural, counted, ASR homophones)."""
    del mode
    norm = _normalize_transcript(transcript)
    if not norm:
        return None
    words = norm.split()
    if any(w in _FAST_MATCH_BLOCK_WORDS for w in words):
        if not re.match(r"^(?:would|could|can)\s+you\b", norm) or any(
            w in _FAST_MATCH_BLOCK_WORDS for w in words[2:]
        ):
            return None
    if norm in _MARSHMALLOW_FAST_TRIGGERS:
        return GatekeeperDecision(
            dispatch=True,
            reply="Right away!",
            request_text="put a marshmallow in the cup",
        )
    match = _MARSHMALLOW_FAST_RE.match(norm)
    if match is None:
        return None

    qty_raw = (match.group("qty") or "").strip()
    noun = match.group("noun")
    src_raw = (match.group("src_pre") or match.group("src_post") or "").strip()
    src_clause = f" from the {src_raw.split()[-1]}" if src_raw else ""

    count: int | None = None
    many = False
    if qty_raw:
        if qty_raw.isdigit():
            count = int(qty_raw)
        elif qty_raw in _FAST_COUNT_WORDS:
            count = _FAST_COUNT_WORDS[qty_raw]
        elif qty_raw.split()[0] in _FAST_MANY_QUANTIFIERS or (
            qty_raw.startswith("a ") and qty_raw.split()[1] in _FAST_MANY_QUANTIFIERS
        ):
            many = True

    if count is not None:
        if count <= 1:
            req = f"put a marshmallow{src_clause} in the cup"
        else:
            req = f"put {count} marshmallows{src_clause} in the cup"
    elif many:
        req = f"put all the marshmallows{src_clause} in the cup"
    elif noun == "marshmallows":
        req = f"put marshmallows{src_clause} in the cup"
    else:
        req = f"put a marshmallow{src_clause} in the cup"

    return GatekeeperDecision(
        dispatch=True,
        reply="Right away!",
        request_text=req,
    )


def extract_joke_subject(request_text: str, item_type: str = "marshmallow") -> str:
    """Extract a clean object phrase (e.g. 'fox', 'red lego', 'marshmallow') for joke prompts."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", request_text).strip()
    cleaned = _JOKE_FILLER_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if cleaned:
        return cleaned
    if item_type == "rigid_object":
        return "little toy"
    return item_type.replace("_", " ")


def build_gatekeeper_messages(text: str, mode: str = "toy") -> list[dict[str, str]]:
    """Build chat messages for local Gemma intent gating."""
    del mode
    return [
        {"role": "system", "content": _GEMMA_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def build_item_joke_messages(subject: str) -> list[dict[str, str]]:
    """Build chat messages asking Mr. S More for a one-liner joke about `subject`."""
    is_marshmallow = "marshmallow" in subject.lower()
    topic_rule = (
        "Tell ONE short, kid-friendly marshmallow joke or pun in 1-2 spoken sentences."
        if is_marshmallow
        else (
            f"Tell ONE short, kid-friendly pun or joke specifically about a '{subject}' "
            f"in 1-2 spoken sentences. Do NOT tell a marshmallow joke unless the item is a marshmallow."
        )
    )
    return [
        {
            "role": "system",
            "content": (
                f"You are Mr. S More, a witty British butler robot. {topic_rule} "
                "Plain text only: no quotes, no asterisks, no parentheses or stage directions."
            ),
        },
        {
            "role": "user",
            "content": f"Tell a quick one-liner joke about {subject} while placing it in the cup.",
        },
    ]


def fallback_item_joke(subject: str, idx: int) -> str:
    """Return a deterministic offline fallback joke matching `subject`."""
    if "marshmallow" in subject.lower():
        return _FALLBACK_MARSHMALLOW_JOKES[idx % len(_FALLBACK_MARSHMALLOW_JOKES)]
    return _FALLBACK_OBJECT_JOKES[idx % len(_FALLBACK_OBJECT_JOKES)].format(subject=subject)


def parse_gatekeeper_json(raw_text: str) -> GatekeeperDecision:
    """Parse Gemma JSON output safely, stripping optional think tags and Markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])

    return GatekeeperDecision(
        dispatch=bool(data.get("dispatch", False)),
        reply=str(data.get("reply", "")).strip(),
        request_text=str(data.get("request_text", "")).strip(),
    )
