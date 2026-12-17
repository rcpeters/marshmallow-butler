"""Mr. S More prompts, deterministic chatter/fast-path matchers, and joke helpers."""

from __future__ import annotations

import csv
import json
import random
import re
import threading
from dataclasses import dataclass
from pathlib import Path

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
- Keep every non-empty `reply` natural and concise (1-3 spoken sentences for chat/questions/jokes; ONLY 2-4 words like "Right away!" or "Certainly!" when `dispatch=true`), charming and unmistakably British butler tone ("splendid", "delighted", "at your service"), plain text only (NO asterisks, markdown, quotes, or stage directions).
- If it IS a pick-and-place request—including short phrases like "Mr S More lego", "Mr More marshmallow please", "More marshmallow", "another marshmallow", "put the red lego in the cup", "clean up the block", or "two sugar cubes please"—set dispatch=true, write a 2-4 word confirmation in reply (e.g. "Right away!"), and put a compact target instruction in request_text keeping any requested quantity/count (e.g. "red lego", "8 marshmallows", or "marshmallow"). Phrases asking for "serving(s)", "portion(s)", "helping(s)", or "ration(s)" with no other item named always refer to marshmallows—do NOT ask a clarifying question; set dispatch=true, reply "Right away!", and write "marshmallow" or "<N> marshmallows" in request_text.
- If the speaker explicitly addresses Mr. S More (or any name variation) for greetings, capability/intro questions, conversation, thanks, or a joke without requesting a pick action, set dispatch=false, request_text="", and reply in warm, proper British butler style (2-3 sentences when explaining what you do: mention placing a cup on the table and being delighted to serve marshmallows or pop small toys into it; if they ask for a joke, always tell an actual short pun or joke!).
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

_MARSHMALLOW_ALIAS_RE = re.compile(
    r"\b(?P<alias>servings?|portions?|helpings?|rations?)"
    r"(?:\s+of\s+(?:(?:white|mini|small|little)\s+)*marshmallows?)?\b"
    r"(?!\s+of\b)",
    flags=re.IGNORECASE,
)


def normalize_marshmallow_aliases(text: str) -> str:
    """Rewrite standalone serving/portion/helping/ration aliases into marshmallow(s)."""
    if not text:
        return text

    def _repl(match: re.Match[str]) -> str:
        alias = match.group("alias").lower()
        return "marshmallows" if alias.endswith("s") else "marshmallow"

    return _MARSHMALLOW_ALIAS_RE.sub(_repl, text)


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
    rf"(?P<noun>marshmallows?|(?:servings?|portions?|helpings?|rations?)(?:\s+of\s+(?:(?:white|mini|small|little)\s+)*marshmallows?)?)"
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
    noun_head = noun.split()[0]
    if noun_head not in ("marshmallow", "marshmallows") and norm == noun_head:
        return None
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
    elif noun_head.endswith("s"):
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


_JOKE_REQUEST_RE = re.compile(
    r"\b(?:jokes?|puns?|riddles?)\b|\bsomething\s+funny\b|\bmake\s+me\s+laugh\b"
)
_PICK_ACTION_IN_JOKE_RE = re.compile(
    r"\b(?:put|place|drop|grab|pick\s+up|fetch|move|clean\s+up|tidy\s+up)\b"
    r"|\b(?:in|into)\s+(?:the|my|a|this|that)\s+(?:cup|mug)\b"
)
_CATEGORY_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hot_cocoa", ("hot cocoa", "hot chocolate", "cocoa", "chocolate")),
    ("vibecoding", ("vibe coding", "vibecoding", "programming", "developer", "coding", "code")),
    ("holiday_party", ("holiday party", "holiday", "christmas", "santa", "snowman", "winter", "xmas", "party")),
    ("marshmallow", ("marshmallows", "marshmallow", "sugar cubes", "sugar cube", "smores", "smore", "s mores", "s more")),
    ("robot", ("robots", "robot", "droid", "arm")),
    ("butler", ("butlers", "butler")),
    ("cup", ("teacup", "cups", "cup", "mugs", "mug", "tea")),
)


def _clean_joke_part(text: str) -> str:
    """Strip surrounding whitespace and matched outer quote pairs for cleaner TTS."""
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def infer_joke_category(text: str) -> str | None:
    """Map normalized topic words to a CSV category in `data/kid_jokes.csv`."""
    norm = _normalize_transcript(text)
    if not norm:
        return None
    for category, keywords in _CATEGORY_KEYWORD_RULES:
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", norm):
                return category
    return None


def match_joke_request(transcript: str) -> tuple[bool, str | None]:
    """Match a direct voice joke request addressed to Mr. S More into `(is_joke, category)`."""
    norm = _normalize_transcript(transcript)
    if not norm or not addresses_mr_smore(norm):
        return (False, None)
    body = " ".join(_MR_SMORE_RE.sub(" ", norm).split())
    if not body or not _JOKE_REQUEST_RE.search(body):
        return (False, None)
    if _PICK_ACTION_IN_JOKE_RE.search(body):
        return (False, None)
    return (True, infer_joke_category(body))


_BUTLER_INTRO_REPLY = (
    "At your service! I am Mr. S More, your humble tabletop butler. "
    "Simply pop a cup onto the table, and I shall be most delighted to serve you marshmallows, "
    "or neatly place small toys right into your cup, perhaps with a cheeky joke along the way. "
    "Do ask for a portion when you are ready!"
)
_INTRO_REQUEST_RE = re.compile(
    r"\bwhat\s+(?:do|can|are)\s+you\s+(?:do|able\s+to\s+do|for|good\s+for|capable\s+of)\b"
    r"|\bwhat\s+is\s+your\s+(?:job|purpose|role|function)\b"
    r"|\bwho\s+are\s+you\b"
    r"|\bintroduce\s+yourself\b"
    r"|\btell\s+(?:me|us)\s+about\s+yourself\b"
    r"|\bhow\s+can\s+you\s+help\b"
)


def match_intro_request(transcript: str) -> bool:
    """Match addressed capability/introduction questions (e.g. 'Mr More what do you do?')."""
    norm = _normalize_transcript(transcript)
    if not norm or not addresses_mr_smore(norm):
        return False
    body = " ".join(_MR_SMORE_RE.sub(" ", norm).split())
    if not body or not _INTRO_REQUEST_RE.search(body):
        return False
    if _PICK_ACTION_IN_JOKE_RE.search(body) or _JOKE_REQUEST_RE.search(body):
        return False
    return True


_BUTLER_HOW_TO_REPLY = (
    "Oh, do be a dear and place your cup upon the table, and I shall most "
    "happily serve you marshmallows or play with small toys! Just ask for a portion when ready!"
)

_HOW_TO_REQUEST_RE = re.compile(
    r"\bwhat\s+(?:do|should)\s+i\s+do\b"
    r"|\bwhat\s+am\s+i\s+supposed\s+to\s+do\b"
    r"|\bhow\s+do\s+i\s+(?:use|start|begin|play|work)\b"
    r"|\bhow\s+does\s+(?:this|it)\s+work\b"
    r"|\bwhere\s+do\s+i\s+put\b"
)


def match_how_to_request(transcript: str) -> bool:
    """Match addressed user how-to questions (e.g. 'Mr More what do I do?')."""
    norm = _normalize_transcript(transcript)
    if not norm or not addresses_mr_smore(norm):
        return False
    body = " ".join(_MR_SMORE_RE.sub(" ", norm).split())
    if not body or not _HOW_TO_REQUEST_RE.search(body):
        return False
    if (
        _PICK_ACTION_IN_JOKE_RE.search(body)
        and not re.search(r"\bwhere\s+do\s+i\s+put\b", body)
    ) or _JOKE_REQUEST_RE.search(body):
        return False
    return True


class KidJokeBank:
    """Thread-safe non-repeating joke deck loaded from `data/kid_jokes.csv`."""

    def __init__(
        self,
        csv_path: str | Path = "data/kid_jokes.csv",
        *,
        rng: random.Random | None = None,
    ) -> None:
        self._rng = rng or random.Random()
        self._lock = threading.Lock()
        self._by_category: dict[str, list[str]] = {}
        self._all: list[str] = []
        self._bags: dict[str, list[str]] = {}
        self._last_joke: dict[str, str] = {}
        self._load(csv_path)

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_category))

    def __len__(self) -> int:
        return len(self._all)

    def _resolve_path(self, csv_path: str | Path) -> Path:
        p = Path(csv_path)
        if not p.is_absolute() and not p.is_file():
            repo_rel = Path(__file__).resolve().parents[2] / p
            if repo_rel.is_file():
                return repo_rel
        return p

    def _load(self, csv_path: str | Path) -> None:
        resolved = self._resolve_path(csv_path)
        if not resolved.is_file():
            return
        with resolved.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                setup = _clean_joke_part(str(row.get("setup") or ""))
                punchline = _clean_joke_part(str(row.get("punchline") or ""))
                joke = f"{setup} {punchline}".strip()
                if not joke:
                    continue
                category = str(row.get("category") or "").strip().lower()
                self._all.append(joke)
                if category:
                    self._by_category.setdefault(category, []).append(joke)

    def _draw_from_pool(self, bag_key: str, pool: list[str]) -> str | None:
        if not pool:
            return None
        with self._lock:
            bag = self._bags.get(bag_key)
            if not bag:
                bag = list(pool)
                self._rng.shuffle(bag)
                last = self._last_joke.get(bag_key)
                if len(bag) > 1 and last is not None and bag[-1] == last:
                    bag[0], bag[-1] = bag[-1], bag[0]
                self._bags[bag_key] = bag
            choice = bag.pop()
            self._last_joke[bag_key] = choice
            return choice

    def next_joke(self, category: str | None = None) -> str | None:
        """Return the next non-repeating joke from `category`, or any category if omitted/unknown."""
        cat = category.strip().lower() if category else ""
        if cat and cat in self._by_category:
            return self._draw_from_pool(cat, self._by_category[cat])
        return self._draw_from_pool("__all__", self._all)

    def find_subject_joke(self, subject: str) -> str | None:
        """Return a matching category or whole-word subject joke from CSV, or None."""
        cat = infer_joke_category(subject)
        if cat is not None and cat in self._by_category:
            return self.next_joke(cat)
        norm_subj = _normalize_transcript(subject)
        if len(norm_subj) >= 3:
            pattern = re.compile(rf"\b{re.escape(norm_subj)}\b", flags=re.IGNORECASE)
            matches = [j for j in self._all if pattern.search(j)]
            if matches:
                return self._draw_from_pool(f"subj:{norm_subj}", matches)
        return None
