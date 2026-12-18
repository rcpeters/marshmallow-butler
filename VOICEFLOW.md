# Mr. S More — User Prompts, Triggers & Reply Flow (`VOICEFLOW.md`)

End-to-end reference showing how spoken transcripts, webpage text commands, and CLI lines are filtered, routed between local edge logic (**Fast Path**, `data/kid_jokes.csv`, **Gemma 4 E2B**) and cloud vision (**Gemini 4 Hydrogen**), and turned into spoken replies via **Kokoro TTS** (`bm_george`) and the web monitor's 3-line **Butler Hearing & Speech** log.

---

## 1. End-to-End Routing Flowchart

```mermaid
flowchart TD
    MIC["Room Mic\n(Whisper ASR / audio-analytics-runner)"] --> MUTE{"gatekeeper.is_muted?\n(Speech / Motion / Mic: MUTED)"}
    WEB["Web Monitor Box\n(POST /api/command)\nignore_mute=True"] --> BUSY{"Busy Lock?\n(try_begin_command)"}
    MUTE -- "Yes" --> DROP_MUTE["Ignored (Stay Silent)"]
    MUTE -- "No" --> BUSY
    BUSY -- "Busy" --> CONFLICT["Web: 409 Conflict\nASR: Skip"]
    BUSY -- "Acquired" --> LOG_H["Log HEARD\n(Web 3-line box)"]

    LOG_H --> FAST{"fast_match_transcript()\n< 1 ms Regex + Exact Triggers"}
    FAST -- "Matched marshmallow" --> DISPATCH["dispatch=True\nreply='Right away!'\nrequest_text='put N marshmallow(s)...'"]
    FAST -- "No match" --> PRE{"should_evaluate_transcript()\nName OR Wake/Action/Toy word?"}

    PRE -- "No (Room chatter)" --> SILENT["Ignored (0 ms LLM, Stay Silent)"]
    PRE -- "Yes" --> JOKE{"match_joke_request()\nAddressed Mr. S More\n+ joke keyword, no pick?"}

    JOKE -- "Yes" --> CSV_D["Serve random non-repeating joke\nfrom data/kid_jokes.csv\n(dispatch=False)"] --> SPEAK_OUT
    JOKE -- "No" --> GEMMA["Local Gemma 4 E2B\n(llamacpp-models-runner :9999)\nJSON: d, r, q"]

    GEMMA --> GUARD{"dispatch=False AND\n!addresses_mr_smore(text)?"}
    GUARD -- "Yes (Unaddressed chatter)" --> SILENT
    GUARD -- "No, dispatch=False\n(Addressed Q&A / Chat)" --> SPEAK_OUT
    GUARD -- "No, dispatch=True" --> DISPATCH

    DISPATCH --> ORCH["DrinkAssistantOrchestrator.handle_request()"]
    ORCH --> PAR1["Speak ack ('Right away!') + CSV Item Joke\nCONCURRENTLY with Gemini plan_task()"]
    PAR1 --> GEMINI["Cloud Gemini 4 Hydrogen\n(plan_task + measure_cup / measure_bowl)"]
    GEMINI --> IK["Local IK, Cup/Bowl Fences & Execution"]
    IK --> WRAP["Speak fixed completion or error reply"] --> SPEAK_OUT

    SPEAK_OUT{"speaker_muted?\n(Speaker: MUTED)"}
    SPEAK_OUT -- "No" --> TTS["Log SAYS + Kokoro TTS (:9100/speak) -> USB Speaker"]
    SPEAK_OUT -- "Yes" --> LOG_ONLY["Log SAYS to Web 3-line box only (No audio)"]
```

---

## 2. Input Sources, Muting & Concurrency Rules

| Input Source | Entry Function / Endpoint | Uses Gatekeeper (`Fast Path` + `CSV Jokes` + `Gemma`)? | Honors `Mic: MUTED`? | Busy Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Live Microphone** (`--mode voice`) | `WhisperASRClient` -> `handle_voice_transcript()` ([src/main.py](src/main.py)) | Yes | Yes (`gatekeeper.is_muted`) | Skips transcript if `try_begin_command()` is busy |
| **Web Command Box** (`POST /api/command`) | `WebMonitorServer.submit_command()` -> `handle_voice_transcript(..., ignore_mute=True)` ([src/web_monitor.py](src/web_monitor.py), [src/main.py](src/main.py)) | Yes (verbatim voice pipeline) | No (`ignore_mute=True` lets text work while room mic is muted) | Disables UI buttons + returns HTTP `409 Conflict` |
| **Voice Stdin** (`--mode voice --stdin`) | `run_voice_loop(..., use_stdin=True)` | Yes | Yes | Waits for active web command before running |
| **Text CLI** (`--mode cli`) | `run_cli()` -> `orchestrator.handle_request()` | No (sends line directly to Gemini planner) | N/A | Prints `[BUSY]` notice if a web command is active |

### Mute & Lock Details
- **`Mic: MUTED` ([src/voice/gatekeeper.py](src/voice/gatekeeper.py)):** Calls `set_manual_muted(True)`, which keeps `gatekeeper.is_muted` set permanently across TTS/motion `suppress_listening()` cycles until unmuted (`POST /api/mic`). Room microphone audio is ignored while webpage commands (`ignore_mute=True`) continue working.
- **`Speaker: MUTED` ([src/voice/gatekeeper.py](src/voice/gatekeeper.py)):** Calls `set_speaker_muted(True)`. Inside `VoiceGatekeeper.speak()`, `self.on_speak(message)` still fires first so every spoken line appears in the webpage's 3-line **Butler Hearing & Speech** box, then Kokoro TTS HTTP synthesis and `aplay` are skipped.
- **Re-Entrant `suppress_listening()`:** Whenever Mr. S More speaks over TTS or moves servos, `suppress_listening()` increments `_mute_depth` so Whisper does not hear the butler's own voice or servo hum (`mute_padding_s: 0.25` after audio finishes).

---

## 3. Trigger Rules (What Wakes Mr. S More Up)

Before regex matching, `_normalize_transcript()` ([src/voice/prompts.py](src/voice/prompts.py)) converts text to lowercase and replaces all punctuation (periods, apostrophes, hyphens, commas) with single spaces—so `"Mr. S'more"`, `"Mr. S. More"`, and `"Mr S More"` all normalize to `"mr s more"`.

### 3.1 Name Variations (`addresses_mr_smore` / `_MR_SMORE_RE`)
Chat, greetings, Q&A, and direct joke requests **must** match `_MR_SMORE_RE` ([src/voice/prompts.py](src/voice/prompts.py)):

- **Title + optional `S` + `More`/`Moore`:** `Mr. S More`, `Mr. S. More`, `Mr. S'more`, `Mr. S Mores`, `Mr. S'mores`, `Mr. S. Moore`, `Mr. S Moores`, `Mr. More`, `Mr. Moore`, `Mr. Mores`, `Mr. Moores`, `Mr. Mor`, plus `Mister ...` equivalents (`Mister S More`, `Mister Moore`, `Mister More`).
- **Title + `Smore(s)`:** `Mr. Smore`, `Mr. Smores`, `Mister Smore`, `Mister Smores`.
- **Standalone `S More(s)` / `Smore(s)`:** `S'more`, `S'mores`, `S More`, `S Mores`, `Smore`, `Smores`.

### 3.2 Pre-Filter Keywords (`should_evaluate_transcript`)
If a transcript does **not** address Mr. S More, it is dropped immediately with `0 ms` LLM cost unless it passes `fast_match_transcript()` or contains at least one token from:
- **Wake keywords (`_WAKE_KEYWORDS`):** `marshmallow`, `sugar cube`, `candy`, `candies`, `treat`
- **Action words (`_ACTION_WORDS`):** `put`, `pick`, `grab`, `drop`, `place`, `move`, `clean`, `tidy`, `fetch`, `get`, `give`, `pass`
- **Toy/object words (`_TOY_WORDS`):** `lego`, `block`, `eraser`, `die`, `dice`, `coin`, `toy`, `cube`, `cap`, `pen`

### 3.3 Zero-Latency Marshmallow Fast Path (`fast_match_transcript`)
Runs **before** Gemma so crisp marshmallow requests dispatch with zero local LLM latency:
- **Safety blocklist (`_FAST_MATCH_BLOCK_WORDS`):** Immediately returns `None` (deferring to CSV Jokes or Gemma) if the transcript contains conversational/negation/question words such as `joke`, `jokes`, `pun`, `story`, `tell`, `say`, `how`, `what`, `why`, `who`, `where`, `when`, `no`, `not`, `dont`, `don`, `stop`, `never`, `without`, `hate`, `dislike`, `like`, `love`, `favorite`, `think`, `about`, `mean`, etc. *(Allows polite `"would/could/can you ..."` openings while still blocking question words in the body.)*
- **Counted & quantifier regex (`_MARSHMALLOW_FAST_RE`):** Matches optional greeting (`hey/hi/hello/ok/okay`) + optional Mr. S More prefix + optional politeness (`please/kindly/can|could|would you/i want|would like`) + optional verb (`put/place/drop/give/get/fetch/grab/add/serve/pass/bring [me]`) + quantity (`1..20`, `one/a/an/another/single`, `two/to/too/couple`, `three/free`, `four/for`, `five/bye`, `all/every/lots/bunch/few/some/more`) + optional modifiers (`white/mini/small/little`) + `marshmallow(s)` or marshmallow alias (`serving(s)`, `portion(s)`, `helping(s)`, `ration(s)`, optionally `of marshmallow(s)`, excluding bare single-word ambient fragments) + optional `from the bowl/mat/table` + optional `in/into the/my cup/mug`.
- **Output:** Normalized `GatekeeperDecision(dispatch=True, reply="Right away!", request_text="put <qty> marshmallow(s) [from the ...] in the cup")`.

### 3.4 Direct CSV Joke Matcher (`match_joke_request`)
When a transcript is addressed to Mr. S More (`addresses_mr_smore`), contains a joke keyword (`joke(s)`, `pun(s)`, `riddle(s)`, `something funny`, `make me laugh`), and has **no** pick verb/cup drop phrase (`_PICK_ACTION_IN_JOKE_RE`):
- **Topic routing (`infer_joke_category`):** Maps normalized keywords to categories in [data/kid_jokes.csv](data/kid_jokes.csv):
  - `hot_cocoa` (`hot cocoa`, `hot chocolate`, `cocoa`, `chocolate`)
  - `vibecoding` (`vibe coding`, `vibecoding`, `programming`, `developer`, `coding`, `code`)
  - `holiday_party` (`holiday party`, `holiday`, `christmas`, `santa`, `snowman`, `winter`, `xmas`, `party`)
  - `marshmallow` (`marshmallows`, `marshmallow`, `sugar cubes`, `sugar cube`, `smores`, `smore`)
  - `robot` (`robots`, `robot`, `droid`, `arm`)
  - `butler` (`butlers`, `butler`)
  - `cup` (`teacup`, `cups`, `cup`, `mugs`, `mug`, `tea`)
- **Non-repeating shuffle bag (`KidJokeBank`):** Draws jokes without repeats until the category bag empties, bypassing Gemma completely.

### 3.5 Capability, Intro & How-To Questions (`match_intro_request`, `match_how_to_request`)
- **Capability & intro (`match_intro_request`)**: When addressed to Mr. S More without a pick verb or joke keyword (e.g. `"Mr More, what do you do?"`, `"Mr. S More, who are you?"`), `match_intro_request()` intercepts locally and returns `_BUTLER_INTRO_REPLY` (explaining in full British butler style that placing a cup on the table lets him serve marshmallows or neatly place small toys inside).
- **User how-to (`match_how_to_request`)**: When asked what the user should do or how to start without a pick/joke intent (e.g. `"Mr More what do I do?"`, `"Mr. S More, where do I put my cup?"`), `match_how_to_request()` intercepts locally and returns `_BUTLER_HOW_TO_REPLY` (`"Oh, do be a dear and place your cup upon the table, and I shall most happily serve you marshmallows or play with small toys! Just ask for a portion when ready!"`).

---

## 4. Local Gemma 4 E2B vs. Cloud Gemini 4 Hydrogen

1. **Local Gemma 4 E2B (`evaluate_transcript`, `_GEMMA_SYSTEM_PROMPT`):**
   - Receives transcripts that passed `should_evaluate_transcript()` and were not caught by Fast Path or CSV Jokes (for example: `"Put the red lego in the cup"`, `"Three sugar cubes please"`, `"Mr. S More, why is the sky blue?"`).
   - Returns compact JSON: `{"d": boolean, "r": string, "q": string}` (also accepts legacy `dispatch`/`reply`/`request_text` keys). When `d=true` omits `"r"`, `parse_gatekeeper_json()` defaults `reply` to `"Right away!"`; unaddressed chatter returns just `{"d":false}`.
   - Startup `warmup_llm()` pre-fills `_GEMMA_SYSTEM_PROMPT` into `llamacpp-models-runner`'s single KV-cached slot (`LLAMA_ARG_N_PARALLEL=1`, `LLAMA_ARG_CTX_SIZE=4096`) to eliminate cold system-prompt prefill latency on live voice turns.
   - **Code-enforced anti-chatter guard ([src/voice/gatekeeper.py](src/voice/gatekeeper.py)):** Even if Gemma emits a chat reply with `dispatch=false`, it is silently discarded unless `addresses_mr_smore(text)` is `True`.
2. **Cloud Gemini 4 Hydrogen (`GeminiHydrogenBrain`):**
   - Called **only on dispatch** (`plan_task`), on uncached/moved/swapped cup & bowl side views (`measure_cup`, `measure_bowl`), and on optional drop verification (`verify_drop`, off by default via `brain.verify_drops: false`).
   - For infeasible plans (`plan.feasible=False` or empty `plan.actions`), Gemini's own `plan.spoken_reply` is spoken **only** for missing cups or non-marshmallow objects—marshmallow requests use Mr. S More's tailored butler lines below.

---

## 5. Complete Bot Reply Reference

| Phase / Trigger | Spoken & Logged Reply (`SAYS`) | Where Defined |
| :--- | :--- | :--- |
| **Voice loop ready** | `"At your service. Mr. S More here, ready to help."` | `run_voice_loop` ([src/main.py](src/main.py)) |
| **Startup lens cover detected** | `"Pardon me, it looks like the {overhead\|wrist} camera lens cover(s) is/are still on. Please remove it so I can see."` | `check_startup_lens_covers` ([src/main.py](src/main.py)) |
| **Startup lens covers removed** | `"Thank you, all camera lenses are clear."` | `check_startup_lens_covers` ([src/main.py](src/main.py)) |
| **Per-pick lens cover detected** | `"Pardon me, it looks like the {overhead\|wrist} camera lens cover is still on. Please remove it and ask me again."` | `_assert_frame_uncovered` ([src/main.py](src/main.py)) |
| **Overhead capture / plan error** | `"Beg pardon, I had trouble checking the tabletop camera just now."` | `_handle_request_flow` ([src/main.py](src/main.py)) |
| **Pick dispatch ack (voice)** | `"Right away!"` (fast path) or Gemma's 2–4 word `reply` (`"Certainly!"`) — spoken concurrently while `plan_task` runs | `fast_match_transcript` ([src/voice/prompts.py](src/voice/prompts.py)), `VoiceGatekeeper` |
| **Addressed intro / capability question** | `"At your service! I am Mr. S More, your humble tabletop butler. Simply pop a cup onto the table, and I shall be most delighted to serve you marshmallows, or neatly place small toys right into your cup, perhaps with a cheeky joke along the way. Do ask for a portion when you are ready!"` | `_BUTLER_INTRO_REPLY` / `match_intro_request` ([src/voice/prompts.py](src/voice/prompts.py)) |
| **Addressed user how-to question** | `"Oh, do be a dear and place your cup upon the table, and I shall most happily serve you marshmallows or play with small toys! Just ask for a portion when ready!"` | `_BUTLER_HOW_TO_REPLY` / `match_how_to_request` ([src/voice/prompts.py](src/voice/prompts.py)) |
| **Concurrent item joke (voice)** | Instant subject-matched or marshmallow pun from `data/kid_jokes.csv` (or fallback pun), queued right after ack while `plan_task` runs | `generate_item_joke` ([src/voice/gatekeeper.py](src/voice/gatekeeper.py)), `_handle_request_flow` |
| **`> 5` marshmallows requested** | `"Sorry, the maximum is 5 marshmallows. I'm fetching five for you now."` | `_MAX_MARSHMALLOWS_REPLY` ([src/main.py](src/main.py)) |
| **3 consecutive misses or shortfall replan** | `"Oh dear, please let me try again."` | `_RETRY_PLAN_REPLY` ([src/main.py](src/main.py)) |
| **Out-of-reach marshmallow (`REACH` block)** | `"I do beg your pardon, but the marshmallows appear to be just beyond my reach. Might I trouble you to place them a little closer, and well clear of the cups?"` | `_MARSHMALLOW_OUT_OF_REACH_REPLY` ([src/main.py](src/main.py)) |
| **Missing / `FENCE`-blocked marshmallows** | `"Oh my, I can't serve any marshmallows right now. Please be a dear and add some to the bowl or place a few on the mat away from any cups or bowls."` | `_NO_VALID_MARSHMALLOW_PICK_REPLY` ([src/main.py](src/main.py)) |
| **Cup out of safe IK reach** | `"The cup looks slightly out of reach at that angle and height. Could you slide the cup a touch into range?"` | `_execute_plan` ([src/main.py](src/main.py)) |
| **Cup missing / non-marshmallow infeasible** | Gemini `plan.spoken_reply` (fallback: `"Beg pardon, I cannot see both that item and a cup on the mat right now."`) | `_handle_request_flow` ([src/main.py](src/main.py)) |
| **Item wider than open gripper** | `"That item looks about {W} millimeters wide, which is wider than my {MAX} millimeter open gripper!"` | `_execute_plan` ([src/main.py](src/main.py)) |
| **Non-marshmallow bowl/cup fence block** | Bowl wall: `"That treat is tucked right against the inside wall of the bowl. Could you nudge the bowl or leave one near the center?"` <br> Cup fence: `"That treat is tucked right against the cup safety fence. Could you nudge it a couple centimeters away from the cup?"` | `_execute_plan` ([src/main.py](src/main.py)) |
| **Post-cup-measure fence block** | `"Sorry, once I measured the cup, that {item_type} path was blocked by the cup safety fence."` *(or `too close to the cup safety fence`)* | `_execute_action_with_wrist` ([src/main.py](src/main.py)) |
| **Failed grip / lost sight on retry** | `"Sorry, I couldn't get a clean grip on that {item_type}."` / `new_plan.spoken_reply` or `"I lost sight of the {item_type} after retrying — could you place it back in view?"` | `_execute_action_with_wrist`, `_execute_plan` ([src/main.py](src/main.py)) |
| **Verification failed (`verify_drops: true`)** | Gemini `verify.spoken_reply` (fallback: `"Sorry, I had trouble dropping that into the cup."`) | `_handle_request_flow` ([src/main.py](src/main.py)) |
| **Completed request (all drops done)** | `"Will there be anything else, sir or madam?"` | `_COMPLETION_REPLY` ([src/main.py](src/main.py)) |

---

## 6. Example User Inputs Walkthrough

| User Input (Mic or Web Command Box) | Path Taken | Models Called | Butler Action & Reply |
| :--- | :--- | :--- | :--- |
| `"So I went to the store yesterday"` | `should_evaluate_transcript` -> `False` | None | Ignored silently |
| `"Tell me a joke"` | `should_evaluate_transcript` -> Gemma -> post-guard `False` (no `"Mr. S More"`) | Gemma only (reply discarded) | Ignored silently |
| `"Mr. S'mores, tell me a marshmallow joke"` | `match_joke_request` (`marshmallow`) | None | Speaks & logs a `marshmallow` joke from `data/kid_jokes.csv` |
| `"2 marshmallows"` | `fast_match_transcript` -> `put 2 marshmallows in the cup` | Gemini (`plan_task`) | Speaks `"Right away!"` + CSV marshmallow joke while planning, drops 2, finishes with `"Will there be anything else, sir or madam?"` |
| `"mr more 2 servings"` | `fast_match_transcript` -> `put 2 marshmallows in the cup` (`serving`/`portion`/`helping`/`ration` aliases) | Gemini (`plan_task`) | Speaks `"Right away!"` + CSV marshmallow joke while planning, drops 2, finishes with `"Will there be anything else, sir or madam?"` |
| `"Seven marshmallows please"` | `fast_match_transcript` -> capped at 5 | Gemini (`plan_task`) | Speaks `"Right away!"` + `"Sorry, the maximum is 5 marshmallows. I'm fetching five for you now."` + joke, drops up to 5 |
| `"Put the red lego in the cup"` | Gemma (`dispatch=True`, `request_text="red lego"`) | Gemma + Gemini (`plan_task`) | Speaks ack + fallback/CSV lego joke, picks Lego (+3 mm `+R`, no wrist centering/pocket abort), finishes with `"Will there be anything else, sir or madam?"` |
| `"I don't like marshmallows"` | Blocked from fast path (`dont`, `like`) -> Gemma (`dispatch=False`) -> discarded (no `"Mr. S More"`) | Gemma only | Ignored silently (does **not** falsely pick a marshmallow) |
| `"Mr. S More, what is hot cocoa?"` | Gemma (`dispatch=False`, `addresses_mr_smore=True`) | Gemma only | Speaks & logs Gemma's British butler answer |
| `"Mr More, what do you do?"` | `match_intro_request` -> `_BUTLER_INTRO_REPLY` | None | Speaks & logs the British butler cup + marshmallow + small-toy explanation |
| `"Mr More what do I do?"` | `match_how_to_request` -> `_BUTLER_HOW_TO_REPLY` | None | Speaks & logs the British butler invitation to place a cup on the table |
| `"1 marshmallow"` *(bowl/mat target past reach)* | `fast_match_transcript` -> `plan_task` -> IK `REACH` reject (+ alternate checks) | Gemini (`plan_task` + up to 2 alternates) | Speaks `_MARSHMALLOW_OUT_OF_REACH_REPLY`: `"I do beg your pardon, but the marshmallows appear to be just beyond my reach..."` |
| `"1 marshmallow"` *(lens cap on)* | `fast_match_transcript` -> `_assert_frame_uncovered` | None (aborted before Gemini) | Speaks `"Pardon me, it looks like the overhead camera lens cover is still on. Please remove it and ask me again."` |
