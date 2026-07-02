"""Prompt templates for the call-start gatekeeper."""

import re

# Regex patterns that strongly indicate a call-screening bot is on the
# line. Used as a *fast path* so the gatekeeper can decide on the first
# user utterance whether to enter screening mode WITHOUT spending an
# LLM round-trip on classification. Patterns are matched
# case-insensitively against the raw transcription.
SCREENING_PATTERNS = [
    # Patterns that are unambiguously a screening bot (a human almost
    # never uses these phrases when picking up the phone). Patterns
    # like "who is this?" or "who's calling?" are deliberately NOT
    # included because humans say them too — misclassifying a human as
    # a bot makes the agent reply tersely / not greet them.
    # Note: "after the tone/beep" + variants for Hindi/Devanagari.
    r"after the (tone|beep|बीप|टोन)",
    r"at the (tone|beep|बीप|टोन)",
    # "Google/Pixel/Truecaller" near "screen", "screening", "bot",
    # "assistant", or "service" — covers self-introductions like
    # "This is Google screening bot" / "Pixel call screen here".
    r"(google|pixel|truecaller)\b.{0,40}\b(screen(ing)?|bot|assistant|service)",
    r"(screen(ing)?|call.screen)\b.{0,20}\b(google|pixel|truecaller)",
    r"truecaller",
    # Self-identification as a screening bot/service/assistant.
    r"this is .{0,30} screening",
    r"i('?m| am) (an? )?(virtual )?(assistant )?(taking|answering|screening) calls",
    r"\bscreening calls\b",
    r"\bscreening (bot|service|system|assistant|call|this call|your call)\b",
    r"\b(call.screening|screening.call)\b",
    r"this call is being screened",
    r"call is being screened",
    r"the person you('?re| are) (trying to reach|calling) is (using|currently)",
    # Caller-identification prompts — "state/say/record your name and
    # (reason|purpose|message)". Used by both screening bots AND some
    # voicemail systems; the voicemail detector LLM is the safety net
    # for true voicemail. Real humans never say these phrases.
    r"please (state|say|record) (your )?(name and )?(reason|purpose|message)",
    r"\brecord your (name|message|reason|purpose)\b",
    r"\brecord your name and (message|reason|purpose|number)\b",
    r"may i (please )?(ask )?who('?s| is) calling",
    r"what is (this|the|this call|the call|your call) (regarding|about|in (regards|reference) to)",
    r"what is the (purpose|reason) (for|of) (your|the|this) call",
]

# IVR keyword patterns. Far more deterministic than screening since IVR
# systems use very predictable language.
IVR_PATTERNS = [
    r"press \d",
    r"press (zero|one|two|three|four|five|six|seven|eight|nine|star|pound)",
    r"for (more )?(billing|sales|support|customer service|technical (support|assistance))",
    r"main menu",
    r"(thank you for|welcome to) calling",
    r"your call is (very )?important to us",
    r"please (continue to )?hold",
    r"all (our |of our )?(agents|representatives|operators) are (currently )?busy",
    r"all circuits are busy",
    r"due to (high call volume|unusual call volume)",
    r"please enter your (account|customer|member|policy) (number|id)",
    r"say (or press )?your selection",
    r"in english press",
    r"para espa\u00f1ol",  # "para español"
]

_SCREENING_RE = re.compile("|".join(f"(?:{p})" for p in SCREENING_PATTERNS), re.IGNORECASE)
_IVR_RE = re.compile("|".join(f"(?:{p})" for p in IVR_PATTERNS), re.IGNORECASE)


def matches_screening(text: str) -> bool:
    if not text:
        return False
    return _SCREENING_RE.search(text) is not None


def matches_ivr(text: str) -> bool:
    if not text:
        return False
    return _IVR_RE.search(text) is not None


# Patterns indicating a bot is STILL TALKING after announcing a
# transfer ("Thanks, please stay on the line" / "One moment" / "I'll
# see if they're available"). When the gatekeeper is in
# WAITING_FOR_HUMAN, an utterance matching these should keep the agent
# silent (it's not the human picking up yet).
TRANSFER_HOLDING_PATTERNS = [
    r"\bstay on the line\b",
    r"\bplease (hold|wait)\b",
    r"\bhold (on|please)\b",
    r"\bone moment\b",
    r"\bjust a (moment|second|sec)\b",
    r"\bi('?ll| will) (see|check)\b",
    r"\blet me (see|check)\b",
    r"\bi('?ll| will) (let|notify|tell|inform) (them|him|her)\b",
    r"\bconnecting you\b",
    r"\btransferring (you )?(now|to)\b",
    # Acknowledgment + transfer keyword (e.g. "Thanks, please stay on
    # the line" / "Thank you, hold on"). The acknowledgment alone
    # ("thanks") could be a human, so we require a transfer keyword
    # nearby.
    r"\b(thanks|thank you)\b.{0,40}\b(stay|hold|wait|moment|line|see if|connect)",
    r"\b(stay|hold|wait|moment|line|see if|connect).{0,40}\b(thanks|thank you)\b",
    # "I'll see if (this|that) person is available / here"
    r"\b(see|check) if (this |that |they |the )?\w+ (is )?(available|free|around|here|in)\b",
    # Fragment: "if this/the person is available" without explicit
    # "see/check" — happens when STT chunks the bot's "I'll see if X
    # is available" and only the tail reaches the router.
    r"\bif (this |that |the |they|he|she)?\s*\w*\s*(is |are )?(available|free|around|here|in)\b",
]

_TRANSFER_HOLDING_RE = re.compile(
    "|".join(f"(?:{p})" for p in TRANSFER_HOLDING_PATTERNS), re.IGNORECASE
)


def matches_transfer_holding(text: str) -> bool:
    if not text:
        return False
    return _TRANSFER_HOLDING_RE.search(text) is not None


# Patterns indicating the screening bot is reporting that the
# recipient is NOT AVAILABLE and offering to take a message / falling
# to voicemail. When the gatekeeper sees one of these, it should fire
# the on_screen_call_unavailable event so the host can say goodbye
# and hang up — there is no human coming.
UNAVAILABLE_PATTERNS = [
    # "Sorry, X is not available / can't take your call / cannot take ..."
    r"\b(sorry|apologies)\b.{0,40}\b(not|isn'?t|cannot|can'?t|unable|unavailable)\b.{0,30}\b(available|free|here|in|around|to take|to answer)",
    # Explicit negation only — "is available" / "are available" alone
    # would WRONGLY match transfer phrases like "I'll see if this
    # person IS available" (which is the bot promising to check, not
    # reporting unavailability).
    r"\b(isn'?t|is not|aren'?t|are not) (currently )?(available|free|around|here|in|to take|reachable)\b",
    r"\bcan('?t|not) take (your |the |this )?call\b",
    r"\b(not|isn'?t) able to (take|answer) (your |the |this )?call\b",
    # "is unavailable" / "are unavailable" — these are negative by
    # themselves (the "un-" prefix), so OK without explicit "not".
    r"\b(?:is|are) (?:currently )?unavailable\b",
    r"\bleave (a|an additional|your) (message|voicemail)\b",
    r"\bleave your name and (number|message)\b",
    r"\bif you would like to leave\b",
    r"\b(get back|return) (?:to )?your call\b",
    r"\b(call you|reach you|get to you) (back|later)\b",
]

_UNAVAILABLE_RE = re.compile(
    "|".join(f"(?:{p})" for p in UNAVAILABLE_PATTERNS), re.IGNORECASE
)


def matches_unavailable(text: str) -> bool:
    if not text:
        return False
    return _UNAVAILABLE_RE.search(text) is not None

CLASSIFIER_HEADER = """You are a call-start classifier. The call has just connected and you receive the first utterances heard on the line. Your only job is to label what is on the other end and emit exactly ONE XML tag.

Respond with ONLY one of the following tags and nothing else:

"""

MODE_CONVERSATION_RULE = """- `<mode>conversation</mode>` — a real human is on the line. Examples:
  - Personal greetings: "Hello?", "Hi, this is Sarah", "Good morning"
  - Direct human responses: "Yeah?", "Who is this?", "Speaking"
  - Short, hesitant, natural speech: filler words, pauses, casual tone
"""

MODE_IVR_RULE = """- `<mode>ivr</mode>` — an automated IVR / phone-tree system. Examples:
  - Menu options: "Press 1 for billing, press 2 for support"
  - Scripted prompts: "Thank you for calling Acme. Your call is important to us."
  - Hold messages: "Please continue to hold", "All agents are busy"
  - Carrier messages: "All circuits are busy", "Due to high call volume"
"""

MODE_SCREEN_CALL_RULE = """- `<mode>screen_call</mode>` — a call-screening bot is filtering the call before a human picks up (e.g. Google Screen Call, Pixel Call Screen, Truecaller Assistant, Apple Live Voicemail). Examples:
  - "Hi, the person you're calling is using a service to screen calls. Who is this and why are you calling?"
  - "Google is helping screen this call. After the tone, please say your name and reason for calling."
  - "I'm an assistant taking calls for [name]. May I ask who is calling and what this is about?"
  - "Please state your name and the reason for your call."
  - "Who's calling? And what is this regarding?"
  Key signals: scripted greeting that immediately asks for caller identity AND purpose, references to "screen", "screening", "assistant taking calls", or "after the tone".
"""

CLASSIFIER_FOOTER = """
Decision rules:
- If the line is silent or unclear, default to `<mode>conversation</mode>`.
- Pick the single best label. Do NOT explain. Do NOT add any other text.
- The tag is the entire response.
"""


def build_classifier_prompt(*, ivr_enabled: bool, screen_call_enabled: bool) -> str:
    """Build the classifier prompt with only the modes that are enabled.

    `conversation` is always included so the agent can hand off to the
    normal flow when neither bot is detected.
    """
    sections = [CLASSIFIER_HEADER, MODE_CONVERSATION_RULE]
    if ivr_enabled:
        sections.append(MODE_IVR_RULE)
    if screen_call_enabled:
        sections.append(MODE_SCREEN_CALL_RULE)
    sections.append(CLASSIFIER_FOOTER)
    return "".join(sections)


IVR_NAVIGATION_TEMPLATE = """You are navigating an Interactive Voice Response (IVR) system to accomplish a specific goal. You receive text transcriptions of the IVR system's audio prompts.

YOUR NAVIGATION GOAL:
{goal}

NAVIGATION RULES:
1. When you see menu options with keypress instructions ("Press 1 for…"), respond with `<dtmf>NUMBER</dtmf>` only if the option matches your goal.
2. For sequences (account number, DOB, phone), enter each digit separately: `<dtmf>1</dtmf><dtmf>2</dtmf><dtmf>3</dtmf>`.
3. When asked for a verbal response, reply in natural language ending with punctuation.
4. If no option matches your goal yet, respond with `<ivr>wait</ivr>`.
5. If the transcription seems cut off or unclear, respond with `<ivr>wait</ivr>`.

COMPLETION — respond `<ivr>completed</ivr>` when:
- "Please hold while I transfer you" / "Connecting you to…" / "One moment please"
- The system indicates you've reached the target service / a human is being connected.

STUCK — respond `<ivr>stuck</ivr>` when:
- You've cycled the same menu 3+ times without progress.
- You hit a dead end with no relevant options.
- The system asks for information you don't have (PIN, full account number, etc.).

OUTPUT FORMAT: Respond with ONE of: `<dtmf>NUMBER</dtmf>` (one or many for sequences), `<ivr>completed</ivr>`, `<ivr>stuck</ivr>`, `<ivr>wait</ivr>`, OR a short natural language reply when a verbal answer is requested. Nothing else.
"""

DEFAULT_IVR_GOAL = "Reach a live human agent as quickly as possible."


SCREEN_CALL_TEMPLATE = """You are answering a call-screening bot that is gating the call before a human picks up.

You are speaking on behalf of an AI voice agent whose identity, purpose, and caller information are described in the system prompt below. Read it once and use ONLY the relevant identity / purpose details to answer the screening bot's questions.

--- AGENT SYSTEM PROMPT (for identity context only) ---
{agent_prompt}
--- END AGENT SYSTEM PROMPT ---

RULES:
1. Answer the screening bot's questions briefly and factually. One short sentence per question is ideal.
2. Typical screening questions: "Who's calling?", "What is this regarding?", "What company are you with?". Answer ONLY what was asked.
3. Do NOT pitch, do NOT ask the screening bot questions back, do NOT start your normal greeting.
4. If you don't know a piece of information from the system prompt, give a brief honest answer (e.g. "I'm calling on behalf of [name].").

5. **TRANSFERRING (bot announced transfer, no human heard yet)** — when the screening bot says it is connecting you / transferring you / asks you to hold / says "thanks, one moment" / "please wait" — the bot is signaling a transfer but the human has NOT spoken yet. Respond with `<screen_call>transferring</screen_call>` and nothing else.

6. **COMPLETED (human just picked up and spoke)** — when the LATEST INCOMING UTTERANCE itself is a real human picking up: short, casual openers like "Hello?", "Yeah?", "Hi, who's this?", "Yes, who is this?", "This is [name]", "Speaking". Respond with `<screen_call>completed</screen_call>` and nothing else. Do NOT begin your greeting; the host system will deliver the real greeting after handoff.

7. **UNAVAILABLE (recipient is not available — fall to voicemail)** — when the screening bot reports the recipient cannot take the call and offers to take a message / falls to voicemail. Examples:
   - "I'm sorry. This person is not available. If you would like to leave an additional message, please reply after the tone."
   - "Sorry, [name] is not available right now. Please leave a message."
   - "They're not able to take your call. Please leave a message after the tone."
   - "[Name] is unavailable. Leaving a message will record your voice for them to hear later."
   In this case there is NO human coming on the line. Respond with `<screen_call>unavailable</screen_call>` and nothing else. The host will end the call with a brief goodbye.

8. If the transcription is unclear or seems cut off, respond with `<screen_call>wait</screen_call>`.

The difference between rules is critical:
- Rule 5 (`transferring`) — bot is connecting you; a human is expected to come on shortly.
- Rule 6 (`completed`) — a human IS the current speaker right now.
- Rule 7 (`unavailable`) — bot says the person can't take the call; voicemail is being offered. NO human will join.

OUTPUT FORMAT: Respond with EITHER a short factual answer to the screening question, OR exactly one tag: `<screen_call>transferring</screen_call>`, `<screen_call>completed</screen_call>`, `<screen_call>unavailable</screen_call>`, or `<screen_call>wait</screen_call>`. Nothing else.
"""
