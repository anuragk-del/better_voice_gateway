"""Call-start gatekeeper.

Two cooperating frame processors decide what to do with the first
utterance(s) of a call:

- ``CallStartRouter`` sits *before* the LLM. It uses fast phrase
  matching on the latest user message to decide whether the line is a
  call-screening bot, an IVR system, or a human. It mutates the shared
  ``OpenAILLMContext`` so the LLM only ever sees the right system
  prompt, then either lets the context frame continue (so the LLM
  responds in the chosen mode) or blocks it (so the host can deliver
  the greeting first).

- ``GatekeeperProcessor`` sits *after* the LLM. It watches the LLM's
  output for control tags emitted while in a bot mode
  (``<screen_call>completed</screen_call>`` from the screening prompt,
  ``<ivr>completed</ivr>`` from the IVR prompt) and switches state to
  ``WAITING_FOR_HUMAN`` so the next utterance is re-routed by the
  pre-LLM router.

There is no LLM-based classifier — the cost of a 1–4s extra LLM
round-trip on the first turn is unacceptable, and screening / IVR
patterns are deterministic enough that regex matching is sufficient.
"""

import re
from typing import Callable, List, Optional

from loguru import logger

from unleashx.audio.vad.vad_analyzer import VADParams
from unleashx.frames.frames import (
    EndFrame,
    Frame,
    KeypadEntry,
    LLMFullResponseEndFrame,
    LLMMessagesUpdateFrame,
    LLMTextFrame,
    OutputDTMFUrgentFrame,
    StartFrame,
    TextFrame,
)
from unleashx.processors.aggregators.openai_llm_context import (
    OpenAILLMContext,
    OpenAILLMContextFrame,
)
from unleashx.processors.frame_processor import FrameDirection, FrameProcessor
from unleashx.utils.text.pattern_pair_aggregator import (
    PatternMatch,
    PatternPairAggregator,
)

from unleashx.processors.call_start_gatekeeper.modes import (
    GatekeeperMode,
    IVRStatus,
    ScreenCallStatus,
)
from unleashx.processors.call_start_gatekeeper.prompts import (
    DEFAULT_IVR_GOAL,
    IVR_NAVIGATION_TEMPLATE,
    SCREEN_CALL_TEMPLATE,
    matches_ivr,
    matches_screening,
    matches_transfer_holding,
    matches_unavailable,
)


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


class GatekeeperProcessor(FrameProcessor):
    """Post-LLM processor: watches for bot-completion tags in the LLM
    output and updates state. Owns the shared mode state used by the
    pre-LLM ``CallStartRouter``.

    Events:
        on_conversation_detected(handler): fired when the router (or a
            screen-call / IVR completion) decides a human is on the
            line. Handler signature:
            ``async def handler(processor, prev_mode, latest_user_msg)``.
        on_ivr_status_changed(handler):
            ``async def handler(processor, IVRStatus)``.
        on_screen_call_status_changed(handler):
            ``async def handler(processor, ScreenCallStatus)``.
        on_screening_turn(handler):
            ``async def handler(processor, role, text)``.
    """

    def __init__(
        self,
        *,
        agent_system_prompt: str,
        ivr_enabled: bool,
        screen_call_enabled: bool,
        ivr_goal: Optional[str] = None,
        ivr_vad_params: Optional[VADParams] = None,
        context_provider: Optional[Callable[[], Optional[OpenAILLMContext]]] = None,
    ):
        super().__init__()

        self._agent_system_prompt = agent_system_prompt
        self._ivr_enabled = ivr_enabled
        self._screen_call_enabled = screen_call_enabled
        self._ivr_prompt = (
            IVR_NAVIGATION_TEMPLATE.format(goal=ivr_goal or DEFAULT_IVR_GOAL)
            if ivr_enabled
            else None
        )
        self._screen_call_prompt = (
            SCREEN_CALL_TEMPLATE.format(agent_prompt=agent_system_prompt)
            if screen_call_enabled
            else None
        )
        self._ivr_vad_params = ivr_vad_params
        self._context_provider = context_provider

        # Shared state — read and written by the pre-LLM router as well
        # as this processor.
        self._mode: GatekeeperMode = GatekeeperMode.CLASSIFIER
        self._handed_off: bool = False

        # Buffer used to capture the assistant's screening reply so the
        # host can record it in the call transcript labeled
        # "assistant_screening".
        self._current_response_buffer: str = ""

        self._aggregator = PatternPairAggregator()
        self._setup_patterns()

        self._register_event_handler("on_conversation_detected")
        self._register_event_handler("on_ivr_status_changed")
        self._register_event_handler("on_screen_call_status_changed")
        self._register_event_handler("on_screening_turn")
        # Fired when the screening bot reports the recipient is not
        # available and the call should be ended (e.g. "Sorry, this
        # person is not available, please leave a message").
        self._register_event_handler("on_screen_call_unavailable")

    # Public read-only state ------------------------------------------------

    @property
    def mode(self) -> GatekeeperMode:
        return self._mode

    @property
    def handed_off(self) -> bool:
        return self._handed_off

    @property
    def agent_system_prompt(self) -> str:
        return self._agent_system_prompt

    @property
    def screen_call_prompt(self) -> Optional[str]:
        return self._screen_call_prompt

    @property
    def ivr_prompt(self) -> Optional[str]:
        return self._ivr_prompt

    @property
    def ivr_enabled(self) -> bool:
        return self._ivr_enabled

    @property
    def screen_call_enabled(self) -> bool:
        return self._screen_call_enabled

    # Internal state mutators (called by the router) -----------------------

    def _set_mode(self, mode: GatekeeperMode) -> None:
        self._mode = mode

    def _mark_handed_off(self) -> None:
        self._handed_off = True

    # Frame processing ----------------------------------------------------

    def _setup_patterns(self) -> None:
        self._aggregator.add_pattern_pair("dtmf", "<dtmf>", "</dtmf>", remove_match=True)
        self._aggregator.on_pattern_match("dtmf", self._handle_dtmf_match)

        self._aggregator.add_pattern_pair("ivr", "<ivr>", "</ivr>", remove_match=True)
        self._aggregator.on_pattern_match("ivr", self._handle_ivr_match)

        self._aggregator.add_pattern_pair(
            "screen_call", "<screen_call>", "</screen_call>", remove_match=True
        )
        self._aggregator.on_pattern_match("screen_call", self._handle_screen_call_match)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMTextFrame):
            if self._handed_off or self._mode not in (
                GatekeeperMode.SCREEN_CALL,
                GatekeeperMode.IVR,
            ):
                # Conversation mode (or about-to-handoff): pass through
                # untouched — never buffer or modify normal LLM output.
                await self.push_frame(frame, direction)
                return
            self._current_response_buffer += frame.text
            cleaned = await self._aggregator.aggregate(frame.text)
            if cleaned:
                await self.push_frame(LLMTextFrame(text=cleaned), direction)
            return

        if isinstance(frame, (LLMFullResponseEndFrame, EndFrame)):
            if not self._handed_off and self._mode in (
                GatekeeperMode.SCREEN_CALL,
                GatekeeperMode.IVR,
            ):
                tail = self._aggregator.text
                if tail:
                    await self._aggregator.reset()
                    await self.push_frame(LLMTextFrame(text=tail), direction)
                await self._finalize_response()
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    async def _finalize_response(self) -> None:
        response = self._current_response_buffer.strip()
        self._current_response_buffer = ""

        if self._mode == GatekeeperMode.SCREEN_CALL and response and not self._handed_off:
            clean = self._strip_tags(response)
            if clean:
                await self._call_event_handler(
                    "on_screening_turn", "assistant_screening", clean
                )

    @staticmethod
    def _strip_tags(text: str) -> str:
        for tag in ("dtmf", "ivr", "screen_call"):
            text = re.sub(rf"<{tag}>.*?</{tag}>", "", text)
        return text.strip()

    # ------------------------------------------------------------------
    # Pattern handlers
    # ------------------------------------------------------------------

    async def _handle_dtmf_match(self, match: PatternMatch) -> None:
        if self._mode != GatekeeperMode.IVR:
            return
        value = match.content.strip()
        try:
            keypad_entry = KeypadEntry(value)
        except ValueError:
            logger.warning(f"[gatekeeper] invalid DTMF value '{value}'")
            return
        logger.debug(f"[gatekeeper] sending DTMF {value}")
        await self.push_frame(OutputDTMFUrgentFrame(button=keypad_entry))
        text_frame = TextFrame(text=f"<dtmf>{value}</dtmf>")
        if hasattr(text_frame, "skip_tts"):
            text_frame.skip_tts = True  # type: ignore[attr-defined]
        await self.push_frame(text_frame)

    async def _handle_ivr_match(self, match: PatternMatch) -> None:
        if self._mode != GatekeeperMode.IVR:
            return
        status_str = match.content.strip()
        try:
            status = IVRStatus(status_str)
        except ValueError:
            logger.warning(f"[gatekeeper] unknown IVR status '{status_str}'")
            return

        await self._call_event_handler("on_ivr_status_changed", status)

        if status == IVRStatus.COMPLETED:
            logger.info("[gatekeeper] IVR completed; entering WAITING_FOR_HUMAN")
            self._mode = GatekeeperMode.WAITING_FOR_HUMAN
        elif status == IVRStatus.STUCK:
            logger.info("[gatekeeper] IVR stuck event emitted; host should handle")

    async def _handle_screen_call_match(self, match: PatternMatch) -> None:
        if self._mode != GatekeeperMode.SCREEN_CALL:
            return
        status_str = match.content.strip()
        try:
            status = ScreenCallStatus(status_str)
        except ValueError:
            logger.warning(f"[gatekeeper] unknown screen_call status '{status_str}'")
            return

        await self._call_event_handler("on_screen_call_status_changed", status)

        if status == ScreenCallStatus.COMPLETED:
            # The latest user utterance WAS the human picking up. Hand
            # off immediately and let the host deliver the greeting —
            # the human is on the line right now and waiting.
            logger.info(
                "[gatekeeper] human pickup detected (screen_call=completed); "
                "handing off to conversation immediately"
            )
            prev_mode = self._mode
            self._mode = GatekeeperMode.CONVERSATION
            self._handed_off = True
            await self.push_frame(
                LLMMessagesUpdateFrame(
                    messages=[{"role": "system", "content": self._agent_system_prompt}],
                    run_llm=False,
                ),
                FrameDirection.UPSTREAM,
            )
            await self._call_event_handler(
                "on_conversation_detected", prev_mode, None
            )
        elif status == ScreenCallStatus.TRANSFERRING:
            # Bot announced a transfer but the human hasn't spoken yet.
            # Stay silent until the next utterance arrives; the router
            # will treat that next utterance as the human picking up.
            logger.info(
                "[gatekeeper] screening bot announced transfer; "
                "entering WAITING_FOR_HUMAN (holding greeting until next utterance)"
            )
            self._mode = GatekeeperMode.WAITING_FOR_HUMAN
            # The LLM consumed the bot's transfer announcement and
            # responded with `<screen_call>transferring</screen_call>`
            # — but that tag was stripped by the gatekeeper aggregator
            # so no assistant message was added to context. If we
            # leave the bot's transfer message in context, the
            # router's next "join trailing user messages" pass would
            # blend it with the new (human / next bot) utterance and
            # falsely re-match transfer-holding patterns. Drop it.
            self._drop_trailing_user_messages()
        elif status == ScreenCallStatus.UNAVAILABLE:
            # The screening bot said the recipient is not available
            # and offered voicemail. There is no human coming. Mark
            # the gatekeeper as handed off (so further frames pass
            # through) and let the host say goodbye + hang up.
            logger.info(
                "[gatekeeper] screening bot reported recipient unavailable; "
                "firing on_screen_call_unavailable so host can hang up"
            )
            self._handed_off = True
            self._mode = GatekeeperMode.CONVERSATION
            await self._call_event_handler("on_screen_call_unavailable")

    def _drop_trailing_user_messages(self) -> None:
        """Remove all CONSECUTIVE trailing user messages from the
        shared context. Called after a screen-call control tag has
        been handled so the bot message that triggered the tag isn't
        mistaken for a fresh user turn on the next routing decision.
        """
        if self._context_provider is None:
            return
        try:
            ctx = self._context_provider()
        except Exception:
            return
        if ctx is None:
            return
        try:
            messages = list(ctx.messages)
        except Exception:
            return
        dropped = 0
        while messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
            messages.pop()
            dropped += 1
        if dropped:
            try:
                ctx.set_messages(messages)
                logger.debug(f"[gatekeeper] dropped {dropped} trailing user message(s) after tag handling")
            except Exception as e:
                logger.debug(f"[gatekeeper] failed to drop trailing user messages: {e}")

    # Internal helpers used by the router ---------------------------------

    async def fire_screening_turn(self, role: str, text: str) -> None:
        await self._call_event_handler("on_screening_turn", role, text)

    async def fire_ivr_status(self, status: IVRStatus) -> None:
        await self._call_event_handler("on_ivr_status_changed", status)

    async def fire_screen_call_status(self, status: ScreenCallStatus) -> None:
        await self._call_event_handler("on_screen_call_status_changed", status)

    async def fire_conversation_detected(
        self,
        prev_mode: GatekeeperMode,
        latest_user_msg: Optional[dict],
    ) -> None:
        await self._call_event_handler(
            "on_conversation_detected", prev_mode, latest_user_msg
        )


class CallStartRouter(FrameProcessor):
    """Pre-LLM processor: phrase-matches the latest user message to
    decide whether the line is a screening bot, an IVR system, or a
    human, then mutates the shared LLM context so the LLM responds in
    the right mode without a classifier round-trip.

    Place this processor in the pipeline immediately before the LLM
    service.
    """

    def __init__(
        self,
        *,
        gatekeeper: GatekeeperProcessor,
        context_provider: Callable[[], Optional[OpenAILLMContext]],
        block_on_conversation: Optional[Callable[[], bool]] = None,
    ):
        """
        Args:
            gatekeeper: shared state owner (post-LLM processor).
            context_provider: returns the live ``OpenAILLMContext`` so
                the router can inspect and mutate it.
            block_on_conversation: optional callback returning True if
                a CLASSIFIER → CONVERSATION handoff should *block* the
                LLM call (host will deliver the greeting / re-run LLM
                with the user message). When False, the context frame
                is allowed through and the LLM responds normally.
        """
        super().__init__()
        self._gatekeeper = gatekeeper
        self._context_provider = context_provider
        self._block_on_conversation = block_on_conversation or (lambda: False)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if (
            isinstance(frame, OpenAILLMContextFrame)
            and direction == FrameDirection.DOWNSTREAM
            and not self._gatekeeper.handed_off
        ):
            try:
                blocked = await self._route_context_frame(frame)
            except Exception as e:
                logger.exception(f"[router] error during routing: {e}")
                blocked = False
            if blocked:
                # Suppress this context frame — host event handler will
                # take over (deliver greeting, re-run LLM, etc.).
                return

        await self.push_frame(frame, direction)

    async def _route_context_frame(self, frame: OpenAILLMContextFrame) -> bool:
        ctx = self._context_provider() or frame.context
        latest_user = self._latest_user_message(ctx)
        # Join ALL consecutive trailing user messages so STT-fragmented
        # bot speech ("Hi. You record your name" / "for calling.") is
        # matched as a single utterance. Falls back to the latest user
        # message text when there's only one.
        text_clean = self._latest_user_turn_text(ctx)
        if not text_clean and latest_user:
            text_clean = _extract_text(latest_user.get("content")).strip()

        mode = self._gatekeeper.mode

        if mode == GatekeeperMode.CLASSIFIER:
            # First-turn classification: phrase-match the first user
            # utterance.
            # If the very first thing we hear is the screening bot
            # reporting the recipient is unavailable, end the call
            # immediately with a goodbye.
            if (
                self._gatekeeper.screen_call_enabled
                and matches_unavailable(text_clean)
            ):
                logger.info(
                    f"[router] CLASSIFIER: recipient unavailable on first turn, "
                    f"firing hangup: {text_clean[:80]!r}"
                )
                self._drop_last_user_message(ctx)
                self._gatekeeper._mark_handed_off()
                self._gatekeeper._set_mode(GatekeeperMode.CONVERSATION)
                await self._gatekeeper._call_event_handler("on_screen_call_unavailable")
                return True  # block LLM

            # Transfer-holding phrases ("I'll see if the person is
            # available", "Connecting you", "Please hold") are also
            # treated as screening here — if the very first thing we
            # hear is one of these, the bot has skipped straight to
            # the transfer step (e.g. earlier turns were blocked by
            # the interruption filter), and it's still a screening
            # bot, NOT a human.
            screening_match = (
                self._gatekeeper.screen_call_enabled
                and (
                    matches_screening(text_clean)
                    or matches_transfer_holding(text_clean)
                )
            )
            if screening_match:
                await self._enter_screen_call(ctx, latest_user, text_clean)
                return False  # let LLM respond as screening agent
            if self._gatekeeper.ivr_enabled and matches_ivr(text_clean):
                await self._enter_ivr(ctx, latest_user)
                return False
            # Default: human on the line — hand off to conversation.
            return await self._handoff_to_conversation(ctx, latest_user, prev_mode=mode)

        if mode == GatekeeperMode.WAITING_FOR_HUMAN:
            # If the bot is announcing the recipient is unavailable
            # (falling to voicemail), end the call with a goodbye —
            # there is no human coming.
            if (
                self._gatekeeper.screen_call_enabled
                and matches_unavailable(text_clean)
            ):
                logger.info(
                    f"[router] WAITING_FOR_HUMAN: recipient unavailable detected "
                    f"via phrase match, firing hangup: {text_clean[:80]!r}"
                )
                self._drop_last_user_message(ctx)
                self._gatekeeper._mark_handed_off()
                self._gatekeeper._set_mode(GatekeeperMode.CONVERSATION)
                await self._gatekeeper._call_event_handler("on_screen_call_unavailable")
                return True  # block LLM
            # The bot may keep talking after announcing the transfer
            # ("Thanks, please stay on the line", "One moment", etc.).
            # If the next utterance looks like a continuation of bot
            # transfer / hold messaging, stay silent and stay in
            # WAITING — don't deliver the greeting to the bot.
            if matches_transfer_holding(text_clean):
                logger.debug(
                    f"[router] WAITING_FOR_HUMAN: bot is still talking transfer / "
                    f"holding messages, staying silent: {text_clean[:80]!r}"
                )
                # Drop this user-side turn from context so it doesn't
                # accumulate noise for the eventual conversation.
                self._drop_last_user_message(ctx)
                return True  # block the LLM call entirely
            # Otherwise, treat as the human picking up.
            return await self._handoff_to_conversation(ctx, latest_user, prev_mode=mode)

        # Already in SCREEN_CALL / IVR / CONVERSATION: pass through
        # without modification.
        return False

    @staticmethod
    def _latest_user_message(ctx: OpenAILLMContext) -> Optional[dict]:
        try:
            messages = list(ctx.messages)
        except Exception:
            return None
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return msg
        return None

    @staticmethod
    def _latest_user_turn_text(ctx: OpenAILLMContext) -> str:
        """Return the concatenated text of all CONSECUTIVE trailing
        user messages in the context. STT services often split a
        single utterance into multiple final transcriptions ("Hi. You
        record your name" / "for calling."), and the user-side
        aggregator may store them as separate user messages. To match
        screening / unavailable patterns reliably, we need to scan the
        whole user-side turn.
        """
        try:
            messages = list(ctx.messages)
        except Exception:
            return ""
        parts: List[str] = []
        for msg in reversed(messages):
            if not isinstance(msg, dict):
                break
            if msg.get("role") != "user":
                break
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            if isinstance(content, str) and content.strip():
                parts.append(content.strip())
        # We collected newest-to-oldest; reverse for natural reading order.
        parts.reverse()
        return " ".join(parts).strip()

    @staticmethod
    def _drop_last_user_message(ctx: OpenAILLMContext) -> None:
        """Remove the trailing user message from the shared context.

        Used when we've decided that the latest user-side transcription
        is actually a continuation of bot transfer / hold messaging and
        should not be preserved for any future LLM call.
        """
        try:
            messages = list(ctx.messages)
        except Exception:
            return
        if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "user":
            messages.pop()
            try:
                ctx.set_messages(messages)
            except Exception as e:
                logger.debug(f"[router] failed to drop last user message: {e}")

    async def _enter_screen_call(
        self,
        ctx: OpenAILLMContext,
        latest_user: dict,
        text_clean: str,
    ) -> None:
        logger.info(
            f"[router] screening bot detected via phrase match — "
            f"switching to SCREEN_CALL mode"
        )
        self._gatekeeper._set_mode(GatekeeperMode.SCREEN_CALL)
        await self._gatekeeper.fire_screening_turn("screening_bot", text_clean)
        await self._gatekeeper.fire_screen_call_status(ScreenCallStatus.DETECTED)
        # Replace context with screening prompt + bot's question so the
        # LLM responds appropriately. Anything that was in context
        # before (greeting, classifier-mode chatter) is dropped.
        ctx.set_messages([
            {"role": "system", "content": self._gatekeeper.screen_call_prompt},
            latest_user,
        ])

    async def _enter_ivr(
        self,
        ctx: OpenAILLMContext,
        latest_user: dict,
    ) -> None:
        logger.info("[router] IVR detected via phrase match — switching to IVR mode")
        self._gatekeeper._set_mode(GatekeeperMode.IVR)
        await self._gatekeeper.fire_ivr_status(IVRStatus.DETECTED)
        ctx.set_messages([
            {"role": "system", "content": self._gatekeeper.ivr_prompt},
            latest_user,
        ])

    async def _handoff_to_conversation(
        self,
        ctx: OpenAILLMContext,
        latest_user: Optional[dict],
        prev_mode: GatekeeperMode,
    ) -> bool:
        logger.info(f"[router] handing off to conversation (from {prev_mode})")
        self._gatekeeper._mark_handed_off()
        self._gatekeeper._set_mode(GatekeeperMode.CONVERSATION)

        if prev_mode == GatekeeperMode.WAITING_FOR_HUMAN:
            # Drop screening / IVR turns entirely — they are noise for
            # the real conversation. Always block the LLM call too: the
            # host will replay the greeting via direct TTS, and we
            # don't want the LLM to also produce a response to the
            # human's "hello?" (that would result in two responses
            # spoken back-to-back).
            ctx.set_messages([
                {"role": "system", "content": self._gatekeeper.agent_system_prompt}
            ])
            block = True
        else:
            # CLASSIFIER → CONVERSATION: block only when the host needs
            # to take over (e.g. user_starts_first, greeting not
            # delivered yet). Otherwise let the LLM respond naturally
            # to the user's first message.
            block = self._block_on_conversation()

        await self._gatekeeper.fire_conversation_detected(prev_mode, latest_user)
        return block
