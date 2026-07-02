import time
from statistics import mean
from typing import Dict, List, Optional

from loguru import logger

from unleashx.frames.frames import (
    CancelFrame,
    EndFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from unleashx.processors.aggregators.openai_llm_context import OpenAILLMContextFrame
from unleashx.metrics.metrics import TTFBMetricsData
from unleashx.observers.base_observer import BaseObserver, FramePushed
from unleashx.processors.frame_processor import FrameDirection


class DetailedLatencyObserver(BaseObserver):
    """Observer for tracking user-perspective latencies in voice assistant pipeline.
    
    Measures:
    1. EOU (End-of-Utterance) Latency: VAD speech end → Turn decision
    2. LLM TTFT (Time To First Token): LLM request → First token
    3. TTS Streaming Latency: First LLM token → First audio emitted
    """

    def __init__(self, call_logger=None):
        """Initialize the detailed latency observer.

        Args:
            call_logger: Optional CallLogger instance. When provided, the
                observer feeds the per-turn STT pipeline latency
                (Turn Decision → Transcript) to ``call_logger.record_stt_pipeline_latency``,
                which becomes the source for the webhook's ``average_ttfb.stt``
                field. Previously that field was populated from UnleashX's
                MetricsFrame STT TTFB which for streaming STT is near-zero
                (the "first byte" arrives nearly immediately because Deepgram
                streams partials during the utterance), so it didn't reflect
                the real user-experienced STT delay.
        """
        super().__init__()
        self._processed_frames = set()
        self._call_logger = call_logger
        # Track which turns we've already printed the big breakdown for so
        # we can emit a summary on NEXT turn's VAD-stop for turns that never
        # reached TTSAudioRawFrame (interrupted, no TTS response, etc.).
        self._last_summarized_turn: int = 0
        
        # Timestamps for tracking pipeline stages (per turn)
        self._vad_speech_end_time: Optional[float] = None
        self._vad_stopping_start_time: Optional[float] = None  # When VAD enters STOPPING state
        self._turn_decision_time: Optional[float] = None
        self._transcription_time: Optional[float] = None
        self._llm_request_time: Optional[float] = None  # When LLM request is made
        self._first_llm_token_time: Optional[float] = None
        self._first_audio_time: Optional[float] = None
        
        # Additional timing points for granular breakdown
        self._stt_start_time: Optional[float] = None  # When STT actually starts processing
        self._llm_api_start_time: Optional[float] = None  # When LLM API call starts
        self._tts_api_start_time: Optional[float] = None  # When TTS API call starts
        self._previous_frame_time: Optional[float] = None  # Track frame routing delays
        
        # External API latencies from MetricsFrame
        self._stt_api_ttfb: Optional[float] = None
        self._llm_api_ttfb: Optional[float] = None
        self._tts_api_ttfb: Optional[float] = None
        
        # Storage for latency metrics
        self._eou_latencies: List[float] = []  # EOU: VAD end → Turn decision
        self._stt_latencies: List[float] = []  # STT: Turn decision → Transcription
        self._aggregation_latencies: List[float] = []  # Aggregation: Transcription → LLM request
        self._llm_ttft_latencies: List[float] = []  # LLM: TTFT from metrics
        self._tts_streaming_latencies: List[float] = []  # TTS: First token → First audio
        self._total_latencies: List[float] = []  # Total: VAD end → First audio
        
        # Detailed breakdown components
        self._frame_routing_delays: List[float] = []  # Pipeline queueing delays
        self._stt_processing_delays: List[float] = []  # STT internal processing
        self._llm_network_delays: List[float] = []  # LLM API network latency
        self._tts_network_delays: List[float] = []  # TTS API network latency
        
        # Track current turn
        self._turn_count = 0
        self._turn_active = False

    async def on_push_frame(self, data: FramePushed):
        """Process frames to track detailed latency at each pipeline stage.

        Args:
            data: Frame push event containing the frame and direction information.
        """
        # Only process downstream frames
        if data.direction != FrameDirection.DOWNSTREAM:
            return

        # Skip already processed frames
        if data.frame.id in self._processed_frames:
            return

        self._processed_frames.add(data.frame.id)
        
        current_time = time.time()
        
        # Track frame routing delays (time between consecutive frames)
        if self._previous_frame_time:
            routing_delay = current_time - self._previous_frame_time
            if routing_delay > 0.01:  # Only track significant delays (>10ms)
                self._frame_routing_delays.append(routing_delay)
        self._previous_frame_time = current_time

        # 1. VAD detects user stopped speaking - Start of latency measurement
        # NOTE: This happens AFTER VAD stop_secs delay (0.1s). The actual speech end was ~0.1s earlier.
        if isinstance(data.frame, VADUserStoppedSpeakingFrame):
            # Before starting a new turn, flush a partial summary for the
            # PREVIOUS turn if it never reached TTS audio (interrupted,
            # bot never responded, user cut in early, etc.). This guarantees
            # every turn with VAD data gets a summary log entry — no more
            # "Turn 2 missing, but its latencies were still in the call
            # summary" confusion.
            if self._turn_active and self._turn_count > 0 and self._last_summarized_turn < self._turn_count:
                try:
                    self._log_partial_turn_summary()
                except Exception as _partial_err:
                    logger.debug(f"⚠️ partial-turn summary failed: {_partial_err}")

            self._vad_speech_end_time = current_time
            self._vad_stopping_start_time = None  # Reset for next turn
            self._turn_decision_time = None
            self._transcription_time = None
            self._llm_request_time = None
            self._first_llm_token_time = None
            self._first_audio_time = None
            self._stt_start_time = None
            self._llm_api_start_time = None
            self._tts_api_start_time = None
            self._stt_api_ttfb = None
            self._llm_api_ttfb = None
            self._tts_api_ttfb = None
            self._turn_count += 1
            self._turn_active = True
            logger.info(
                f"⏱️  [Turn {self._turn_count}] 🎙️  VAD detected speech end "
                f"(Note: ~0.1s VAD stop_secs delay already occurred before this frame)"
            )

        # 2. Turn analyzer confirms turn is complete - End of EOU latency
        # NOTE: EOU can be 0.000s if UserStoppedSpeakingFrame is emitted immediately with VADUserStoppedSpeakingFrame
        #       OR it can be 0.4-0.5s if turn analyzer is enabled and needs to analyze end-of-turn
        elif isinstance(data.frame, UserStoppedSpeakingFrame) and self._vad_speech_end_time:
            self._turn_decision_time = current_time
            eou_latency = self._turn_decision_time - self._vad_speech_end_time
            self._eou_latencies.append(eou_latency)
            
            if eou_latency > 0.3:
                logger.info(
                    f"⏱️  [Turn {self._turn_count}] 🎯 EOU Latency (VAD→Turn): {eou_latency:.3f}s "
                    f"(Turn analyzer delay - consider disabling if not needed)"
                )
            else:
                logger.info(
                    f"⏱️  [Turn {self._turn_count}] 🎯 EOU Latency (VAD→Turn): {eou_latency:.3f}s"
                )

        # 3. Transcription received - End of STT latency.
        # Only measure the FIRST TranscriptionFrame per turn to avoid double-counting
        # when Deepgram emits multiple finals (continuation, late-arriving duplicates)
        # before the next VAD-stop resets turn state. Also sanity-cap the result so a
        # stale turn_decision_time (e.g. bot spoke for 30s between turns) doesn't
        # produce a 31-second "STT latency" that's really dead-time.
        elif (
            isinstance(data.frame, TranscriptionFrame)
            and self._turn_decision_time
            and self._transcription_time is None  # ← first-per-turn guard
        ):
            self._transcription_time = current_time
            stt_latency = self._transcription_time - self._turn_decision_time

            # Sanity cap. Realistic STT latency is 0.05-2s; anything above 8s
            # is almost certainly a miscalibrated turn_decision_time (e.g. the
            # observer tracked a turn start before a bot-speaking / user-silent
            # window that shouldn't count). Log and drop from stats.
            _STT_SANITY_MAX = 8.0
            if stt_latency > _STT_SANITY_MAX:
                logger.warning(
                    f"⚠️  [Turn {self._turn_count}] STT Latency reading {stt_latency:.3f}s "
                    f"exceeds sanity cap ({_STT_SANITY_MAX}s); skipping from stats "
                    f"(likely stale turn state — bot was speaking or dead-time during this window). "
                    f"Text: '{getattr(data.frame, 'text', '')[:60]}...'"
                )
            else:
                self._stt_latencies.append(stt_latency)

                # Feed the true STT latency (Turn→Transcript — the user-
                # experienced value) to the CallLogger so ``average_ttfb.stt``
                # in the call_logs webhook reflects real STT delay rather
                # than the near-zero MetricsFrame TTFB from streaming STT.
                if self._call_logger is not None:
                    try:
                        self._call_logger.record_stt_pipeline_latency(stt_latency)
                    except Exception as _feed_err:
                        logger.debug(f"⚠️ record_stt_pipeline_latency feed failed: {_feed_err}")

                # Calculate STT processing breakdown
                stt_processing = self._stt_api_ttfb if self._stt_api_ttfb else 0
                stt_routing = stt_latency - stt_processing if stt_processing > 0 else 0
                if stt_routing > 0:
                    self._stt_processing_delays.append(stt_routing)

                logger.info(
                    f"⏱️  [Turn {self._turn_count}] 🎤 STT Latency (Turn→Transcript): {stt_latency:.3f}s | "
                    f"Text: '{data.frame.text}'"
                )
                if self._stt_api_ttfb:
                    logger.info(
                        f"   └─ 📡 STT API TTFB: {self._stt_api_ttfb:.3f}s | "
                        f"Pipeline routing: {stt_routing:.3f}s"
                    )
        
        # 3.5. LLM request made - Track aggregation delay
        elif isinstance(data.frame, OpenAILLMContextFrame) and self._transcription_time and self._llm_request_time is None:
            self._llm_request_time = current_time
            aggregation_latency = self._llm_request_time - self._transcription_time
            self._aggregation_latencies.append(aggregation_latency)
            
            logger.info(
                f"⏱️  [Turn {self._turn_count}] ⏳ Aggregation Delay (Transcript→LLM Request): {aggregation_latency:.3f}s"
            )

        # 4. Per-component TTFB from MetricsFrame.
        # Per user request: when multiple TTFB samples arrive in the same turn
        # (processor re-routing, duplicate frames), KEEP THE MIN. Don't append
        # every sample to the per-turn latency list — that inflates the call
        # summary. The per-turn MIN is finalized into _llm_ttft_latencies at
        # turn end (TTSAudioRawFrame handler, see below).
        elif isinstance(data.frame, MetricsFrame):
            for metric in data.frame.data:
                if isinstance(metric, TTFBMetricsData):
                    processor_lower = metric.processor.lower()
                    # Track STT API TTFB — keep min per turn, but IGNORE for streaming STT (grok, cartesia, smallest)
                    if "stt" in processor_lower and (
                        "azure" in processor_lower
                        or "google" in processor_lower
                        or "deepgram" in processor_lower
                    ):
                        if self._stt_api_ttfb is None or metric.value < self._stt_api_ttfb:
                            self._stt_api_ttfb = metric.value
                            logger.info(
                                f"⏱️  [Turn {self._turn_count}] 📡 STT API TTFB: {metric.value:.3f}s | "
                                f"Processor: {metric.processor}"
                            )
                        else:
                            logger.debug(
                                f"⏱️  [Turn {self._turn_count}] STT API TTFB duplicate sample {metric.value:.3f}s "
                                f"ignored (keeping min={self._stt_api_ttfb:.3f}s)"
                            )
                    # For grok, cartesia, smallest: ignore TTFB (treat as streaming)
                    elif "stt" in processor_lower and ("grok" in processor_lower or "cartesia" in processor_lower or "smallest" in processor_lower):
                        logger.info(
                            f"⏱️  [Turn {self._turn_count}] 📡 [IGNORED] Streaming STT API TTFB: {metric.value:.3f}s | "
                            f"Processor: {metric.processor} (treated as streaming, not used in breakdown)"
                        )
                    # Track LLM API TTFB — keep min per turn (don't append here;
                    # the turn's min will be finalized at turn-end below)
                    elif "llm" in processor_lower or "gpt" in processor_lower or "claude" in processor_lower or "azure" in processor_lower:
                        if self._llm_api_ttfb is None or metric.value < self._llm_api_ttfb:
                            self._llm_api_ttfb = metric.value
                            logger.info(
                                f"⏱️  [Turn {self._turn_count}] 🧠 LLM TTFT: {metric.value:.3f}s | "
                                f"Processor: {metric.processor}"
                            )
                        else:
                            logger.debug(
                                f"⏱️  [Turn {self._turn_count}] LLM TTFT duplicate sample {metric.value:.3f}s "
                                f"ignored (keeping min={self._llm_api_ttfb:.3f}s)"
                            )
                    # Track TTS API TTFB — keep min per turn
                    elif "tts" in processor_lower or "elevenlabs" in processor_lower:
                        if self._tts_api_ttfb is None or metric.value < self._tts_api_ttfb:
                            self._tts_api_ttfb = metric.value
                            logger.info(
                                f"⏱️  [Turn {self._turn_count}] 📡 TTS API TTFB: {metric.value:.3f}s | "
                                f"Processor: {metric.processor}"
                            )
                        else:
                            logger.debug(
                                f"⏱️  [Turn {self._turn_count}] TTS API TTFB duplicate sample {metric.value:.3f}s "
                                f"ignored (keeping min={self._tts_api_ttfb:.3f}s)"
                            )

        # 5. First LLM token received - Start TTS streaming measurement
        elif isinstance(data.frame, LLMTextFrame) and self._first_llm_token_time is None and self._turn_active:
            self._first_llm_token_time = current_time
            logger.info(
                f"⏱️  [Turn {self._turn_count}] 📝 First LLM token: '{data.frame.text[:50]}...'"
            )

        # 6. First TTS audio received - End of TTS streaming latency
        elif isinstance(data.frame, TTSAudioRawFrame) and self._first_audio_time is None and self._first_llm_token_time:
            self._first_audio_time = current_time
            tts_streaming_latency = self._first_audio_time - self._first_llm_token_time
            self._tts_streaming_latencies.append(tts_streaming_latency)

            # Finalize per-turn min LLM TTFT into the call-level latencies
            # list exactly once at turn end (moved out of the MetricsFrame
            # handler per user request: "use lowest per turn, don't add all").
            if self._llm_api_ttfb is not None:
                self._llm_ttft_latencies.append(self._llm_api_ttfb)
            
            logger.info(
                f"⏱️  [Turn {self._turn_count}] 🔊 TTS Streaming Latency (Token→Audio): {tts_streaming_latency:.3f}s"
            )
            
            # Calculate total latency (VAD end to first audio)
            if self._vad_speech_end_time:
                total_latency = self._first_audio_time - self._vad_speech_end_time
                self._total_latencies.append(total_latency)

                # Feed per-turn total latency to the CallLogger so the
                # webhook's ``latency_metrics.avg_latency`` can be computed
                # as the mean of the 3 smallest per-turn totals at call end.
                if self._call_logger is not None:
                    try:
                        self._call_logger.record_total_latency(total_latency)
                    except Exception as _feed_err:
                        logger.debug(f"⚠️ record_total_latency feed failed: {_feed_err}")

                # Log complete breakdown
                eou = self._eou_latencies[-1] if self._eou_latencies else 0
                stt = self._stt_latencies[-1] if self._stt_latencies else 0
                aggregation = self._aggregation_latencies[-1] if self._aggregation_latencies else 0
                llm_ttft = self._llm_ttft_latencies[-1] if self._llm_ttft_latencies else 0
                tts = self._tts_streaming_latencies[-1] if self._tts_streaming_latencies else 0
                
                # Calculate detailed breakdown components
                vad_stop_delay = 0.1  # Known VAD stop_secs delay
                
                # STT breakdown
                stt_api_time = self._stt_api_ttfb if self._stt_api_ttfb else 0
                stt_routing = stt - stt_api_time if stt_api_time > 0 else 0
                
                # LLM breakdown
                llm_api_time = self._llm_api_ttfb if self._llm_api_ttfb else llm_ttft
                llm_routing = llm_ttft - llm_api_time if llm_api_time > 0 and llm_api_time < llm_ttft else 0
                
                # TTS breakdown
                tts_api_time = self._tts_api_ttfb if self._tts_api_ttfb else 0
                tts_routing = tts - tts_api_time if tts_api_time > 0 else 0
                
                # Calculate frame routing delays (sum of gaps between frames)
                frame_routing_total = sum(self._frame_routing_delays[-10:]) if self._frame_routing_delays else 0  # Last 10 routing delays
                
                # Calculate accounted time
                accounted = eou + stt + aggregation + llm_ttft + tts
                missing = total_latency - accounted
                
                # Detailed breakdown
                # Label note on "TTS Buffering" (was "TTS Routing"): it's the
                # gap between the first LLM token arriving and TTS actually
                # starting to synthesize — TTS waits for a sentence/clause
                # boundary before sending text to the API, so short LLM
                # prefixes like "Well," or "I think" typically get buffered.
                # Non-zero values here are expected and NOT a pipeline bug.
                logger.info(
                    f"\n{'='*80}\n"
                    f"⏱️  [Turn {self._turn_count}] 🎯 TOTAL LATENCY (VAD End→Audio): {total_latency:.3f}s\n"
                    f"    ├─ 🎯 EOU (VAD→Turn):              {eou:.3f}s ({eou/total_latency*100:.1f}%)\n"
                    f"    ├─ 🎤 STT (Turn→Transcript):      {stt:.3f}s ({stt/total_latency*100:.1f}%)\n"
                    f"    │   ├─ 📡 STT API TTFB:          {stt_api_time:.3f}s\n"
                    f"    │   └─ 🔄 STT Routing:           {stt_routing:.3f}s\n"
                    f"    ├─ ⏳ Aggregation (Transcript→LLM): {aggregation:.3f}s ({aggregation/total_latency*100:.1f}%)\n"
                    f"    ├─ 🧠 LLM TTFT:                    {llm_ttft:.3f}s ({llm_ttft/total_latency*100:.1f}%)\n"
                    f"    │   ├─ 📡 LLM API TTFB:          {llm_api_time:.3f}s\n"
                    f"    │   └─ 🔄 LLM Routing:           {llm_routing:.3f}s\n"
                    f"    ├─ 🔊 TTS (Token→Audio):          {tts:.3f}s ({tts/total_latency*100:.1f}%)\n"
                    f"    │   ├─ 📡 TTS API TTFB:          {tts_api_time:.3f}s\n"
                    f"    │   └─ 🔄 TTS Buffering (LLM tokens waiting for sentence boundary before TTS): {tts_routing:.3f}s\n"
                    f"    ├─ 🔄 Pipeline Frame Routing:     {frame_routing_total:.3f}s\n"
                    f"    ├─ ⏱️  VAD Stop Delay (pre-measure): {vad_stop_delay:.3f}s\n"
                    f"    ├─ ⚠️  Missing/Unaccounted:        {missing:.3f}s ({missing/total_latency*100:.1f}%)\n"
                    f"    └─ ✅ Accounted Total:             {accounted:.3f}s ({accounted/total_latency*100:.1f}%)\n"
                    f"{'='*80}\n"
                    f"📊 BOTTLENECK RANKING (individual fragments, not additive — "
                    f"for identifying the single slowest piece):\n"
                    f"   🔴 HIGHEST LATENCY FRAGMENTS (parents + children shown together):\n"
                )
                # Mark this turn as fully summarized so the next VAD-stop's
                # "partial summary" logic skips it.
                self._last_summarized_turn = self._turn_count

                # Explicit note on how the breakdown adds up, so readers
                # don't double-count parents + children when summing.
                logger.info(
                    f"ℹ️  Total math for Turn {self._turn_count}: parents only → "
                    f"EOU + STT + Aggregation + LLM TTFT + TTS = "
                    f"{eou:.3f} + {stt:.3f} + {aggregation:.3f} + {llm_ttft:.3f} + {tts:.3f} "
                    f"= {eou+stt+aggregation+llm_ttft+tts:.3f}s (accounted). "
                    f"Children below the parents (STT/LLM/TTS API TTFB, STT/LLM Routing, "
                    f"TTS Buffering) are sub-breakdowns of their parent — DO NOT add them again."
                )
                
                # Identify highest latency components
                components = [
                    ("VAD Stop Delay", vad_stop_delay),
                    ("EOU", eou),
                    ("STT API", stt_api_time),
                    ("STT Routing", stt_routing),
                    ("Aggregation", aggregation),
                    ("LLM API", llm_api_time),
                    ("LLM Routing", llm_routing),
                    ("TTS API", tts_api_time),
                    ("TTS Routing", tts_routing),
                    ("Pipeline Routing", frame_routing_total),
                    ("Missing/Unaccounted", missing),
                ]
                components_sorted = sorted(components, key=lambda x: x[1], reverse=True)
                
                for i, (name, value) in enumerate(components_sorted[:5]):  # Top 5
                    if value > 0.05:  # Only show significant delays
                        emoji = "🔴" if i == 0 else "🟠" if i == 1 else "🟡" if i == 2 else "🔵"
                        logger.info(f"   {emoji} {name}: {value:.3f}s ({value/total_latency*100:.1f}%)")
                
                if missing > 0.3:  # Warn if more than 300ms unaccounted
                    logger.warning(
                        f"⚠️  [Turn {self._turn_count}] Large unaccounted latency ({missing:.3f}s). "
                        f"Check pipeline queueing, event loop scheduling, or external network delays."
                    )
                elif missing < -0.05:  # Negative missing means timing measurement error
                    logger.warning(
                        f"⚠️  [Turn {self._turn_count}] Negative unaccounted latency ({missing:.3f}s). "
                        f"This indicates timing measurement overlap or frame ordering issues."
                    )
                
                # Reset for next turn
                self._turn_active = False
                self._vad_speech_end_time = None
                self._frame_routing_delays.clear()  # Clear routing delays for next turn

        # 7. Pipeline ending - Print summary statistics for any un-logged
        # final turn, then emit the overall call summary.
        elif isinstance(data.frame, (EndFrame, CancelFrame)):
            if self._turn_active and self._turn_count > 0 and self._last_summarized_turn < self._turn_count:
                try:
                    self._log_partial_turn_summary()
                except Exception as _partial_err:
                    logger.debug(f"⚠️ partial-turn summary at EndFrame failed: {_partial_err}")
            await self._log_summary_statistics()

    def _log_partial_turn_summary(self) -> None:
        """Log whatever latency data we captured for a turn that never
        reached TTSAudioRawFrame (and thus didn't trigger the full breakdown
        at line 209+). Called on the NEXT turn's VAD-stop and on EndFrame.

        Without this, turns that ended early (user interrupted before bot
        response, bot response cancelled mid-stream, transport error) were
        invisible in per-turn logs but their EOU/STT/LLM latencies were
        still aggregated into the call summary — so the summary's "Max N.Ns"
        reading wouldn't match any visible turn.

        Reads DIRECTLY from the observer's per-turn instance variables
        (``_vad_speech_end_time``, ``_turn_decision_time``, etc. — which are
        reset at the start of every turn). This avoids the subtle bug of
        using ``list[-1]`` which could silently grab the PREVIOUS turn's
        value if the current turn didn't contribute to that list.

        Any single captured component is enough to trigger a log line —
        we'll include whichever pieces we have and omit the rest.
        """
        tc = self._turn_count
        parts = [f"⏱️  [Turn {tc}] ⚠️  PARTIAL TURN — no bot audio emitted "
                 f"(interrupted, cancelled, or no LLM/TTS output)"]

        # EOU: VAD end → Turn decision
        if self._vad_speech_end_time is not None and self._turn_decision_time is not None:
            eou = self._turn_decision_time - self._vad_speech_end_time
            parts.append(f"EOU={eou:.3f}s")

        # STT: Turn decision → Transcript
        if self._turn_decision_time is not None and self._transcription_time is not None:
            stt = self._transcription_time - self._turn_decision_time
            parts.append(f"STT(Turn→Transcript)={stt:.3f}s")
            if self._stt_api_ttfb is not None:
                parts.append(f"STT API TTFB={self._stt_api_ttfb:.3f}s")

        # Aggregation: Transcript → LLM request
        if self._transcription_time is not None and self._llm_request_time is not None:
            aggregation = self._llm_request_time - self._transcription_time
            parts.append(f"Aggregation={aggregation:.3f}s")

        # LLM TTFT (per-turn min from MetricsFrame handler)
        if self._llm_api_ttfb is not None:
            parts.append(f"LLM TTFT={self._llm_api_ttfb:.3f}s")

        # First LLM token time, relative to turn start, if we have it
        if self._first_llm_token_time is not None and self._vad_speech_end_time is not None:
            tfirst_token = self._first_llm_token_time - self._vad_speech_end_time
            parts.append(f"VAD→FirstToken={tfirst_token:.3f}s")

        # TTS API TTFB (per-turn min from MetricsFrame handler), even
        # without final TTSAudioRawFrame we may have the API-reported TTFB
        if self._tts_api_ttfb is not None:
            parts.append(f"TTS API TTFB={self._tts_api_ttfb:.3f}s")

        # If only the header+marker got captured (nothing else), emphasize
        # that so operators can tell what was observed vs. what never fired.
        if len(parts) == 1:
            parts.append("(no timings captured — turn ended before any pipeline stage completed)")

        logger.info(" | ".join(parts))
        self._last_summarized_turn = tc

    async def _log_summary_statistics(self):
        """Log summary statistics for all latencies collected during the session."""
        if not self._total_latencies:
            logger.info("⏱️  No latency data collected during this session.")
            return

        def calc_stats(latencies: List[float]) -> Dict[str, float]:
            if not latencies:
                return {"avg": 0, "min": 0, "max": 0}
            return {
                "avg": mean(latencies),
                "min": min(latencies),
                "max": max(latencies),
            }

        eou_stats = calc_stats(self._eou_latencies)
        stt_stats = calc_stats(self._stt_latencies)
        aggregation_stats = calc_stats(self._aggregation_latencies)
        llm_ttft_stats = calc_stats(self._llm_ttft_latencies)
        tts_stats = calc_stats(self._tts_streaming_latencies)
        total_stats = calc_stats(self._total_latencies)

        logger.info(
            f"\n{'='*80}\n"
            f"📊 LATENCY SUMMARY ({len(self._total_latencies)} turns)\n"
            f"{'='*80}\n"
            f"🎯 EOU Latency (VAD End → Turn Decision):\n"
            f"   Avg: {eou_stats['avg']:.3f}s | Min: {eou_stats['min']:.3f}s | Max: {eou_stats['max']:.3f}s\n"
            f"\n"
            f"🎤 STT Latency (Turn Decision → Transcription):\n"
            f"   Avg: {stt_stats['avg']:.3f}s | Min: {stt_stats['min']:.3f}s | Max: {stt_stats['max']:.3f}s\n"
            f"\n"
            f"⏳ Aggregation Delay (Transcription → LLM Request):\n"
            f"   Avg: {aggregation_stats['avg']:.3f}s | Min: {aggregation_stats['min']:.3f}s | Max: {aggregation_stats['max']:.3f}s\n"
            f"\n"
            f"🧠 LLM TTFT (Time To First Token):\n"
            f"   Avg: {llm_ttft_stats['avg']:.3f}s | Min: {llm_ttft_stats['min']:.3f}s | Max: {llm_ttft_stats['max']:.3f}s\n"
            f"\n"
            f"🔊 TTS Streaming Latency (First Token → First Audio):\n"
            f"   Avg: {tts_stats['avg']:.3f}s | Min: {tts_stats['min']:.3f}s | Max: {tts_stats['max']:.3f}s\n"
            f"\n"
            f"🎯 TOTAL Latency (VAD End → First Audio):\n"
            f"   Avg: {total_stats['avg']:.3f}s | Min: {total_stats['min']:.3f}s | Max: {total_stats['max']:.3f}s\n"
            f"{'='*80}\n"
        )
        
        # Calculate percentage breakdown
        if total_stats['avg'] > 0:
            eou_pct = (eou_stats['avg'] / total_stats['avg']) * 100
            stt_pct = (stt_stats['avg'] / total_stats['avg']) * 100
            aggregation_pct = (aggregation_stats['avg'] / total_stats['avg']) * 100
            llm_pct = (llm_ttft_stats['avg'] / total_stats['avg']) * 100
            tts_pct = (tts_stats['avg'] / total_stats['avg']) * 100
            accounted = eou_stats['avg'] + stt_stats['avg'] + aggregation_stats['avg'] + llm_ttft_stats['avg'] + tts_stats['avg']
            missing_pct = ((total_stats['avg'] - accounted) / total_stats['avg']) * 100
            
            logger.info(
                f"📈 Average Latency Breakdown:\n"
                f"   🎯 EOU:            {eou_pct:.1f}%\n"
                f"   🎤 STT:            {stt_pct:.1f}%\n"
                f"   ⏳ Aggregation:    {aggregation_pct:.1f}%\n"
                f"   🧠 LLM TTFT:       {llm_pct:.1f}%\n"
                f"   🔊 TTS Stream:     {tts_pct:.1f}%\n"
                f"   ⚠️  Missing:       {missing_pct:.1f}%\n"
            )
