"""Simple Flow Builder - Graph-based conversation flows with dynamic prompts per node"""

import asyncio
from typing import Dict, List, Optional, Any
from loguru import logger
from unleashx.processors.frame_processor import FrameProcessor, FrameDirection
from unleashx.frames.frames import (
    Frame,
    TranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    StartFrame,
    TTSSpeakFrame,
    SystemFrame,
    STTMuteFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    FunctionCallResultProperties,
)

class FlowNode:
    """A single node in the conversation flow"""
    
    def __init__(self, 
                 name: str,
                 prompt: str,
                 node_type: str = "conversational",
                 text: str = None,
                 greeting: str = None,
                 next_nodes: List[str] = None,
                 next_nodes_descriptions: Dict[str, str] = None,
                 intent: str = None,
                 is_terminal: bool = False,
                 transfer_number: str = None,
                 escalation_target: str = None):
        self.name = name
        self.prompt = prompt
        self.node_type = node_type
        self.text = text
        self.greeting = greeting
        self.next_nodes = next_nodes or []  # List of node names
        self.next_nodes_descriptions = next_nodes_descriptions or {}  # Dict mapping node names to descriptions
        self.intent = intent
        self.is_terminal = is_terminal
        # Transfer-node fields: the destination number to dial and an optional
        # human/queue escalation target. Only meaningful for node_type == "transfer".
        self.transfer_number = transfer_number
        self.escalation_target = escalation_target
    
    def __repr__(self):
        return f"FlowNode(name='{self.name}', type='{self.node_type}', intent='{self.intent}', next={self.next_nodes})"


class FlowBuilderUserWrapper(FrameProcessor):
    """Wrapper for user processor that intercepts TranscriptionFrames to update prompts"""
    
    def __init__(self, flow_builder: 'FlowBuilder', wrapped_user):
        super().__init__()
        self.flow_builder = flow_builder
        self.wrapped_user = wrapped_user
        self._setup_complete = False

        # Wire wrapped_user's output to this wrapper's downstream
        self.wrapped_user.push_frame = self.push_frame
    
    def __getattr__(self, name):
        """Proxy all attributes to wrapped user processor"""
        return getattr(self.wrapped_user, name)
    
    async def setup(self, setup):
        """Setup wrapper and forward to wrapped user processor"""
        await super().setup(setup)
        if hasattr(self.wrapped_user, 'setup'):
            await self.wrapped_user.setup(setup)
        self._setup_complete = True
        logger.info("✅ FlowBuilderUserWrapper setup complete")
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Intercept TranscriptionFrames to update prompt, then pass to wrapped user processor"""
        
        # Handle StartFrame
        if isinstance(frame, StartFrame) and direction == FrameDirection.DOWNSTREAM:
            # Mute STT for start node (similar to normal setup's MUTE_UNTIL_FIRST_BOT_COMPLETE strategy)
            if not self.flow_builder._greeting_sent:
                logger.info(f"🔇 Muting STT for start node '{self.flow_builder.start_node}' (matching normal setup behavior)")
                await self.push_frame(STTMuteFrame(mute=True), FrameDirection.DOWNSTREAM)
                self.flow_builder._stt_muted_for_start_node = True
            
            # 1. PUSH STARTFRAME DOWNSTREAM FIRST!
            # Critical so TTS/Assistant downstream initializes before we push speak frames.
            await super().process_frame(frame, direction)
            
            if self._setup_complete:
                await self.wrapped_user.process_frame(frame, direction)
            else:
                logger.warning("⚠️ Setup not complete yet, skipping wrapped_user processing of StartFrame")
            
            await self.push_frame(frame, direction)

            # 2. Execute initial node logic
            # Yield to event loop to allow StartFrame to propagate
            if not self.flow_builder._greeting_sent:
                logger.info(f"🎯 Pipeline started - executing initial node '{self.flow_builder.current_node}'")
                await asyncio.sleep(0.05) 
                
                await self.flow_builder.execute_node(self.flow_builder.current_node)
                self.flow_builder._greeting_sent = True
                logger.info(f"✅ Initial node execution complete")
            
            return
        
        # For SystemFrames, pass through
        if isinstance(frame, SystemFrame):
            await super().process_frame(frame, direction)
            if self._setup_complete:
                await self.wrapped_user.process_frame(frame, direction)
            await self.push_frame(frame, direction)
            return
        
        # Intercept TranscriptionFrames
        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            # Terminal node or hangup in progress: ignore user speech so no response is given after the terminate message
            node = self.flow_builder.nodes.get(self.flow_builder.current_node)
            if (node and node.is_terminal) or getattr(self.flow_builder, "_hangup_initiated", False):
                logger.info(
                    f"🔇 Ignoring user input in terminal node / during hangup: '{frame.text[:50]}...' - call will end after message, no response"
                )
                return

            self.flow_builder.last_user_input = frame.text
            logger.info(f"🎯 User in node '{self.flow_builder.current_node}': {frame.text}")
            
            # Ensure prompt is fresh
            await self.flow_builder._update_prompt_for_node()
            
            await super().process_frame(frame, direction)
            if self._setup_complete:
                await self.wrapped_user.process_frame(frame, direction)
            return
        
        # All other frames
        await super().process_frame(frame, direction)
        if self._setup_complete:
            await self.wrapped_user.process_frame(frame, direction)
        await self.push_frame(frame, direction)


class FlowBuilderAssistantWrapper(FrameProcessor):
    """Wrapper for assistant processor"""
    
    def __init__(self, flow_builder: 'FlowBuilder', wrapped_assistant):
        super().__init__()
        self.flow_builder = flow_builder
        self.wrapped_assistant = wrapped_assistant
        self._setup_complete = False
        self.wrapped_assistant.push_frame = self.push_frame
        self._processed_tts_frames = set()  # Track processed TTSSpeakFrames to prevent duplication
        self._pushed_tts_frames = set()  # Track TTSSpeakFrames that have been pushed to prevent re-pushing
    
    def __getattr__(self, name):
        return getattr(self.wrapped_assistant, name)
    
    async def setup(self, setup):
        await super().setup(setup)
        if hasattr(self.wrapped_assistant, 'setup'):
            await self.wrapped_assistant.setup(setup)
        self._setup_complete = True
        logger.info("✅ FlowBuilderAssistantWrapper setup complete")
    
    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        """Override push_frame to prevent duplicate TTSSpeakFrames from being pushed."""
        # If this is a TTSSpeakFrame, check if we've already pushed it
        if isinstance(frame, TTSSpeakFrame):
            frame_text = getattr(frame, 'text', '')
            frame_id = id(frame)
            frame_key = f"{frame_text}_{frame_id}"
            
            # If we've already pushed this frame, don't push it again
            if frame_key in self._pushed_tts_frames:
                logger.debug(f"🔄 Duplicate TTSSpeakFrame push blocked: '{frame_text[:50]}...'")
                return
            
            # Mark this frame as pushed
            self._pushed_tts_frames.add(frame_key)
            
            # Clean up old frame keys to prevent memory leak (keep last 100)
            if len(self._pushed_tts_frames) > 100:
                old_keys = list(self._pushed_tts_frames)
                self._pushed_tts_frames = set(old_keys[-50:])
        
        # Call parent push_frame to actually push the frame
        await super().push_frame(frame, direction)
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # Always call super().process_frame() first to handle StartFrame and other system frames
        # This ensures proper initialization and prevents StartFrame errors
        await super().process_frame(frame, direction)
        
        # For TTSSpeakFrame, bypass wrapped assistant to avoid duplication
        # TTSSpeakFrame has already been processed by TTS upstream in the pipeline
        # The wrapped assistant should not process TTSSpeakFrame as it would cause it to be spoken twice
        # Since assistant() is the last processor in the pipeline, we don't need to push the frame anywhere
        if isinstance(frame, TTSSpeakFrame):
            # Use frame text + id to create a unique identifier for deduplication
            frame_text = getattr(frame, 'text', '')
            frame_id = id(frame)
            frame_key = f"{frame_text}_{frame_id}"
            
            # If we've already processed this exact frame, skip it completely
            if frame_key in self._processed_tts_frames:
                logger.debug(f"🔄 Duplicate TTSSpeakFrame detected and skipped: '{frame_text[:50]}...'")
                return
            
            # Mark this frame as processed
            self._processed_tts_frames.add(frame_key)
            
            # Clean up old frame keys to prevent memory leak (keep last 100)
            if len(self._processed_tts_frames) > 100:
                # Remove oldest entries (simple approach: keep last 50)
                old_keys = list(self._processed_tts_frames)
                self._processed_tts_frames = set(old_keys[-50:])
            
            # Don't process through wrapped_assistant and don't push - frame has already been handled by TTS
            # Since we're the last processor, we can just return
            return
        
        # For all other frames, pass to wrapped assistant - it will handle processing and pushing
        # Since push_frame is redirected to this wrapper, frames will flow correctly
        if self._setup_complete:
            await self.wrapped_assistant.process_frame(frame, direction)
        else:
            # If setup not complete, just push the frame downstream
            await self.push_frame(frame, direction)


class FlowBuilder(FrameProcessor):
    """
    Flow builder that routes conversation through graph nodes.
    Supports 'conversational' nodes (LLM) and 'speak' nodes (Direct TTS).
    """
    
    def __init__(self, 
                 context,
                 context_aggregator,
                 global_prompt: str,
                 flow_config: Dict[str, Any],
                 llm_service=None,
                 tts_injector=None,
                 transport=None,
                 call_id: str = None):  # <--- NEW ARGUMENTS
        super().__init__()
        self.context = context
        self.context_aggregator = context_aggregator
        self.global_prompt = global_prompt
        self.flow_config = flow_config
        self.llm_service = llm_service
        self.tts_injector = tts_injector # <--- Store injector
        self.transport = transport  # <--- Store transport for hangup
        self.call_id = call_id  # <--- Store call_id for hangup
        
        self.nodes = self._parse_nodes(flow_config.get("nodes", {}))
        self.start_node = flow_config.get("start_node", "initial")
        self.current_node = self.start_node
        
        self.last_user_input = ""
        self.last_bot_response = ""
        self._greeting_sent = False
        self._user_wrapper = None
        self._assistant_wrapper = None
        self._hangup_initiated = False  # Flag to prevent multiple hangup attempts
        self._stt_muted_for_start_node = False  # Track if STT is muted for start_node execution
        self._in_llm_transition = False  # Track if we're executing during an LLM function call transition
        self._terminal_pending_hangup = False  # Track when we've reached a terminal node and should hang up after bot is done
        self._terminal_hangup_task: Optional[asyncio.Task] = None  # Delayed hangup task after bot stops speaking
        self._transfer_in_progress = False  # Set when a transfer node hands the call off; suppresses the terminal-hangup path so we don't drop the transferred call
        self._transfer_task: Optional[asyncio.Task] = None  # Background task that speaks the transfer line then performs the transfer
        # Latch: holds the node we most recently transitioned AWAY from. Used to ensure a single
        # visit to a node performs at most one *successful* transition, so duplicate/parallel
        # tool-calls in the same LLM turn can't fire the transition twice. Reset implicitly because
        # we compare against the live current_node, which changes on every successful transition.
        self._last_transitioned_from_node: Optional[str] = None
        
        logger.info(f"🎯 FlowBuilder initialized with {len(self.nodes)} nodes")
        
        if self.llm_service:
            self._register_transition_function()
        
        for node_name, node in self.nodes.items():
            intent_info = f" (intent: {node.intent})" if node.intent else ""
            logger.info(f"   📍 Node '{node_name}' [{node.node_type}]{intent_info} → {node.next_nodes}")
    
    def _parse_nodes(self, nodes_config: Dict) -> Dict[str, FlowNode]:
        """Parse node configuration into FlowNode objects
        
        Supports both old format (next_nodes as array) and new format (next_nodes as dict):
        - Old: "next_nodes": ["node1", "node2"]
        - New: "next_nodes": {"node1": "Description 1", "node2": "Description 2"}
        """
        nodes = {}
        for name, config in nodes_config.items():
            node_type = config.get("type", "conversational")
            text = config.get("text")
            # Both speak and transfer nodes use `text` for the line the bot says;
            # fall back to `prompt` so older configs keep working.
            if node_type in ("speak", "transfer") and not text:
                text = config.get("prompt", "")

            # Handle next_nodes: can be array (old format) or dict (new format)
            next_nodes_raw = config.get("next_nodes", [])
            next_nodes_list = []
            next_nodes_descriptions = {}
            
            if isinstance(next_nodes_raw, dict):
                # New format: {"node1": "Description 1", "node2": "Description 2"}
                next_nodes_list = list(next_nodes_raw.keys())
                next_nodes_descriptions = next_nodes_raw
            elif isinstance(next_nodes_raw, list):
                # Old format: ["node1", "node2"]
                next_nodes_list = next_nodes_raw
            elif next_nodes_raw:
                # Fallback: try to convert to list
                logger.warning(f"⚠️ Unexpected next_nodes format in node '{name}': {type(next_nodes_raw)}")
                next_nodes_list = []

            nodes[name] = FlowNode(
                name=name,
                prompt=config.get("prompt", ""),
                node_type=node_type,
                text=text,
                greeting=config.get("greeting"),
                next_nodes=next_nodes_list,
                next_nodes_descriptions=next_nodes_descriptions,
                intent=config.get("intent"),
                is_terminal=config.get("is_terminal", False),
                transfer_number=config.get("transfer_number"),
                escalation_target=config.get("escalation_target"),
            )
        return nodes

    async def execute_node(self, node_name: str):
        """
        Execute logic for entering a new node.
        """
        node = self.nodes.get(node_name)
        if not node:
            logger.error(f"❌ Cannot execute node '{node_name}': Not found")
            return

        self.current_node = node_name

        if node.node_type == "transfer":
            logger.info(f"📞 Executing TRANSFER node '{node_name}' → {node.transfer_number}")

            if not node.transfer_number:
                logger.error(
                    f"❌ Transfer node '{node_name}' has no transfer_number - cannot transfer"
                )
                return

            # Mark transfer in progress so the terminal-hangup path does NOT fire
            # when the bot stops speaking the announcement. The call must stay alive
            # for the telephony provider to bridge the transfer.
            self._transfer_in_progress = True

            # Mute STT before the announcement so the caller can't interrupt it.
            if self.tts_injector:
                await self.tts_injector.push_frame(STTMuteFrame(mute=True))
            elif self._assistant_wrapper:
                await self._assistant_wrapper.push_frame(STTMuteFrame(mute=True))

            # Speak the transfer announcement (e.g. "Transferring this call").
            if node.text:
                logger.info(f"🔈 Speaking transfer text: {node.text}")
                if self.tts_injector:
                    await self.tts_injector.push_frame(TTSSpeakFrame(text=node.text))
                    # Keep transcript aligned with what was actually spoken.
                    try:
                        self.context.add_message({"role": "assistant", "content": node.text})
                    except Exception as e:
                        logger.warning(f"⚠️ Could not add transfer text to context: {e}")
                elif self._assistant_wrapper:
                    await self._assistant_wrapper.push_frame(TTSSpeakFrame(text=node.text))

            # Wait for the announcement to finish, then perform the transfer.
            if self._transfer_task and not self._transfer_task.done():
                self._transfer_task.cancel()
            self._transfer_task = asyncio.create_task(self._wait_and_transfer(node))
            return

        if node.node_type == "speak":
            logger.info(f"🗣️ Executing SPEAK node '{node_name}'")
            
            # CRITICAL: Mute STT BEFORE speaking for terminal nodes to prevent interruptions
            # This ensures user cannot interrupt the terminal message at all
            if node.is_terminal:
                logger.info(f"🔇 Muting STT BEFORE terminal speak node '{node_name}' starts - no interruptions allowed")
                # Use tts_injector to push STTMuteFrame (same as TTSSpeakFrame) to ensure it propagates correctly
                # tts_injector is in the pipeline and has processed StartFrame, so it can push frames
                if self.tts_injector:
                    await self.tts_injector.push_frame(STTMuteFrame(mute=True))
                elif self._assistant_wrapper:
                    await self._assistant_wrapper.push_frame(STTMuteFrame(mute=True))
                else:
                    logger.warning("⚠️ No method available to push STTMuteFrame - interruption blocking may not work")
            
            if node.text:
                logger.info(f"🔈 Speaking text: {node.text}")
                
                # USE INJECTOR TO BYPASS LLM
                if self.tts_injector:
                    await self.tts_injector.push_frame(TTSSpeakFrame(text=node.text))

                    # Always add speak-node text to context so transcript stays aligned with TTS output.
                    # Guard against duplicates in case another path already appended the same assistant text.
                    try:
                        should_add_to_context = True
                        messages = getattr(self.context, "messages", None)
                        if isinstance(messages, list) and messages:
                            last_message = messages[-1]
                            if isinstance(last_message, dict):
                                last_role = str(last_message.get("role", "")).lower()
                                last_content = last_message.get("content", "")
                                if isinstance(last_content, str):
                                    if last_role == "assistant" and last_content.strip() == node.text.strip():
                                        should_add_to_context = False

                        if should_add_to_context:
                            self.context.add_message({"role": "assistant", "content": node.text})
                            logger.debug(
                                f"✅ Added speak text to context for transcript parity: {node.text[:50]}..."
                            )
                        else:
                            logger.debug(
                                f"⏭️ Skipping duplicate speak text context add: {node.text[:50]}..."
                            )
                    except Exception as e:
                        logger.warning(f"⚠️ Could not add speak text to context: {e}")
                
                # Fallback to assistant wrapper (likely will fail if LLM blocks, but safe backup)
                elif self._assistant_wrapper:
                    logger.warning("⚠️ TTS Injector missing, using assistant wrapper (may be blocked by LLM)")
                    await self._assistant_wrapper.push_frame(TTSSpeakFrame(text=node.text))
                else:
                    logger.warning("⚠️ No method available to push TTS frame")
            
            if node.next_nodes:
                next_node = node.next_nodes[0]
                logger.info(f"⏭️ Auto-transitioning from speak node to '{next_node}'")
                await asyncio.sleep(0.1)
                await self.execute_node(next_node)
            else:
                logger.info(f"⏹️ Speak node '{node_name}' is terminal")
                # For speak nodes with no next nodes, treat as terminal regardless of explicit flag.
                # We've already muted STT above (if is_terminal=True) to block interruptions.
                # Mark that we should hang up once the bot finishes speaking.
                logger.info(
                    f"📞 Terminal speak node '{node_name}' completed - scheduling hangup after bot finishes speaking "
                    f"(is_terminal={node.is_terminal})"
                )
                self._terminal_pending_hangup = True

                async def _wait_for_bot_and_hangup():
                    try:
                        # Wait for bot TTS/audio to fully finish using shared helper
                        from agents.utils.hangup_call import wait_for_bot_to_finish_speaking
                        await wait_for_bot_to_finish_speaking(
                            self.transport,
                            timeout=30.0,
                            confirmation_silence=0.3,
                            telephony_playback_buffer=0.3,
                            ignore_interruptions=True,
                        )
                    except Exception as e:
                        logger.error(f"❌ Error while waiting for bot to finish before hangup: {e}")
                    # Proceed to terminal hangup (idempotent via _hangup_initiated)
                    await self._handle_terminal_node()
                    self._terminal_pending_hangup = False

                # Cancel any existing terminal hangup task to avoid overlaps
                if self._terminal_hangup_task and not self._terminal_hangup_task.done():
                    self._terminal_hangup_task.cancel()
                self._terminal_hangup_task = asyncio.create_task(_wait_for_bot_and_hangup())
                
        else:
            logger.info(f"💭 Entering conversational node '{node_name}'")
            await self._update_prompt_for_node()
            # Note: For conversational nodes, we'll check is_terminal after LLM response ends

    async def _wait_and_transfer(self, node: 'FlowNode'):
        """Wait for the transfer announcement to finish, then hand the call off
        to the node's transfer_number via the shared provider transfer logic.

        The call is intentionally NOT hung up: the telephony provider owns the
        call once the transfer is bridged.
        """
        try:
            # Wait for the bot to finish speaking the announcement so the caller
            # actually hears it before we bridge the transfer.
            try:
                from agents.utils.hangup_call import wait_for_bot_to_finish_speaking
                await wait_for_bot_to_finish_speaking(
                    self.transport,
                    timeout=30.0,
                    confirmation_silence=0.3,
                    telephony_playback_buffer=0.3,
                    ignore_interruptions=True,
                )
            except Exception as e:
                logger.error(f"❌ Error waiting for bot to finish before transfer: {e}")

            if not self.llm_service:
                logger.error("❌ Cannot transfer: llm_service not available on FlowBuilder")
                return

            logger.info(
                f"📞 Performing transfer for node '{node.name}' to {node.transfer_number}"
            )
            from agents.services.function_registry import perform_transfer
            result = await perform_transfer(self.llm_service, node.transfer_number)

            if result and result.get("success"):
                logger.info(
                    f"✅ Transfer initiated to {node.transfer_number}: {result.get('message', '')}"
                )
            else:
                error = (result or {}).get("error", "unknown error")
                logger.error(f"❌ Transfer failed for node '{node.name}': {error}")
        except asyncio.CancelledError:
            logger.info("⏭️ Transfer task cancelled")
            raise
        except Exception as e:
            logger.error(f"❌ Error during transfer for node '{node.name}': {e}", exc_info=True)

    def _register_transition_function(self):
        flow_builder_instance = self
        
        async def handle_transition_to_node(params):
            try:
                arguments = getattr(params, "arguments", {}) or {}
                node_name = arguments.get("node_name")
                
                if not node_name:
                    await params.result_callback({"success": False, "error": "node_name required"})
                    return
                
                current_node_obj = flow_builder_instance.nodes.get(flow_builder_instance.current_node)
                is_valid = False
                if current_node_obj and node_name in current_node_obj.next_nodes:
                    is_valid = True
                
                if not is_valid:
                     logger.warning(f"⚠️ LLM tried invalid transition {flow_builder_instance.current_node} -> {node_name}")
                     # Format available nodes with descriptions if available
                     available_nodes = []
                     if current_node_obj:
                         if current_node_obj.next_nodes_descriptions:
                             for avail_node in current_node_obj.next_nodes:
                                 desc = current_node_obj.next_nodes_descriptions.get(avail_node, "")
                                 if desc:
                                     available_nodes.append(f"{avail_node} ({desc})")
                                 else:
                                     available_nodes.append(avail_node)
                         else:
                             available_nodes = current_node_obj.next_nodes
                     error_msg = f"Invalid transition. Available: {available_nodes}"
                     # If we've already reached (or are heading into) a terminal speak node, do NOT
                     # let an invalid/duplicate transition re-trigger the LLM. A re-run here would
                     # regenerate and re-speak the closing line on top of the injected TTS. For
                     # non-terminal nodes we keep the default (run_llm=True) so the LLM can read the
                     # error and self-correct.
                     suppress_rerun = (
                         flow_builder_instance._terminal_pending_hangup
                         or flow_builder_instance._hangup_initiated
                         or (
                             current_node_obj is not None
                             and current_node_obj.node_type == "speak"
                             and (current_node_obj.is_terminal or not current_node_obj.next_nodes)
                         )
                     )
                     invalid_props = (
                         FunctionCallResultProperties(run_llm=False) if suppress_rerun else None
                     )
                     await params.result_callback(
                        {"success": False, "error": error_msg},
                        properties=invalid_props,
                     )
                     return

                # Latch: allow only ONE successful transition per visit to the current node.
                # _last_transitioned_from_node holds the node we last left; if it already equals the
                # live current_node, this node has already transitioned during this visit, so this is
                # a duplicate (e.g. parallel tool-calls in the same turn). Swallow it and suppress the
                # LLM re-run so it can't re-speak/regenerate. This check sits AFTER validation, so a
                # genuinely failed transition never consumes the latch and can still be retried.
                source_node = flow_builder_instance.current_node
                if flow_builder_instance._last_transitioned_from_node == source_node:
                    logger.warning(
                        f"🔁 Ignoring duplicate transition from '{source_node}' → '{node_name}': "
                        f"node already transitioned during this visit"
                    )
                    await params.result_callback(
                        {"success": False, "error": "Transition already performed for this node."},
                        properties=FunctionCallResultProperties(run_llm=False),
                    )
                    return

                logger.info(f"🔀 LLM requested transition: '{source_node}' → '{node_name}'")
                # Record that we are leaving this node BEFORE executing, so a concurrent duplicate
                # tool-call observes the latch as set (execute_node will move current_node to target).
                flow_builder_instance._last_transitioned_from_node = source_node
                # Set flag to indicate we're in an LLM-triggered transition
                flow_builder_instance._in_llm_transition = True
                try:
                    await flow_builder_instance.execute_node(node_name)
                finally:
                    flow_builder_instance._in_llm_transition = False
                
                # Build result payload
                result_payload = {
                    "success": True,
                    "message": f"Transitioned to node '{node_name}'",
                    "current_node": flow_builder_instance.current_node,
                }

                # For terminal speak nodes (like final closing), we do NOT want the LLM
                # to continue generating more text after the function call. The speak
                # node already injects the final TTS, and letting the LLM run again
                # causes the closing line to be spoken twice.
                target_node = flow_builder_instance.nodes.get(node_name)
                properties = None
                if target_node and target_node.node_type == "speak" and (
                    target_node.is_terminal or not target_node.next_nodes
                ):
                    properties = FunctionCallResultProperties(run_llm=False)
                    logger.info(
                        f"🛑 Suppressing post-function LLM run for terminal speak node '{node_name}' "
                        f"(is_terminal={target_node.is_terminal}, next_nodes={target_node.next_nodes})"
                    )
                
                await params.result_callback(result_payload, properties=properties)
                
            except Exception as e:
                logger.error(f"❌ Error in transition_to_node: {e}", exc_info=True)
                await params.result_callback({"success": False, "error": str(e)})
        
        self.llm_service.register_function("transition_to_node", handle_transition_to_node)
        logger.info("✅ Registered transition_to_node function tool")
    
    def get_initial_greeting(self) -> Optional[str]:
        node = self.nodes.get(self.current_node)
        return node.greeting if node else None
    
    def user(self):
        if self._user_wrapper is None:
            wrapped_user = self.context_aggregator.user()
            self._user_wrapper = FlowBuilderUserWrapper(self, wrapped_user)
        return self._user_wrapper
    
    def assistant(self):
        if self._assistant_wrapper is None:
            wrapped_assistant = self.context_aggregator.assistant()
            self._assistant_wrapper = FlowBuilderAssistantWrapper(self, wrapped_assistant)
        return self._assistant_wrapper
    
    async def setup(self, setup):
        await super().setup(setup)
        if hasattr(self.context_aggregator, 'setup'):
            await self.context_aggregator.setup(setup)
        
        # Setup wrappers
        if self._user_wrapper: await self._user_wrapper.setup(setup)
        if self._assistant_wrapper: await self._assistant_wrapper.setup(setup)
        
        logger.info("✅ FlowBuilder setup complete")
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # If we've already reached a terminal node or hangup is pending, suppress any further
        # LLM-generated spoken text so that the final message ALWAYS comes from the terminal
        # speak node (or existing audio), not from the LLM/global prompt.
        #
        # This ensures end-of-call speech is single-sourced and prevents the LLM from
        # re-saying goodbye/thank-you lines after a terminal speak node has been triggered.
        if isinstance(frame, LLMTextFrame) and direction == FrameDirection.DOWNSTREAM:
            node = self.nodes.get(self.current_node)
            if not self._transfer_in_progress and (
                self._hangup_initiated
                or self._terminal_pending_hangup
                or (node and (node.is_terminal or not node.next_nodes))
            ):
                logger.info(
                    "🛑 Suppressing LLMTextFrame in terminal/hangup state - "
                    "end-of-call speech is handled by terminal speak node / existing audio"
                )
                return

        # Intercept LLMFullResponseEndFrame to check if current node is terminal
        if isinstance(frame, LLMFullResponseEndFrame) and direction == FrameDirection.DOWNSTREAM:
            node = self.nodes.get(self.current_node)
            # Treat as terminal if explicitly marked OR has no next_nodes (natural end of flow).
            # Skip while a transfer is in progress: the call is being handed off, not ended.
            if not self._transfer_in_progress and node and (node.is_terminal or not node.next_nodes):
                logger.info(f"🏁 Conversational terminal-like node '{self.current_node}' completed - muting STT immediately (is_terminal={node.is_terminal}, next_nodes={node.next_nodes})")
                # CRITICAL: Mute STT immediately for terminal nodes to prevent user input/interruptions
                # This ensures that:
                # 1. No new user audio is processed by STT
                # 2. No transcriptions are generated from user speech
                # 3. Bot can complete speaking without being interrupted by new user input
                # 4. Call will hangup cleanly after bot finishes speaking
                # Note: User speech may still be detected by VAD during TTS playback, but since
                # STT is muted, no transcriptions will be generated and no new conversation will start.
                logger.info(f"🔇 Muting STT for terminal node '{self.current_node}' - no user input/interruptions allowed")
                await self.push_frame(STTMuteFrame(mute=True), FrameDirection.DOWNSTREAM)
                # Mark that we should hang up once the bot finishes speaking (BotStoppedSpeakingFrame).
                logger.info(f"📞 Terminal conversational node '{self.current_node}' completed - will hangup after bot finishes speaking via audio pipeline")
                self._terminal_pending_hangup = True
        
        # Track bot speaking state from audio pipeline (do NOT rely on TTS frames).
        # We intentionally do NOT restrict by direction here because Bot* frames can
        # travel both upstream and downstream depending on transport.
        if isinstance(frame, BotStartedSpeakingFrame):
            # If a delayed terminal hangup was scheduled, cancel it because bot started speaking again
            if self._terminal_hangup_task and not self._terminal_hangup_task.done():
                logger.info("🔁 Bot started speaking again - cancelling pending terminal hangup")
                self._terminal_hangup_task.cancel()
                self._terminal_hangup_task = None
        
        if isinstance(frame, BotStoppedSpeakingFrame):
            logger.debug(
                f"🎙️ FlowBuilder saw BotStoppedSpeakingFrame (current_node={self.current_node}, "
                f"terminal_pending={self._terminal_pending_hangup}, hangup_initiated={self._hangup_initiated})"
            )

            # Defensive: if we're currently on a terminal node but the pending flag
            # was not set for some reason, set it now so hangup logic still runs.
            # Never do this for a transfer in progress — that call is being handed off.
            node = self.nodes.get(self.current_node)
            if (
                node
                and (node.is_terminal or not node.next_nodes)
                and not self._terminal_pending_hangup
                and not self._hangup_initiated
                and not self._transfer_in_progress
            ):
                logger.info(
                    "📞 BotStoppedSpeakingFrame received in terminal node but "
                    "_terminal_pending_hangup was False - enabling terminal hangup defensively"
                )
                self._terminal_pending_hangup = True

            # If we're in a terminal node, hang up only AFTER bot finishes speaking.
            # A transfer in progress suppresses hangup so we don't drop the handed-off call.
            if self._terminal_pending_hangup and not self._hangup_initiated and not self._transfer_in_progress:
                logger.info("📞 Bot stopped speaking in terminal node - scheduling delayed hangup (1s grace)")
                
                async def _delayed_terminal_hangup():
                    try:
                        # Wait 1 second to see if bot starts speaking again (multi-part end message)
                        await asyncio.sleep(1.0)
                        # If no new BotStartedSpeakingFrame occurred (task not cancelled), proceed with hangup
                        logger.info("✅ Bot remained silent after terminal message grace period - proceeding to hangup")
                        await self._handle_terminal_node()
                        # After hangup attempt, clear pending flag
                        self._terminal_pending_hangup = False
                    except asyncio.CancelledError:
                        logger.info("⏭️ Delayed terminal hangup task cancelled due to bot speaking again")
                    except Exception as e:
                        logger.error(f"❌ Error in _delayed_terminal_hangup: {e}")
                
                # Cancel any existing delayed hangup task before scheduling a new one
                if self._terminal_hangup_task and not self._terminal_hangup_task.done():
                    self._terminal_hangup_task.cancel()
                
                self._terminal_hangup_task = asyncio.create_task(_delayed_terminal_hangup())
            
            # Unmute STT after start_node completes (when bot finishes speaking the first message)
            # This mirrors the behavior in normal flow where STT is muted until first bot message completes
            if self._stt_muted_for_start_node and self._greeting_sent:
                # Add a small buffer delay to account for telephony playback delay
                # This ensures audio has finished playing before unmuting STT
                async def _unmute_after_buffer():
                    await asyncio.sleep(2.0)  # Wait 2 seconds for telephony to finish playing
                    logger.info(f"🔊 Unmuting STT after start_node '{self.start_node}' completed")
                    await self.push_frame(STTMuteFrame(mute=False), FrameDirection.DOWNSTREAM)
                    self._stt_muted_for_start_node = False
                
                # Schedule unmute in background to not block frame processing
                asyncio.create_task(_unmute_after_buffer())
        
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
    
    async def _update_prompt_for_node(self):
        node = self.nodes.get(self.current_node)
        if not node:
            logger.warning(f"⚠️ Node '{self.current_node}' not found")
            return

        next_nodes_info = ""
        if node.next_nodes and not node.is_terminal:
            # Build next nodes list with descriptions if available
            if node.next_nodes_descriptions:
                # New format: show descriptions
                next_nodes_list = []
                for node_name in node.next_nodes:
                    description = node.next_nodes_descriptions.get(node_name, "")
                    if description:
                        next_nodes_list.append(f"'{node_name}' ({description})")
                    else:
                        next_nodes_list.append(f"'{node_name}'")
                next_nodes_str = ", ".join(next_nodes_list)
            else:
                # Old format: just node names
                next_nodes_str = ", ".join([f"'{n}'" for n in node.next_nodes])
            
            next_nodes_info = f"\n\n### Available Next Steps:\nCall 'transition_to_node' with node_name. Available: {next_nodes_str}."
        
        combined_prompt = f"{self.global_prompt}\n\n### Current Task:\n{node.prompt}{next_nodes_info}"
        
        if hasattr(self.context, "system_message"):
            # Google Gemini context uses system_message for system_instruction.
            self.context.system_message = combined_prompt
            logger.info(f"✅ Prompt updated for node '{self.current_node}'")
            return

        if hasattr(self.context, "system"):
            # Anthropic/AWS Bedrock contexts store system prompt separately.
            self.context.system = combined_prompt
            logger.info(f"✅ Prompt updated for node '{self.current_node}'")
            return

        if self.context.messages:
            first_message = self.context.messages[0]
            if isinstance(first_message, dict) and first_message.get("role") == "system":
                first_message["content"] = combined_prompt
            else:
                self.context.messages.insert(0, {"role": "system", "content": combined_prompt})
        else:
            self.context.messages.insert(0, {"role": "system", "content": combined_prompt})

        logger.info(f"✅ Prompt updated for node '{self.current_node}'")
    
    async def _handle_terminal_node(self):
        """Handle terminal node by hanging up the call after bot finishes speaking."""
        try:
            # Prevent multiple hangup attempts
            if self._hangup_initiated:
                logger.warning("🔄 Hangup already initiated, skipping duplicate request")
                return
            
            if not self.call_id:
                logger.error("❌ Cannot hangup: call_id not available")
                return
            
            if not self.transport:
                logger.error("❌ Cannot hangup: transport not available")
                return
            
            # Set flag to prevent duplicate hangup attempts
            self._hangup_initiated = True
            
            logger.info(f"📞 Terminal node reached - initiating hangup for call: {self.call_id}")
            
            # Import hangup_call helper (we already waited for bot using Bot* frames and the 1s grace period)
            from agents.utils.hangup_call import SANCallDisconnect
            
            # Get provider from transport if available, with sensible fallbacks
            provider = None
            if hasattr(self.transport, '_call_info'):
                call_info = getattr(self.transport, '_call_info', {}) or {}
                provider = call_info.get("provider")
                logger.info(f"📞 Using provider from _call_info for hangup: {provider}")

            # Fallback: infer provider from transport characteristics when not explicitly set
            if provider is None:
                transport_type = type(self.transport).__name__
                has_san_audio_handler = hasattr(self.transport, '_san_audio_handler') and getattr(self.transport, '_san_audio_handler', None) is not None
                has_audio_pipeline = hasattr(self.transport, '_audio_pipeline') and getattr(self.transport, '_audio_pipeline', None) is not None

                if has_audio_pipeline:
                    # Telephony via Asterisk/Ozonetel audio pipeline → provider 8
                    provider = 8
                    logger.info("📞 Inferred provider 8 (Asterisk/Ozonetel) for hangup based on _audio_pipeline")
                elif has_san_audio_handler:
                    # SAN telephony integration → provider 3
                    provider = 3
                    logger.info("📞 Inferred provider 3 (SAN) for hangup based on _san_audio_handler")
                else:
                    # Safe default: keep 3 (matches legacy behavior and SAN default)
                    provider = 3
                    logger.info(f"📞 Provider not set on transport, defaulting to provider {provider} for hangup")
            
            # Disconnect without sending another goodbye (terminal message already sent)
            logger.info(f"📞 Disconnecting call: {self.call_id} from terminal node (goodbye message already sent)")

            # Provider 10 (Twilio WebSocket): use Twilio REST API for hangup
            if provider == 10:
                try:
                    await self._hangup_twilio_call()
                    logger.info(f"✅ Twilio call hung up successfully: {self.call_id}")
                except Exception as twilio_err:
                    logger.error(f"❌ Failed to hangup Twilio call: {twilio_err}")
                    self._hangup_initiated = False
                return

            disconnect_instance = SANCallDisconnect(provider=provider)
            # Call disconnect directly with wait_for_bot=False (we already ensured bot finished speaking)
            result = await disconnect_instance.disconnect_call(
                call_id=self.call_id,
                transport=self.transport,
                wait_for_bot=False  # Already waited, just disconnect now
            )
            
            if result.get("success"):
                logger.info(f"✅ Call hung up successfully: {result.get('message', '')}")
            elif result.get("cancelled"):
                logger.info(f"ℹ️ Hangup cancelled: {result.get('message', '')}")
                # Reset flag if cancelled so it can be retried if needed
                self._hangup_initiated = False
            else:
                logger.error(f"❌ Failed to hangup call: {result.get('error', 'Unknown error')}")
                # Reset flag on error so it can be retried if needed
                self._hangup_initiated = False
                
        except Exception as e:
            logger.error(f"❌ Error handling terminal node hangup: {e}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
            # Reset flag on exception so it can be retried if needed
            self._hangup_initiated = False

    async def _hangup_twilio_call(self):
        """Hang up a Twilio WebSocket call (provider 10) via REST API."""
        import aiohttp

        call_info = getattr(self.transport, '_call_info', {}) or {}
        call_sid = call_info.get("call_sid") or self.call_id
        account_sid = call_info.get("twilio_account_sid", "")
        auth_token = call_info.get("twilio_auth_token", "")

        if not call_sid or not account_sid or not auth_token:
            logger.warning("Cannot hang up Twilio call: missing call_sid or Twilio payload credentials")
            return

        endpoint = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls/{call_sid}.json"
        auth = aiohttp.BasicAuth(account_sid, auth_token)

        async with aiohttp.ClientSession() as session:
            async with session.post(endpoint, auth=auth, data={"Status": "completed"}) as resp:
                if resp.status == 200:
                    logger.info(f"Twilio call {call_sid} terminated via REST API")
                elif resp.status == 404:
                    logger.debug(f"Twilio call {call_sid} already ended (404)")
                else:
                    error_text = await resp.text()
                    logger.error(f"Failed to terminate Twilio call {call_sid}: {resp.status} - {error_text}")