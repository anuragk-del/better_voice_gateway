import asyncio
import aiohttp
import copy
import json
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone, timedelta
from loguru import logger

from unleashx.services.openai.llm import OpenAILLMService
from unleashx.services.llm_service import FunctionCallParams


class VLLMService(OpenAILLMService):

    def __init__(
        self,
        *,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "dummy",
        **kwargs
    ):

        super().__init__(model=model, base_url=base_url, api_key=api_key, **kwargs)
        
        # Store function configurations for dynamic API calls
        self._function_configs: Dict[str, Dict[str, Any]] = {}
        
        # Store internal function handlers
        self._internal_functions: Dict[str, callable] = {
            "count_digits": self.handle_count_digits,
            "transfer_call": self.handle_transfer_call,
            "hangup_call": self.handle_hangup_call,
        }
        
        # Register the universal external API handler
        self.register_function(None, self._handle_external_api_call)
        
        logger.info(f"Initialized vLLM service with model: {model} at {base_url}")

    def create_client(self, base_url=None, **kwargs):

        logger.debug(f"Creating vLLM client with api {base_url}")
        return super().create_client(base_url=base_url, **kwargs)

    @property
    def supports_universal_context(self) -> bool:

        return True

    def register_function_config(self, function_name: str, config: Dict[str, Any]):

        self._function_configs[function_name] = config
        logger.info(f"Registered function config for: {function_name}")

    def _process_dynamic_placeholders(self, template: Any, arguments: Dict[str, Any], transport=None) -> Any:

        if isinstance(template, str):
            return self._process_string_placeholders(template, arguments, transport)
        elif isinstance(template, dict):
            return self._process_dict_placeholders(template, arguments, transport)
        elif isinstance(template, list):
            return [self._process_dynamic_placeholders(item, arguments, transport) for item in template]
        else:
            return template

    def _process_string_placeholders(self, template: str, arguments: Dict[str, Any], transport=None) -> str:
        """Process dynamic placeholders in string templates.
        
        Args:
            template: The template string containing placeholders
            arguments: Function call arguments from LLM
            transport: Transport object to access call information
            
        Returns:
            Processed template with dynamic placeholders replaced
        """
        if not template:
            return template
            
        processed = template
        
        # Process {{today}} placeholder - current date in YYYY-MM-DD format
        if "{{today}}" in processed:
            today_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            processed = processed.replace("{{today}}", today_date)
            logger.debug(f"Replaced {{{{today}}}} with: {today_date}")
        
        # Process {{yesterday}} placeholder - yesterday's date in YYYY-MM-DD format
        if "{{yesterday}}" in processed:
            yesterday_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
            processed = processed.replace("{{yesterday}}", yesterday_date)
            logger.debug(f"Replaced {{{{yesterday}}}} with: {yesterday_date}")
        
        # Process {{caller_number}} placeholder - caller's phone number from transport
        if "{{caller_number}}" in processed and transport:
            try:
                call_info = getattr(transport, '_call_info', {})
                caller_number = call_info.get('callerId', '')
                if caller_number:
                    processed = processed.replace("{{caller_number}}", caller_number)
                    logger.debug(f"Replaced {{{{caller_number}}}} with: {caller_number}")
                else:
                    logger.warning("{{caller_number}} placeholder found but no callerId in call_info")
            except Exception as e:
                logger.error(f"Error processing {{{{caller_number}}}} placeholder: {e}")
        
        # Process regular argument placeholders (e.g., {{id_number}})
        for key, value in arguments.items():
            placeholder = f"{{{{{key}}}}}"
            if placeholder in processed:
                processed = processed.replace(placeholder, str(value))
                logger.debug(f"Replaced {placeholder} with: {value}")
        
        return processed

    def _process_dict_placeholders(self, template: dict, arguments: Dict[str, Any], transport=None) -> dict:
        """Process dynamic placeholders in dictionary templates recursively.
        
        Args:
            template: The template dict containing placeholders
            arguments: Function call arguments from LLM
            transport: Transport object to access call information
            
        Returns:
            Processed template with dynamic placeholders replaced
        """
        processed = copy.deepcopy(template)
        
        for key, value in processed.items():
            if isinstance(value, str):
                processed[key] = self._process_string_placeholders(value, arguments, transport)
            elif isinstance(value, dict):
                processed[key] = self._process_dict_placeholders(value, arguments, transport)
            elif isinstance(value, list):
                processed[key] = [self._process_dynamic_placeholders(item, arguments, transport) for item in value]
        
        return processed

    def _enhance_function_description(self, description: str, config: Dict[str, Any]) -> str:
        """Enhance function description with information about available dynamic placeholders.
        
        Args:
            description: Original function description
            config: Function configuration
            
        Returns:
            Enhanced description with placeholder information
        """
        enhanced = description
        
        # Check if the function uses any dynamic placeholders
        dynamic_placeholders = []
        
        # Check custom_body for placeholders
        custom_body = str(config.get("custom_body", ""))
        if "{{today}}" in custom_body:
            dynamic_placeholders.append("{{today}} - current date in YYYY-MM-DD format")
        if "{{yesterday}}" in custom_body:
            dynamic_placeholders.append("{{yesterday}} - yesterday's date in YYYY-MM-DD format")
        if "{{caller_number}}" in custom_body:
            dynamic_placeholders.append("{{caller_number}} - caller's phone number")
        
        # Check query_params for placeholders
        query_params = config.get("query_params", {})
        if query_params:
            for value in query_params.values():
                if isinstance(value, str):
                    if "{{today}}" in value:
                        dynamic_placeholders.append("{{today}} - current date in YYYY-MM-DD format")
                    if "{{yesterday}}" in value:
                        dynamic_placeholders.append("{{yesterday}} - yesterday's date in YYYY-MM-DD format")
                    if "{{caller_number}}" in value:
                        dynamic_placeholders.append("{{caller_number}} - caller's phone number")
        
        # Add placeholder information to description if any are found
        if dynamic_placeholders:
            # Remove duplicates while preserving order
            unique_placeholders = []
            for placeholder in dynamic_placeholders:
                if placeholder not in unique_placeholders:
                    unique_placeholders.append(placeholder)
            
            enhanced += f" (Available dynamic placeholders: {', '.join(unique_placeholders)})"
        
        return enhanced

    async def _handle_external_api_call(self, params: FunctionCallParams):
        """Universal handler for external API calls based on function configuration.
        
        Args:
            params: Function call parameters containing function name and arguments.
        """
        function_name = params.function_name
        arguments = params.arguments
        
        # Check if we have a configuration for this function
        if function_name not in self._function_configs:
            # Check if it's an internal function
            if function_name in self._internal_functions:
                handler = self._internal_functions[function_name]
                await handler(params)
                return
            
            await params.result_callback(f"Error: No configuration found for function '{function_name}'")
            return
        
        config = self._function_configs[function_name]
        
        try:
            # Extract configuration parameters
            url = config.get("url")
            method = config.get("method", "GET").upper()
            headers = config.get("headers", {})
            body_format = config.get("body_format", "json")
            custom_body = config.get("custom_body")
            query_params = config.get("query_params", {})
            timeout = config.get("timeout", 30.0)
            
            # Prepare request parameters
            request_params = {"timeout": aiohttp.ClientTimeout(total=timeout)}
            
            # Get transport reference for dynamic placeholders
            transport = getattr(self, '_transport', None)
            
            if transport:
                logger.debug(f"Transport has _call_info: {hasattr(transport, '_call_info')}")
                call_info = getattr(transport, '_call_info', {})
                logger.debug(f"Call info content: {call_info}")
            else:
                logger.debug(f"No transport available for function {function_name}")
            
            # Handle query parameters
            if query_params:
                processed_query_params = {}
                for key, value in query_params.items():
                    if isinstance(value, str) and "{{" in value and "}}" in value:
                        # Process dynamic placeholders first, then regular arguments
                        processed_value = self._process_string_placeholders(value, arguments, transport)
                        processed_query_params[key] = processed_value
                    else:
                        processed_query_params[key] = value
                request_params["params"] = processed_query_params
            
            # Handle request body
            if method in ["POST", "PUT", "PATCH"]:
                if custom_body:
                    # Process dynamic placeholders in custom body
                    if isinstance(custom_body, str):
                        body = self._process_string_placeholders(custom_body, arguments, transport)
                        
                        if body_format == "json":
                            try:
                                request_params["json"] = json.loads(body)
                            except json.JSONDecodeError:
                                request_params["data"] = body
                        else:
                            request_params["data"] = body
                    elif isinstance(custom_body, dict):
                        body = self._process_dict_placeholders(custom_body, arguments, transport)
                        request_params["json"] = body
                else:
                    # Use arguments directly as JSON body
                    request_params["json"] = arguments
            
            # Make the API call
            logger.info(f"Making {method} request to {url}")
            logger.debug(f"Request params: {request_params}")
            
            async with aiohttp.ClientSession() as session:
                async with session.request(method, url, headers=headers, **request_params) as response:
                    response_text = await response.text()
                    
                    if response.status == 200:
                        try:
                            response_data = json.loads(response_text)
                            result = f"API call successful: {json.dumps(response_data, indent=2)}"
                        except json.JSONDecodeError:
                            result = f"API call successful: {response_text}"
                    else:
                        result = f"API call failed with status {response.status}: {response_text}"
                    
                    await params.result_callback(result)
                    
        except Exception as e:
            logger.error(f"Error in external API call for {function_name}: {e}")
            await params.result_callback(f"Error calling external API: {str(e)}")

    async def handle_count_digits(self, params: FunctionCallParams):
        """Internal function handler for counting digits in text.
        
        This function counts actual digits in the text, and also supports
        converting number words (e.g., "one", "two", "three") to digits.
        
        Args:
            params: Function call parameters containing the text to analyze.
        """
        text = params.arguments.get("text", "")
        
        # Convert words to numbers
        digit_count = self._convert_and_count_digits(text)
        
        result = {
            "text": text,
            "digit_count": digit_count,
            "is_valid_id": digit_count == 13  # Example: 13-digit ID validation
        }
        
        logger.info(f"Count digits: '{text}' -> {digit_count} digits")
        await params.result_callback(result)

    def _convert_and_count_digits(self, text: str) -> int:
        """Convert words to numbers and count total digits.
        
        Args:
            text: The text to process
            
        Returns:
            The count of digits (including converted word numbers)
        """
        import re
        
        # Word to number mapping
        word_to_num = {
            'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
            'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'
        }
        
        # Convert text to lowercase for matching
        text_lower = text.lower()
        
        # Replace word numbers with digits
        for word, digit in word_to_num.items():
            text_lower = re.sub(r'\b' + word + r'\b', digit, text_lower)
        
        # Count all digits in the resulting string
        digit_count = len([char for char in text_lower if char.isdigit()])
        
        return digit_count

    async def handle_transfer_call(self, params: FunctionCallParams):
        """Internal function to transfer the call to another number.
        
        Args:
            params: Function call parameters containing transfer_to number.
        """
        try:
            transfer_to = params.arguments.get("transfer_to", "")
            
            # Get the transport from context if available
            transport = getattr(self, '_transport', None)
            if not transport:
                logger.error("Transport not available for transfer call")
                await params.result_callback({
                    "error": "Transport not available for transfer",
                    "success": False
                })
                return
            
            # Get call information from stored transport data
            call_info = getattr(transport, '_call_info', {})
            logger.info(f"Retrieved call info from transport for transfer: {call_info}")
            
            call_id = call_info.get('callId', '')
            stream_id = call_info.get('streamId', '')
            channel = call_info.get('channelId', '')
            
            logger.info(f"Extracted values for transfer - callId: '{call_id}', streamId: '{stream_id}', channelId: '{channel}'")
            
            if not call_id or not stream_id or not channel:
                logger.error(f"Missing call information for transfer. Call info: {call_info}")
                await params.result_callback({
                    "error": "Missing call information for transfer",
                    "success": False,
                    "call_info": call_info
                })
                return
            
            logger.info(f"Using stored call info for transfer: callId={call_id}, streamId={stream_id}, channelId={channel}")
            
            # Wait 5 seconds for assistant to complete speaking before transfer
            logger.info(f"⏳ Waiting 5 seconds for assistant to complete speaking before transfer...")
            await asyncio.sleep(5.0)
            logger.info(f"⏳ Transfer delay completed, proceeding with transfer")
            
            # Create transfer trigger with new structure
            transfer_data = {
                "callId": call_id,
                "channelId": channel,
                "event": "transfer-call",
                "streamId": stream_id,
                "transfer_to": transfer_to
            }
            
            # Send the transfer trigger
            await transport.send_trigger(transfer_data)
            
            result = {
                "success": True,
                "transfer_to": transfer_to,
                "call_id": call_id,
                "message": f"Call transferred to {transfer_to}"
            }
            
            logger.info(f"vLLM: Transfer call initiated to {transfer_to} for call {call_id}")
            await params.result_callback(result)
            
        except Exception as e:
            logger.error(f"Error in transfer_call function: {e}")
            await params.result_callback({
                "error": f"Failed to transfer call: {str(e)}",
                "success": False
            })

    async def handle_hangup_call(self, params: FunctionCallParams):
        """Internal function to hangup the call.
        
        Args:
            params: Function call parameters (no specific arguments needed).
        """
        try:
            # Get the transport from context if available
            transport = getattr(self, '_transport', None)
            if not transport:
                logger.error("Transport not available for hangup call")
                await params.result_callback({
                    "error": "Transport not available for hangup",
                    "success": False
                })
                return
            
            # Get call information from stored transport data
            call_info = getattr(transport, '_call_info', {})
            logger.info(f"Retrieved call info from transport: {call_info}")
            
            call_id = call_info.get('callId', '')
            stream_id = call_info.get('streamId', '')
            channel = call_info.get('channelId', '')
            
            logger.info(f"Extracted values - callId: '{call_id}', streamId: '{stream_id}', channelId: '{channel}'")
            
            if not call_id or not stream_id or not channel:
                logger.error(f"Missing call information for hangup. Call info: {call_info}")
                await params.result_callback({
                    "error": "Missing call information for hangup",
                    "success": False,
                    "call_info": call_info
                })
                return
            
            logger.info(f"Using stored call info for hangup: callId={call_id}, streamId={stream_id}, channelId={channel}")
            
            # Wait 5 seconds for assistant to complete speaking before hangup
            logger.info(f"⏳ Waiting 5 seconds for assistant to complete speaking before hangup...")
            await asyncio.sleep(5.0)
            logger.info(f"⏳ Hangup delay completed, proceeding with hangup")
            
            # Create hangup trigger
            hangup_data = {
                "callId": call_id,
                "channelId": channel,
                "event": "hangup-call",
                "streamId": stream_id
            }
            
            # Send the hangup trigger
            await transport.send_trigger(hangup_data)
            
            result = {
                "success": True,
                "call_id": call_id,
                "message": "Call hung up successfully"
            }
            
            logger.info(f"vLLM: Hangup call initiated for call {call_id}")
            await params.result_callback(result)
            
        except Exception as e:
            logger.error(f"Error in hangup_call function: {e}")
            await params.result_callback({
                "error": f"Failed to hangup call: {str(e)}",
                "success": False
            })

    def get_function_tools(self) -> List[Dict[str, Any]]:
        """Get the list of function tools in OpenAI format for all registered functions.
        
        Returns:
            List of function tool definitions in OpenAI format.
        """
        tools = []
        
        # Add tools for configured external functions
        for function_name, config in self._function_configs.items():
            tool = {
                "type": "function",
                "function": {
                    "name": function_name,
                    "description": self._enhance_function_description(
                        config.get("description", f"Call external API for {function_name}"),
                        config
                    ),
                    "parameters": config.get("parameters", {
                        "type": "object",
                        "properties": {},
                        "required": []
                    })
                }
            }
            tools.append(tool)
        
        # Add internal function tools
        internal_tools = [
            {
                "type": "function",
                "function": {
                    "name": "count_digits",
                    "description": "Count the number of digits in a text string (including word numbers like 'one', 'two', etc.)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "The text to count digits in"
                            }
                        },
                        "required": ["text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "transfer_call",
                    "description": "Transfer the call to another number",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "transfer_to": {
                                "type": "string",
                                "description": "The number to transfer the call to"
                            }
                        },
                        "required": ["transfer_to"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "hangup_call",
                    "description": "Hang up the current call",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
        ]
        tools.extend(internal_tools)
        
        return tools

    def set_transport(self, transport):
        """Set the transport object for accessing call information.
        
        Args:
            transport: The transport object containing call info.
        """
        self._transport = transport
        logger.debug("Transport set for vLLM service")

