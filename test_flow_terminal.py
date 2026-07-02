#!/usr/bin/env python3
"""Simple terminal-based test for flow builder using microphone"""

import asyncio
import websockets
import websockets.exceptions
import json
import pyaudio
import sys
from typing import Optional

# Audio settings
SAMPLE_RATE = 16000
CHUNK_SIZE = 4096  # Smaller chunks for smoother audio (was 8192)
CHANNELS = 1
FORMAT = pyaudio.paInt16

class FlowTester:
    def __init__(self, ws_url: str = "ws://localhost:8000/ws"):
        self.ws_url = ws_url
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.audio = pyaudio.PyAudio()
        self.stream_in = None
        self.stream_out = None
        self.running = False
        
    async def connect(self):
        """Connect to WebSocket and send config"""
        print(f"🔌 Connecting to {self.ws_url}...")
        self.websocket = await websockets.connect(self.ws_url)
        print("✅ Connected!")
        
        # Send flow config
        flow_config = {
            "start_node": "greeting",
            "routing_strategy": "keyword",
            "nodes": {
                "greeting": {
                    "prompt": "Greet the user warmly and ask how you can help them today.",
                    "next_nodes": ["understand_intent"]
                },
                "understand_intent": {
                    "prompt": "Listen carefully to what the user wants. Ask clarifying questions if needed.",
                    "next_nodes": ["check_balance", "transfer_money", "general_help"]
                },
                "check_balance": {
                    "prompt": "Help the user check their account balance. Be specific and clear.",
                    "next_nodes": ["anything_else", "end"]
                },
                "transfer_money": {
                    "prompt": "Guide the user through transferring money. Confirm all details before proceeding.",
                    "next_nodes": ["confirm_transfer", "cancel", "end"]
                },
                "general_help": {
                    "prompt": "Provide general help and information about banking services.",
                    "next_nodes": ["understand_intent", "end"]
                },
                "anything_else": {
                    "prompt": "Ask if there's anything else you can help with.",
                    "next_nodes": ["understand_intent", "end"]
                },
                "end": {
                    "prompt": "Thank the user and end the conversation gracefully.",
                    "is_terminal": True,
                    "next_nodes": []
                }
            }
        }
        
        config = {
            "type": "config",
            "config": {
                "flow": flow_config,
                "assistant": {
                    "disable_stt_mute_filter": True  # Disable STT mute filter for terminal testing
                }
            }
        }
        
        await self.websocket.send(json.dumps(config))
        print("📤 Sent flow config")
        
        # Wait for ready message
        response = await self.websocket.recv()
        if isinstance(response, str):
            data = json.loads(response)
            if data.get("type") == "ready":
                print(f"✅ {data.get('message', 'Ready!')}")
        
    async def receive_messages(self):
        """Receive messages from server"""
        try:
            async for message in self.websocket:
                if isinstance(message, bytes):
                    # Audio data - play it
                    await self.play_audio(message)
                elif isinstance(message, str):
                    # Text message
                    try:
                        data = json.loads(message)
                        print(f"📨 Server: {data}")
                    except:
                        print(f"📨 Server: {message}")
        except websockets.exceptions.ConnectionClosed:
            print("❌ Connection closed")
        except Exception as e:
            print(f"❌ Error receiving: {e}")
    
    async def play_audio(self, audio_data: bytes):
        """Play audio data"""
        if not self.stream_out:
            self.stream_out = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                output=True
            )
        
        try:
            self.stream_out.write(audio_data)
        except Exception as e:
            print(f"⚠️ Error playing audio: {e}")
    
    async def send_audio(self):
        """Capture and send audio from microphone"""
        self.stream_in = self.audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        print("🎤 Microphone ready - start speaking!")
        print("Press Ctrl+C to stop\n")
        
        try:
            while self.running:
                audio_data = self.stream_in.read(CHUNK_SIZE, exception_on_overflow=False)
                if self.websocket:
                    try:
                        await self.websocket.send(audio_data)
                    except websockets.exceptions.ConnectionClosed:
                        print("❌ Connection closed by server")
                        break
                await asyncio.sleep(0.01)  # Small delay to prevent overwhelming
        except Exception as e:
            print(f"❌ Error sending audio: {e}")
        finally:
            if self.stream_in:
                self.stream_in.stop_stream()
                self.stream_in.close()
    
    async def run(self):
        """Run the test"""
        try:
            await self.connect()
            self.running = True
            
            # Start receiving messages
            receive_task = asyncio.create_task(self.receive_messages())
            
            # Start sending audio
            await self.send_audio()
            
        except KeyboardInterrupt:
            print("\n🛑 Stopping...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            self.running = False
            if self.stream_in:
                self.stream_in.stop_stream()
                self.stream_in.close()
            if self.stream_out:
                self.stream_out.stop_stream()
                self.stream_out.close()
            if self.websocket:
                await self.websocket.close()
            self.audio.terminate()
            print("✅ Cleaned up")

if __name__ == "__main__":
    ws_url = sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:8000/ws"
    tester = FlowTester(ws_url)
    asyncio.run(tester.run())

