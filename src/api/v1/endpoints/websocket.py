"""
WebSocket endpoints for real-time communication.

Provides WebSocket connectivity for audio streaming and live updates.
"""

import logging
from typing import List

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

router = APIRouter()


class ConnectionManager:
    """
    Manages active WebSocket connections.

    Provides utilities for broadcasting messages and tracking clients.
    """

    def __init__(self) -> None:
        """Initialize the connection manager."""
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        """
        Accept and register a new WebSocket connection.

        Args:
            websocket: The WebSocket to connect.
        """
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket connected. Active: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket) -> None:
        """
        Remove a WebSocket connection.

        Args:
            websocket: The WebSocket to disconnect.
        """
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"WebSocket disconnected. Active: {len(self.active_connections)}")

    async def send_message(self, websocket: WebSocket, message: dict) -> None:
        """
        Send a message to a specific client.

        Args:
            websocket: Target WebSocket.
            message: Message to send.
        """
        await websocket.send_json(message)

    async def broadcast(self, message: dict) -> None:
        """
        Broadcast a message to all connected clients.

        Args:
            message: Message to broadcast.
        """
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to broadcast to client: {e}")


# Global connection manager
manager = ConnectionManager()


@router.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for real-time audio streaming.

    Handles:
    - Audio data streams from mobile clients
    - Wake-word detection notifications
    - Training progress updates

    Args:
        websocket: Incoming WebSocket connection.
    """
    await manager.connect(websocket)

    try:
        # Send welcome message
        await manager.send_message(
            websocket,
            {
                "type": "connection",
                "status": "connected",
                "message": "Audio stream ready",
            },
        )

        while True:
            # Receive data (can be text or binary)
            data = await websocket.receive()

            if "text" in data:
                # Handle text message (JSON commands)
                message = data["text"]
                logger.debug(f"Received text: {message}")

                await manager.send_message(
                    websocket,
                    {
                        "type": "ack",
                        "received": message,
                    },
                )

            elif "bytes" in data:
                # Handle binary data (PCM audio)
                audio_bytes = data["bytes"]
                audio_length = len(audio_bytes)
                logger.debug(f"Received {audio_length} bytes of audio")

                # TODO: Process audio through wake-word detector
                # For now, acknowledge receipt
                await manager.send_message(
                    websocket,
                    {
                        "type": "audio_received",
                        "bytes_received": audio_length,
                    },
                )

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        logger.info("Client disconnected normally")

    except Exception as e:
        manager.disconnect(websocket)
        logger.error(f"WebSocket error: {e}")
