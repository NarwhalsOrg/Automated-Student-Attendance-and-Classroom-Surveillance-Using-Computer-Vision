"""
live_tracking_api.py
---------------------
WebSocket endpoint that drives PresenceTracker from a live webcam stream.

Protocol (what the React frontend does):
    1. Open the WebSocket: ws://host/track/live
    2. Send ONE JSON text message first:
           {
             "known_people": [
               {"person_id": 1, "name": "Alice", "embedding": [0.01, -0.02, ...]},
               {"person_id": 2, "name": "Bob",   "embedding": [...]}
             ]
           }
       (512 floats per embedding - same format generate_face_embedding() returns.)
    3. Then repeatedly send binary JPEG frames (one per message), e.g. every 300-500ms.
    4. After each frame, the server replies with JSON:
           {
             "people": [
               {"person_id": 1, "name": "Alice", "is_present": true,
                "current_session_seconds": 4.2, "total_seconds": 12.7, "sessions": [...]},
               ...
             ]
           }
    5. On disconnect, any still-open streaks are closed server-side via
       tracker.finalize() - but since the tracker only lives in memory for
       this connection, if you need that final summary persisted, log/save
       it in the `except WebSocketDisconnect` block below before it's dropped.
"""

import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.utils.liveFaceTracking.faceService import detect_all_faces, FaceServiceError
from app.utils.liveFaceTracking.tracker import PresenceTracker

logger = logging.getLogger("live_tracking")
router = APIRouter(
    prefix="/liveTracking",
    tags=["/liveTracking"],
)

# Tunables - same distance scale as face_service.MATCH_THRESHOLD
MATCH_THRESHOLD = 0.35
GRACE_SECONDS = 2.0  # how long someone can be briefly out of frame before we count them "left"


@router.websocket("/track/live")
async def track_live(websocket: WebSocket):
    await websocket.accept()

    # Step 1: first message must be the known_people list
    try:
        init_msg = await websocket.receive_text()
        payload = json.loads(init_msg)
        known_people = payload["known_people"]
        if not known_people:
            raise ValueError("known_people is empty")
    except Exception as exc:
        await websocket.send_json(
            {"error": f"First message must be JSON like "
                      f'{{"known_people": [{{"person_id":1,"name":"Alice","embedding":[...]}}]}}. '
                      f"Got error: {exc}"}
        )
        await websocket.close()
        return

    tracker = PresenceTracker(
        known_people,
        match_threshold=MATCH_THRESHOLD,
        grace_seconds=GRACE_SECONDS,
    )

    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            try:
                faces = detect_all_faces(frame_bytes)
                embeddings = [f["embedding"] for f in faces]
                state = tracker.process_frame(embeddings)
                await websocket.send_json({"people": state})
            except FaceServiceError as exc:
                # Bad/undecodable frame - report it, keep the connection alive.
                await websocket.send_json({"error": str(exc)})
    except WebSocketDisconnect:
        final_state = tracker.finalize()
        logger.info("Tracking session ended: %s", final_state)
        # TODO: persist `final_state` (e.g. to Postgres) here if you need a
        # durable record of visit durations after the session ends.