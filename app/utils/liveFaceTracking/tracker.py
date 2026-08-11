"""
tracker.py
----------
In-memory presence tracker for live webcam tracking against a caller-supplied
list of known embeddings (NOT pgvector - this is the fast path for a single
live session with a small, known set of people, e.g. "track these 5 people
and tell me how long each one is in frame").

One PresenceTracker instance = one live session (e.g. one WebSocket
connection / one webcam stream). State lives only in memory for that
session's lifetime.
"""

import time

import numpy as np


class KnownPerson:
    def __init__(self, person_id, name, embedding):
        self.person_id = person_id
        self.name = name
        self.embedding = np.asarray(embedding, dtype=np.float32)


class PresenceState:
    """Tracks one known person's presence across frames within a session."""

    def __init__(self, person_id, name):
        self.person_id = person_id
        self.name = name
        self.is_present = False
        self.first_seen = None       # start of the current visible streak
        self.last_seen = None        # last frame timestamp they were matched
        self.total_duration = 0.0    # accumulated seconds across all closed appearances
        self.sessions = []           # closed intervals: [{start, end, duration}, ...]

    def mark_seen(self, ts: float):
        if not self.is_present:
            self.is_present = True
            self.first_seen = ts
        self.last_seen = ts

    def mark_absent_if_timed_out(self, ts: float, grace_seconds: float):
        """Close the current streak if they've been missing longer than grace_seconds
        (grace period absorbs a missed detection on a single flickery frame)."""
        if self.is_present and (ts - self.last_seen) > grace_seconds:
            self._close_session()

    def _close_session(self):
        duration = self.last_seen - self.first_seen
        self.total_duration += duration
        self.sessions.append(
            {"start": self.first_seen, "end": self.last_seen, "duration": round(duration, 2)}
        )
        self.is_present = False
        self.first_seen = None

    def force_close(self, ts: float):
        if self.is_present:
            self.last_seen = ts
            self._close_session()

    def _current_streak_seconds(self, ts: float) -> float:
        return (ts - self.first_seen) if self.is_present else 0.0

    def to_dict(self, ts: float) -> dict:
        current = self._current_streak_seconds(ts)
        return {
            "person_id": self.person_id,
            "name": self.name,
            "is_present": self.is_present,
            "current_session_seconds": round(current, 2),
            "total_seconds": round(self.total_duration + current, 2),  # running grand total
            "sessions": self.sessions,
        }


class PresenceTracker:
    """
    match_threshold: cosine distance cutoff for "this face is this person"
        (lower = stricter). Same scale as face_service.MATCH_THRESHOLD.
    grace_seconds: how long a known person can be briefly undetected before
        we count them as having left (handles a dropped/blurry frame without
        artificially splitting one visit into many short ones).
    """

    def __init__(self, known_people: list[dict], match_threshold: float = 0.35, grace_seconds: float = 2.0):
        self.known = [KnownPerson(**p) for p in known_people]
        self.match_threshold = match_threshold
        self.grace_seconds = grace_seconds
        self.states = {p.person_id: PresenceState(p.person_id, p.name) for p in self.known}

    def process_frame(self, detected_embeddings: list[np.ndarray], ts: float | None = None) -> list[dict]:
        """
        detected_embeddings: one embedding per face found in the current frame
            (e.g. from face_service.detect_all_faces()). Can be empty.
        ts: frame timestamp, defaults to time.time().

        Returns the current state of every known person (present or not).
        """
        if ts is None:
            ts = time.time()

        # For each detected face, find its nearest known person (if within threshold).
        matched_ids = set()
        for emb in detected_embeddings:
            best_id, best_dist = None, None
            for p in self.known:
                dist = 1.0 - float(np.dot(emb, p.embedding))  # both sides L2-normalised
                if best_dist is None or dist < best_dist:
                    best_dist, best_id = dist, p.person_id
            if best_id is not None and best_dist <= self.match_threshold:
                matched_ids.add(best_id)

        for person_id, state in self.states.items():
            if person_id in matched_ids:
                state.mark_seen(ts)
            else:
                state.mark_absent_if_timed_out(ts, self.grace_seconds)

        return [state.to_dict(ts) for state in self.states.values()]

    def finalize(self, ts: float | None = None) -> list[dict]:
        """Call when the stream/session ends, to close any still-open streaks."""
        if ts is None:
            ts = time.time()
        for state in self.states.values():
            state.force_close(ts)
        return [state.to_dict(ts) for state in self.states.values()]