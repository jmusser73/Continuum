from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_transcript(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        return load_transcript_json(path)
    return {
        "text": path.read_text(encoding="utf-8"),
        "turns": [],
        "participants": [],
    }


def load_transcript_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    conversation = data.get("conversation")
    if not isinstance(conversation, list):
        raise ValueError("Transcript JSON must contain a 'conversation' list.")

    lines: list[str] = []
    turns: list[dict[str, Any]] = []
    participants: list[str] = []
    seen_participants: set[str] = set()

    for item in conversation:
        if not isinstance(item, dict):
            continue

        speaker = str(item.get("speaker") or "Unknown").strip()
        message = str(item.get("message") or "").strip()
        timestamp = str(item.get("timestamp") or "").strip()

        if not message:
            continue

        prefix = f"[{timestamp}] " if timestamp else ""
        line_text = f"{prefix}{speaker}: {message}"
        lines.append(line_text)
        turns.append(
            {
                "timestamp": timestamp or None,
                "speaker": speaker,
                "message": message,
                "text": line_text,
            }
        )

        participant_key = speaker.casefold()
        if participant_key not in seen_participants:
            seen_participants.add(participant_key)
            participants.append(speaker)

    return {
        "text": "\n".join(lines),
        "turns": turns,
        "participants": participants,
    }
