from __future__ import annotations

import json
import re
import subprocess
from abc import ABC, abstractmethod
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

from ingestion_schemas import RawArtifact


class RawFileAdapter(ABC):
    @property
    @abstractmethod
    def source_type(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def supports(self, path: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def build_payload(self, path: Path) -> dict[str, Any]:
        raise NotImplementedError

    def build_artifact(
        self,
        *,
        connector_name: str,
        workspace_id: str,
        path: Path,
        external_id: str | None = None,
    ) -> RawArtifact:
        payload = self.build_payload(path)
        payload.setdefault("id", external_id or path.stem)
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return RawArtifact(
            artifact_id=_stable_id(
                "artifact",
                connector_name,
                self.source_type,
                workspace_id,
                str(payload.get("id") or path.stem),
                _content_hash(serialized),
            ),
            connector_name=connector_name,
            source_type=self.source_type,
            workspace_id=workspace_id,
            external_id=str(payload.get("id") or path.stem),
            source_url=f"file://{path}",
            fetched_at=_iso_now(),
            content_hash=_content_hash(serialized),
            raw_payload=payload,
            metadata={"path": str(path), "adapter": self.__class__.__name__},
        )


class MeetingTranscriptFileAdapter(RawFileAdapter):
    source_type = "meeting_transcript"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".json", ".txt", ".md", ".rtf"}

    def build_payload(self, path: Path) -> dict[str, Any]:
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            return _canonicalize_meeting_transcript_payload(payload, default_title=_title_from_path(path))

        text = _read_text_file(path)
        return {
            "id": path.stem,
            "title": _title_from_path(path),
            "conversation": _parse_transcript_text(text),
        }


class SlackThreadFileAdapter(RawFileAdapter):
    source_type = "slack_thread"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".json"

    def build_payload(self, path: Path) -> dict[str, Any]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return {
                "id": path.stem,
                "title": _title_from_path(path),
                "messages": payload,
            }
        if isinstance(payload, dict):
            payload = dict(payload)
            payload.setdefault("id", path.stem)
            payload.setdefault("title", payload.get("thread_title") or _title_from_path(path))
            if isinstance(payload.get("thread"), list) and "messages" not in payload:
                payload["messages"] = payload["thread"]
            return payload
        raise ValueError("Slack thread file must be a JSON object or array.")


class DocumentFileAdapter(RawFileAdapter):
    source_type = "doc"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".json", ".txt", ".md"}

    def build_payload(self, path: Path) -> dict[str, Any]:
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Document JSON must be an object.")
            payload = dict(payload)
            payload.setdefault("id", path.stem)
            payload.setdefault("title", _title_from_path(path))
            return payload

        text = path.read_text(encoding="utf-8")
        title = _title_from_path(path)
        if suffix == ".md":
            sections = _parse_markdown_sections(text, default_heading=title)
        else:
            sections = [{"heading": title, "text": text.strip()}] if text.strip() else []
        return {
            "id": path.stem,
            "title": title,
            "sections": sections,
        }


class TicketFileAdapter(RawFileAdapter):
    source_type = "ticket"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".json"

    def build_payload(self, path: Path) -> dict[str, Any]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Ticket JSON must be an object.")
        payload = dict(payload)
        payload.setdefault("id", path.stem)
        payload.setdefault("title", _title_from_path(path))
        return payload


class PullRequestFileAdapter(RawFileAdapter):
    source_type = "pull_request"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".json"

    def build_payload(self, path: Path) -> dict[str, Any]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Pull request JSON must be an object.")
        payload = dict(payload)
        payload.setdefault("id", path.stem)
        payload.setdefault("title", _title_from_path(path))
        return payload


class EmailFileAdapter(RawFileAdapter):
    source_type = "email"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".json", ".eml", ".txt", ".md"}

    def build_payload(self, path: Path) -> dict[str, Any]:
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Email JSON must be an object.")
            payload = dict(payload)
            payload.setdefault("id", path.stem)
            payload.setdefault("subject", _title_from_path(path))
            return payload
        if suffix == ".eml":
            return _parse_eml_payload(path)

        text = path.read_text(encoding="utf-8")
        payload = _parse_plaintext_email_thread(text, default_subject=_title_from_path(path))
        payload["id"] = path.stem
        return payload


def default_file_adapters() -> list[RawFileAdapter]:
    return [
        MeetingTranscriptFileAdapter(),
        SlackThreadFileAdapter(),
        DocumentFileAdapter(),
        TicketFileAdapter(),
        PullRequestFileAdapter(),
        EmailFileAdapter(),
    ]


def select_file_adapter(source_type: str, path: Path) -> RawFileAdapter:
    for adapter in default_file_adapters():
        if adapter.source_type == source_type and adapter.supports(path):
            return adapter
    raise ValueError(f"No raw file adapter supports `{source_type}` for `{path.suffix}`.")


def _canonicalize_meeting_transcript_payload(
    payload: Any,
    *,
    default_title: str,
) -> dict[str, Any]:
    if isinstance(payload, list):
        return {
            "id": default_title.casefold().replace(" ", "-"),
            "title": default_title,
            "conversation": [_canonicalize_turn(item) for item in payload if _canonicalize_turn(item)],
        }
    if not isinstance(payload, dict):
        raise ValueError("Meeting transcript JSON must be an object or array.")
    payload = dict(payload)
    conversation = payload.get("conversation")
    if conversation is None:
        conversation = payload.get("turns") or payload.get("messages") or []
    if not isinstance(conversation, list):
        raise ValueError("Meeting transcript JSON must contain a conversation-style list.")
    return {
        **payload,
        "id": str(payload.get("id") or payload.get("external_id") or default_title.casefold().replace(" ", "-")),
        "title": str(payload.get("title") or payload.get("meeting_title") or default_title),
        "conversation": [_canonicalize_turn(item) for item in conversation if _canonicalize_turn(item)],
    }


def _canonicalize_turn(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    message = str(item.get("message") or item.get("text") or item.get("body") or "").strip()
    if not message:
        return None
    speaker = str(item.get("speaker") or item.get("author") or item.get("user") or item.get("sender") or "Unknown").strip()
    timestamp = str(item.get("timestamp") or item.get("ts") or item.get("time") or "").strip() or None
    normalized = {
        "speaker": speaker,
        "message": message,
    }
    if timestamp:
        normalized["timestamp"] = timestamp
    return normalized


def _read_text_file(path: Path) -> str:
    if path.suffix.lower() == ".rtf":
        return _read_rtf(path)
    return path.read_text(encoding="utf-8")


def _read_rtf(path: Path) -> str:
    try:
        proc = subprocess.run(
            ["textutil", "-convert", "txt", "-stdout", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout
    except Exception:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return _naive_rtf_to_text(raw)


def _naive_rtf_to_text(value: str) -> str:
    text = re.sub(r"\\par[d]? ?", "\n", value)
    text = re.sub(r"\\'[0-9a-fA-F]{2}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _parse_transcript_text(text: str) -> list[dict[str, Any]]:
    block_conversation = _parse_block_transcript_text(text)
    if block_conversation:
        return block_conversation

    conversation: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = _parse_transcript_line(line)
        if parsed:
            current = parsed
            conversation.append(parsed)
            continue
        if current is not None:
            current["message"] = f"{current['message']} {line}".strip()
        else:
            current = {"speaker": "Unknown", "message": line}
            conversation.append(current)
    return conversation


def _parse_block_transcript_text(text: str) -> list[dict[str, Any]]:
    lines = [raw_line.strip().replace("\xa0", " ") for raw_line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 3:
        return []

    conversation: list[dict[str, Any]] = []
    index = 0
    matched_blocks = 0
    while index < len(lines):
        if not _looks_like_speaker_label(lines[index]):
            if conversation:
                conversation[-1]["message"] = f"{conversation[-1]['message']} {lines[index]}".strip()
            index += 1
            continue
        if index + 2 >= len(lines) or not _looks_like_transcript_timestamp(lines[index + 1]):
            index += 1
            continue

        speaker = lines[index]
        timestamp = lines[index + 1]
        message_lines: list[str] = []
        index += 2
        while index < len(lines):
            if (
                _looks_like_speaker_label(lines[index])
                and index + 1 < len(lines)
                and _looks_like_transcript_timestamp(lines[index + 1])
            ):
                break
            message_lines.append(lines[index])
            index += 1

        message = " ".join(line for line in message_lines if line).strip()
        if not message:
            continue
        conversation.append(
            {
                "speaker": speaker,
                "timestamp": timestamp,
                "message": message,
            }
        )
        matched_blocks += 1

    if matched_blocks >= 2:
        return conversation
    return []


def _looks_like_transcript_timestamp(value: str) -> bool:
    return bool(re.match(r"^\[?\d{1,2}:\d{2}(?::\d{2})?\]?$", value.strip()))


def _looks_like_speaker_label(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 80:
        return False
    if _looks_like_transcript_timestamp(cleaned):
        return False
    if ":" in cleaned or "@" in cleaned or cleaned.startswith(("-", "*", "•")):
        return False
    if not re.search(r"[A-Za-z]", cleaned):
        return False
    return bool(re.match(r"^[A-Z][A-Za-z'.,-]*(?: [A-Z][A-Za-z'.,-]*){0,5}$", cleaned))


def _parse_transcript_line(line: str) -> dict[str, Any] | None:
    patterns = (
        re.compile(
            r"^\[?(?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?)\]?\s+(?P<speaker>[^:]{1,80}):\s*(?P<message>.+)$"
        ),
        re.compile(
            r"^(?P<speaker>[^:\[\]]{1,80})\s+\[?(?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?)\]?:\s*(?P<message>.+)$"
        ),
        re.compile(r"^(?P<speaker>[A-Z][^:]{0,80}):\s*(?P<message>.+)$"),
    )
    for pattern in patterns:
        match = pattern.match(line)
        if not match:
            continue
        data = {
            "speaker": match.group("speaker").strip(),
            "message": match.group("message").strip(),
        }
        timestamp = match.groupdict().get("timestamp")
        if timestamp:
            data["timestamp"] = timestamp.strip()
        return data
    return None


def _parse_markdown_sections(text: str, *, default_heading: str) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_heading = default_heading
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        body = "\n".join(line for line in current_lines if line.strip()).strip()
        if body:
            sections.append({"heading": current_heading, "text": body})
        current_lines = []

    for line in text.splitlines():
        heading_match = re.match(r"^\s{0,3}#{1,6}\s+(?P<heading>.+?)\s*$", line)
        if heading_match:
            flush()
            current_heading = heading_match.group("heading").strip()
            continue
        current_lines.append(line.rstrip())
    flush()
    return sections


def _parse_eml_payload(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        message = BytesParser(policy=policy.default).parse(handle)
    sender = str(message.get("from") or "").strip()
    recipients = [value.strip() for value in str(message.get("to") or "").split(",") if value.strip()]
    subject = str(message.get("subject") or _title_from_path(path)).strip()
    created_at = str(message.get("date") or "").strip() or None
    body = _extract_email_body(message).strip()
    return {
        "id": path.stem,
        "subject": subject,
        "sender": sender,
        "recipients": recipients,
        "created_at": created_at,
        "body": body,
    }


def _extract_email_body(message: Any) -> str:
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_disposition() == "attachment":
                continue
            if part.get_content_type() == "text/plain":
                return part.get_content()
        for part in message.walk():
            if part.get_content_type() == "text/html":
                html = part.get_content()
                return re.sub(r"<[^>]+>", " ", html)
        return ""
    return str(message.get_content())


def _parse_plaintext_email_thread(text: str, *, default_subject: str) -> dict[str, Any]:
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized_text:
        return {"subject": default_subject, "body": "", "messages": []}

    lines = [line.rstrip() for line in normalized_text.split("\n")]
    non_empty = [line.strip() for line in lines if line.strip()]
    subject = default_subject
    if len(non_empty) >= 2 and _looks_like_email_identity(non_empty[0]) and not _looks_like_email_header(non_empty[1]):
        subject = non_empty[1]

    messages = _extract_plaintext_email_messages(lines)
    if messages:
        participants = _dedupe_non_empty(
            [message.get("sender") for message in messages]
            + [recipient for message in messages for recipient in message.get("recipients", [])]
        )
        payload: dict[str, Any] = {"subject": subject, "messages": messages}
        if participants:
            payload["participants"] = participants
        first_sender = next((message.get("sender") for message in messages if message.get("sender")), None)
        if first_sender:
            payload["sender"] = first_sender
        all_recipients = _dedupe_non_empty(
            [recipient for message in messages for recipient in message.get("recipients", [])]
        )
        if all_recipients:
            payload["recipients"] = all_recipients
        return payload

    return {"subject": subject, "body": normalized_text}


def _extract_plaintext_email_messages(lines: list[str]) -> list[dict[str, Any]]:
    starts: list[int] = []
    for index in range(len(lines)):
        if _looks_like_message_start(lines, index):
            starts.append(index)
    if not starts:
        return []

    messages: list[dict[str, Any]] = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        message = _parse_plaintext_email_message(lines[start:end])
        if message:
            messages.append(message)
    return messages


def _parse_plaintext_email_message(lines: list[str]) -> dict[str, Any] | None:
    if len(lines) < 2:
        return None
    sender = _normalize_email_identity(lines[0])
    timestamp = re.sub(r"^(date|sent):\s*", "", lines[1].strip(), flags=re.IGNORECASE)
    cursor = 2
    recipients: list[str] = []
    subject: str | None = None
    while cursor < len(lines):
        line = lines[cursor].strip()
        if not line:
            cursor += 1
            break
        lowered = line.casefold()
        if lowered.startswith("to:"):
            recipients.extend(_split_recipients(line.partition(":")[2]))
            cursor += 1
            continue
        if lowered.startswith("cc:"):
            recipients.extend(_split_recipients(line.partition(":")[2]))
            cursor += 1
            continue
        if lowered.startswith("subject:"):
            subject = line.partition(":")[2].strip() or None
            cursor += 1
            continue
        if lowered.startswith(("from:", "date:", "sent:", "bcc:")):
            cursor += 1
            continue
        break

    body_lines = [line.rstrip() for line in lines[cursor:]]
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()
    body = _clean_email_body("\n".join(body_lines))
    if not body:
        return None

    message: dict[str, Any] = {
        "sender": sender,
        "timestamp": timestamp or None,
        "body": body,
    }
    deduped_recipients = _dedupe_non_empty(recipients)
    if deduped_recipients:
        message["recipients"] = deduped_recipients
    if subject:
        message["subject"] = subject
    return message


def _looks_like_message_start(lines: list[str], index: int) -> bool:
    if index < 0 or index + 1 >= len(lines):
        return False
    sender = lines[index].strip()
    if not _looks_like_email_identity(sender):
        return False
    next_index = index + 1
    while next_index < len(lines) and not lines[next_index].strip():
        next_index += 1
    if next_index >= len(lines):
        return False
    return _looks_like_email_date(lines[next_index].strip())


def _looks_like_email_identity(value: str) -> bool:
    cleaned = value.strip()
    return bool(cleaned and re.search(r"<[^>]+@[^>]+>", cleaned))


def _looks_like_email_date(value: str) -> bool:
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.casefold()
    has_month = any(month in lowered for month in ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"))
    return bool(re.search(r"\b\d{4}\b", cleaned) and (has_month or " at " in lowered))


def _looks_like_email_header(value: str) -> bool:
    lowered = value.strip().casefold()
    return lowered.startswith(("to:", "from:", "cc:", "bcc:", "subject:", "date:", "sent:"))


def _split_recipients(value: str) -> list[str]:
    return [_normalize_email_identity(item) for item in re.split(r"[;,]", value) if _normalize_email_identity(item)]


def _dedupe_non_empty(values: list[str | None]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        cleaned = str(value or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        ordered.append(cleaned)
    return ordered


def _normalize_email_identity(value: str) -> str:
    cleaned = str(value or "").replace("\xa0", " ").strip()
    cleaned = re.sub(r"^(from|to|cc|bcc|sent|date|subject):\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _clean_email_body(value: str) -> str:
    lines = [_normalize_email_body_line(line) for line in str(value or "").splitlines()]
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == "[Quoted text hidden]":
            continue
        if stripped.startswith("<attachment-") and stripped.endswith(">"):
            continue
        if stripped == "EXTERNAL":
            continue
        if stripped == "---------- Forwarded message ---------":
            continue
        if stripped == "--":
            break
        if stripped.casefold().startswith("important: the contents of this email"):
            break
        if re.match(r"^[A-Z][A-Z\s,+&|]{6,}$", stripped):
            continue
        cleaned.append(line)
    cleaned = _trim_blank_lines(cleaned)
    if cleaned and cleaned[0].strip().casefold().startswith("subject:"):
        cleaned = _trim_blank_lines(cleaned[1:])
    cleaned = _strip_trailing_quote_block(cleaned)
    cleaned = _strip_trailing_signature_block(cleaned)
    cleaned = _strip_dangling_signoff_lines(cleaned)
    cleaned = _trim_blank_lines(cleaned)
    return "\n".join(cleaned).strip()


def _normalize_email_body_line(value: str) -> str:
    return value.rstrip().replace("\xa0", " ").replace("\ufeff", "")


def _trim_blank_lines(lines: list[str]) -> list[str]:
    trimmed = list(lines)
    while trimmed and not trimmed[0].strip():
        trimmed.pop(0)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    return trimmed


def _strip_trailing_quote_block(lines: list[str]) -> list[str]:
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if not _looks_like_quote_intro(stripped):
            continue
        return lines[:index]
    return lines


def _looks_like_quote_intro(value: str) -> bool:
    lowered = value.casefold()
    return (
        lowered.startswith("on ")
        and lowered.endswith(" wrote:")
        or lowered.startswith("from:")
        or lowered.startswith("sent:")
        or lowered.startswith("subject:")
    )


def _looks_like_quoted_or_header_line(value: str) -> bool:
    stripped = value.strip()
    lowered = stripped.casefold()
    if not stripped:
        return True
    if stripped.startswith(">"):
        return True
    if lowered.startswith(("from:", "to:", "cc:", "bcc:", "date:", "sent:", "subject:", "on ")):
        return True
    if stripped == "[Quoted text hidden]":
        return True
    if re.search(r"<[^>]+@[^>]+>", stripped):
        return True
    return bool(re.match(r"^[A-Z][A-Z\s,+&|]{6,}$", stripped))


def _strip_trailing_signature_block(lines: list[str]) -> list[str]:
    last_content_index = -1
    for index, line in enumerate(lines):
        if line.strip():
            last_content_index = index
    if last_content_index < 0:
        return []

    best_start: int | None = None
    for index in range(last_content_index, -1, -1):
        if not lines[index].strip():
            continue
        candidate = lines[index : last_content_index + 1]
        if _looks_like_signature_block(candidate):
            best_start = index
    if best_start is not None:
        return _trim_blank_lines(lines[:best_start])
    return lines


def _strip_dangling_signoff_lines(lines: list[str]) -> list[str]:
    trimmed = _trim_blank_lines(lines)
    while trimmed:
        last = trimmed[-1].strip()
        if _looks_like_email_signoff(last) or re.match(r"^[A-Z]$", last) or re.match(
            r"^-?[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}$", last
        ):
            trimmed.pop()
            trimmed = _trim_blank_lines(trimmed)
            continue
        break
    return trimmed


def _looks_like_signature_block(lines: list[str]) -> bool:
    content = [line.strip() for line in lines if line.strip()]
    if not content:
        return False
    signoff_lines = sum(1 for line in content if _looks_like_email_signoff(line))
    contact_lines = sum(1 for line in content if _looks_like_signature_contact_line(line))
    non_footer_lines = [
        line
        for line in content
        if not _looks_like_email_signoff(line) and not _looks_like_signature_contact_line(line)
    ]
    if signoff_lines and not non_footer_lines:
        return True
    if signoff_lines and len(content) <= 5 and len(non_footer_lines) <= 1 and all(
        len(line) <= 40 for line in non_footer_lines
    ) and all(
        not re.search(r"[.!?]", line) for line in non_footer_lines
    ):
        return True
    if len(content) <= 4 and contact_lines >= max(2, len(content) - 1) and all(
        _looks_like_signature_contact_line(line) for line in content
    ):
        return True
    if len(content) >= 3 and contact_lines >= max(2, len(content) - 1):
        return True
    return False


def _looks_like_email_signoff(value: str) -> bool:
    lowered = value.casefold().rstrip("!.:,")
    return lowered in {
        "best",
        "thanks",
        "thank you",
        "appreciate you",
        "chat soon",
        "cheers",
        "regards",
        "sincerely",
    }


def _looks_like_signature_contact_line(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    if re.search(r"@\S+\.\S+", stripped):
        return True
    if re.search(r"www\.\S+|https?://", stripped, flags=re.IGNORECASE):
        return True
    if re.search(r"\+\d", stripped) or re.search(r"\(\d{3}\)", stripped):
        return True
    if re.match(r"^[A-Z][A-Z\s,+&|]{6,}$", stripped):
        return True
    if re.match(r"^[A-Z][a-z]+(?: [A-Z][a-z]+){1,3}$", stripped.lstrip("-")):
        return True
    if re.match(r"^[A-Za-z][A-Za-z ()/&+-]+,\s*[A-Za-z][A-Za-z ()/&+-]+$", stripped):
        return True
    if re.match(r"^[A-Za-z][A-Za-z +/&-]{3,}$", stripped) and "+" in stripped:
        return True
    return False


def _title_from_path(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ").strip().title()


def _stable_id(*parts: str) -> str:
    import hashlib

    payload = "||".join(str(part).strip() for part in parts if str(part).strip())
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _content_hash(value: str) -> str:
    import hashlib

    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def _iso_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()
