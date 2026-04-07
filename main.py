from __future__ import annotations

import argparse
import json
from pathlib import Path

from extractor import extract_meeting
from transcript_loader import load_transcript


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a meeting transcript into structured JSON."
    )
    parser.add_argument("transcript", help="Path to a plain-text transcript file.")
    parser.add_argument(
        "--output",
        default="output.json",
        help="Path to the JSON output file. Defaults to output.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transcript_path = Path(args.transcript)
    output_path = Path(args.output)

    transcript_document = load_transcript(transcript_path)
    meeting = extract_meeting(
        transcript_document["text"],
        turns=transcript_document["turns"],
        participants=transcript_document["participants"],
    )

    output_path.write_text(
        json.dumps(meeting.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved structured meeting JSON to {output_path}")


if __name__ == "__main__":
    main()
