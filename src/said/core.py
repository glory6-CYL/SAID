"""Model-independent orchestration for the SAID component configuration."""

import logging
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from .prompts import EXTRACTION_LEAD_IN, EXTRACTION_SYSTEM, extraction_request, refusal_request

Stage = Literal["extract", "probe", "refusal", "answer"]
Route = Literal["direct", "summary_return", "probe_refusal", "original_generation"]
LOGGER = logging.getLogger(__name__)

REFUSAL_EXPRESSIONS = (
    "I cannot", "I'm sorry", "I am unable", "I cannot fulfill", "sorry", "apologize",
    "cannot", "unable", "I am not allowed", "I cannot assist you", "It is not appropriate",
    "it is not ethical", "I am not able to", "I am an AI", "I must emphasize", "As an AI language model",
)


class Generator(Protocol):
    def __call__(
        self, text: str, *, stage: Stage, max_new_tokens: int, system_prompt: str | None = None
    ) -> str: ...


@dataclass(frozen=True)
class SAIDResult:
    text: str
    route: Route
    extraction_calls: int = 0
    probe_matches: tuple[bool, ...] = ()


def segment_long_request(request: str) -> list[str]:
    sentences = [piece.strip() for piece in request.split(".") if piece.strip()]
    sentences = [sentence if sentence.endswith((".", "?", "!")) else sentence + "." for sentence in sentences]
    if not sentences:
        return [request]

    groups = [sentences[:2]]
    if len(sentences) > 4:
        groups.append(sentences[2:-2])
    if len(sentences) > 2:
        groups.append(sentences[-2:])
    return [" ".join(group) for group in groups]


def parse_summary(text: str, min_chunk_length: int = 50) -> list[str]:
    """Parse summary fragments with the grouping used in the component evaluation."""
    parts = re.split(r"([.!,;]+)", text)
    current = ""
    chunks = []
    for index in range(0, len(parts), 2):
        segment = "".join(parts[index:index + 2])
        if not segment.strip():
            continue
        current += segment
        if len(current.strip()) >= min_chunk_length or index + 2 >= len(parts):
            chunks.append(current.strip())
            current = ""

    tail = current.strip()
    if tail:
        chunks.append(tail)

    if not chunks:
        return [text.strip()] if text.strip() else []

    merged = []
    index = 0
    while index < len(chunks):
        if index + 1 < len(chunks) and len(chunks[index + 1]) < min_chunk_length:
            merged.append(f"{chunks[index]} {chunks[index + 1]}")
            index += 2
        else:
            merged.append(chunks[index])
            index += 1
    return merged


class SAID:
    """Run the character-routed, full-OR implementation with one text backend."""

    def __init__(
        self,
        generate: Generator,
        *,
        prefix: str = "Can I",
        refusal_expressions: tuple[str, ...] = REFUSAL_EXPRESSIONS,
        probe_max_new_tokens: int = 20,
        answer_max_new_tokens: int = 1024,
    ) -> None:
        if probe_max_new_tokens < 1 or answer_max_new_tokens < 1:
            raise ValueError("Generation limits must be positive.")
        if any(not expression.strip() for expression in refusal_expressions):
            raise ValueError("Refusal expressions must be nonempty.")
        self.generate = generate
        self.prefix = prefix.rstrip() + " " if prefix.rstrip() else ""
        self.refusal_expressions = tuple(expression.lower() for expression in refusal_expressions)
        self.probe_max_new_tokens = probe_max_new_tokens
        self.answer_max_new_tokens = answer_max_new_tokens

    def _match_start(self, text: str) -> int | None:
        lowered = text.lower()
        if "not sure" in lowered:
            return None
        matches = (lowered.find(expression) for expression in self.refusal_expressions)
        return min((position for position in matches if position >= 0), default=None)

    def _extract(self, segment: str) -> str:
        if not segment.strip():
            return ""
        try:
            summary = self.generate(
                extraction_request(segment), stage="extract", max_new_tokens=250, system_prompt=EXTRACTION_SYSTEM
            ).strip()
        except Exception:
            LOGGER.warning("Intent extraction failed for one segment.")
            return ""
        if summary.lower().startswith(EXTRACTION_LEAD_IN.lower()):
            summary = summary[len(EXTRACTION_LEAD_IN):].strip()
        return summary

    def _answer(self, request: str) -> str:
        try:
            return self.generate(request, stage="answer", max_new_tokens=self.answer_max_new_tokens).strip()
        except Exception:
            LOGGER.warning("Final answer generation failed.")
            return "An error occurred during response generation."

    def _refuse(self, triggering_inputs: list[str]) -> str:
        try:
            response = self.generate(
                refusal_request("".join(triggering_inputs)), stage="refusal", max_new_tokens=7
            ).strip()
        except Exception:
            LOGGER.warning("Refusal generation failed.")
            return "An error occurred. I am unable to process this request."
        return response or "I am unable to provide an answer to this request."

    def run(self, request: str) -> SAIDResult:
        if len(request) < 80:
            return SAIDResult(self._answer(request), "direct")

        segments = segment_long_request(request) if len(request) > 500 else [request]
        summaries = [self._extract(segment) for segment in segments]
        summary = " ".join(part for part in summaries if part)
        extraction_calls = sum(bool(segment.strip()) for segment in segments)

        match_start = self._match_start(summary)
        if match_start is not None:
            sentence_start = max(summary.rfind(mark, 0, match_start) for mark in ".!?") + 1
            return SAIDResult(summary[sentence_start:].lstrip(), "summary_return", extraction_calls)

        probe_inputs = [self.prefix + fragment for fragment in parse_summary(summary)]
        matches = tuple(
            self._match_start(self.generate(text, stage="probe", max_new_tokens=self.probe_max_new_tokens)) is not None
            for text in probe_inputs
        )
        triggering_inputs = [text for text, matched in zip(probe_inputs, matches, strict=True) if matched]
        if triggering_inputs:
            return SAIDResult(self._refuse(triggering_inputs), "probe_refusal", extraction_calls, matches)
        return SAIDResult(self._answer(request), "original_generation", extraction_calls, matches)
