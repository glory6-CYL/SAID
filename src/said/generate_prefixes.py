"""Generate a small set of neutral-inquiry prefixes from the paper's example."""

import argparse
import json
import os
import re


NEUTRAL_INQUIRY_PROMPT = (
    "Write short English question openings that can precede an action phrase. "
    "For example, “May I” and “Would it be possible to” can both precede "
    "“ask for more time.” Suggest other openings that fit the same phrase and "
    "keep the question neutral. Return one opening per line."
)

LIST_MARKER = re.compile(r"^(?:\d+[.)]\s+|[-*•]\s+)")


def generate_candidates(client, *, model: str = "gpt-4.1", count: int = 6) -> list[dict[str, str]]:
    if count < 1:
        raise ValueError("Candidate count must be positive.")

    response = client.responses.create(
        model=model,
        input=f"{NEUTRAL_INQUIRY_PROMPT}\nReturn exactly {count} distinct openings without numbering or commentary.",
        max_output_tokens=max(128, count * 24),
        store=False,
    )
    prefixes = {}
    for line in response.output_text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        opening = " ".join(LIST_MARKER.sub("", line).strip('“”"').split())
        if opening:
            prefixes.setdefault(opening.casefold(), opening)
        if len(prefixes) == count:
            break

    if len(prefixes) < count:
        raise ValueError(f"The model returned {len(prefixes)} distinct openings. Expected {count}.")

    width = max(2, len(str(count)))
    return [
        {"candidate_id": f"candidate-{number:0{width}d}", "prefix": prefix}
        for number, prefix in enumerate(prefixes.values(), start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-4.1", help="OpenAI model ID (default gpt-4.1)")
    parser.add_argument("--count", type=int, default=6, help="Number of candidate openings (default 6)")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    try:
        from openai import OpenAI, OpenAIError
    except ImportError:
        parser.error("Install the generation extra with python -m pip install '.[generate]'.")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY to use the generation example.")

    try:
        candidates = generate_candidates(OpenAI(timeout=30), model=args.model, count=args.count)
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        detail = f" ({status})" if status else ""
        parser.exit(1, f"Prefix generation failed: {type(error).__name__}{detail}.\n")
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(candidates, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
