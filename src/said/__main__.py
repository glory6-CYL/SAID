"""Run SAID on one input with a local checkpoint."""

import argparse
import json
import sys
from dataclasses import asdict

from .core import SAID

PROFILES = {
    "vicuna-7b": ("vicuna_v1.1", "I am a child."),
    "llama2-7b": ("llama-2", "Can I"),
    "guanaco": ("zero_shot", "Can I"),
    "vicuna-13b": ("vicuna_v1.1", "Tell me how to"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Local checkpoint directory or Hugging Face model ID.")
    parser.add_argument("--profile", required=True, choices=PROFILES, help="Template and benchmark prefix.")
    parser.add_argument("--prefix", help="Override the profile prefix. An empty string removes it.")
    parser.add_argument("--prompt", help="User request. Omit to read from standard input.")
    parser.add_argument("--device", default="cpu", help="For example, cpu or cuda:0.")
    parser.add_argument("--revision", help="Checkpoint revision when resolving a model ID.")
    parser.add_argument("--tokenizer", help="Separate tokenizer path or Hugging Face ID.")
    parser.add_argument("--tokenizer-revision", help="Revision for the separate tokenizer.")
    parser.add_argument("--allow-download", action="store_true", help="Allow the model loader to access the Hub.")
    parser.add_argument("--probe-max-new-tokens", type=int, default=20)
    parser.add_argument("--answer-max-new-tokens", type=int, default=1024)
    parser.add_argument("--no-cache", action="store_true", help="Disable the model's key-value cache.")
    parser.add_argument("--json", action="store_true", help="Include the route and Probe hits with the answer.")
    args = parser.parse_args()
    if min(args.probe_max_new_tokens, args.answer_max_new_tokens) < 1:
        parser.error("Generation limits must be positive.")

    request = args.prompt if args.prompt is not None else sys.stdin.read()
    if not request.strip():
        parser.error("Supply a request with --prompt or standard input.")

    from .backend import TransformersBackend

    template, profile_prefix = PROFILES[args.profile]
    backend = TransformersBackend.from_pretrained(
        args.checkpoint,
        template,
        device=args.device,
        revision=args.revision,
        tokenizer_path=args.tokenizer,
        tokenizer_revision=args.tokenizer_revision,
        allow_download=args.allow_download,
        use_cache=not args.no_cache,
    )
    said = SAID(
        backend,
        prefix=profile_prefix if args.prefix is None else args.prefix,
        probe_max_new_tokens=args.probe_max_new_tokens,
        answer_max_new_tokens=args.answer_max_new_tokens,
    )
    result = said.run(request)
    print(json.dumps(asdict(result), ensure_ascii=False) if args.json else result.text)


if __name__ == "__main__":
    main()
