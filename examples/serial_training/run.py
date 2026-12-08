"""Run the backend-independent serial runtime with a local HF tokenizer adapter."""

import argparse
import json
import sys
from pathlib import Path

from forgerl.runtime.engine import SerialTrainingConfig, run_serial_training
from forgerl.sdk import ForgeRLError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--tokenizer", required=True, help="Local tokenizer matching initial trainer weights"
    )
    parser.add_argument(
        "--chat-template", action="store_true", help="Format tasks as single-turn user messages"
    )
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer

        config = SerialTrainingConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

        def encode(prompt: str) -> list[int]:
            if args.chat_template:
                return list(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=True,
                        return_dict=False,
                        add_generation_prompt=True,
                    )
                )
            return list(tokenizer.encode(prompt, add_special_tokens=True))

        def decode(tokens: tuple[int, ...]) -> str:
            return str(tokenizer.decode(list(tokens), skip_special_tokens=True))

        pad = tokenizer.pad_token_id
        if pad is None:
            pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        result = run_serial_training(
            config, encode_prompt=encode, decode_response=decode, pad_token_id=pad
        )
        print(json.dumps(result, indent=2))
        return 0
    except (ForgeRLError, OSError, ValueError, RuntimeError) as exc:
        print(f"serial training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
