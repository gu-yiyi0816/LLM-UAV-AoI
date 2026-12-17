"""Generate the semantic profiles of profiles/semantic_profiles.json with the large language model.

The model answers the prompt in profiles/prompt.txt once with greedy decoding, and the validator checks its answer.
The script needs the package mlx-lm, which downloads the 4-bit weights of Qwen2.5-7B-Instruct (about 4.3 GB).

    pip install mlx-lm
    python scripts/generate_profile.py
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
from mlx_lm import generate, load

from uav_aoi.guidance import validate_profile

SYSTEM_MESSAGE = ("Return exactly one JSON object for a machine parser. "
                  "Do not use Markdown and do not add commentary.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    parser.add_argument("--prompt", type=Path, default=Path("profiles/prompt.txt"))
    parser.add_argument("--output", type=Path, default=Path("results/reproduced/semantic_profiles.json"))
    arguments = parser.parse_args()

    model, tokenizer = load(arguments.model)
    messages = [{"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": arguments.prompt.read_text().strip()}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = generate(model, tokenizer, prompt=prompt, max_tokens=768)
    print(answer)

    answer = answer[answer.index("{"):answer.rindex("}") + 1]
    profiles = {name: validate_profile(profile) for name, profile in json.loads(answer)["profiles"].items()}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({"profiles": profiles}, indent=2) + "\n")
    print("valid profiles written to %s" % arguments.output)


if __name__ == "__main__":
    main()
