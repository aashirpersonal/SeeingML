"""Reproduce the four public tokenizer examples. Run with tiktoken==0.14.0.

The first run downloads public vocabulary files. No prompts go to a model.
Use --check to compare against the browser's saved examples without writing.
"""
import argparse
import json
from pathlib import Path

import tiktoken

OUT = Path(__file__).resolve().parents[1] / "components/labs/embeddings/tokenizer-examples.json"
SAMPLES = {
    "everyday": "Unbelievable coffee prices!",
    "strawberry": "How many r in strawberry?",
    "code": "total = 2026 + 48192",
    "multilingual": "Bonjour 🚀",
}


def capture(enc, text):
    ids = enc.encode(text)
    chunks = [enc.decode_single_token_bytes(i) for i in ids]
    assert b"".join(chunks) == text.encode("utf-8")
    # Buffer incomplete UTF-8. Several tokens can share a single display span.
    pending = b""
    slices, tokens = [], []
    for token, chunk in zip(ids, chunks):
        pending += chunk
        try:
            complete = pending.decode("utf-8")
        except UnicodeDecodeError as error:
            if error.reason != "unexpected end of data":
                raise
            complete = None
        partial = complete is None or pending != chunk
        tokens.append({
            "id": token,
            "text": chunk.hex(" ").upper() if partial else complete,
            "isByte": partial,
            "sliceIndex": len(slices),
        })
        if complete is not None:
            slices.append(complete)
            pending = b""
    assert not pending and "".join(slices) == text
    return {"raw": text, "slices": slices, "tokens": tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = {"version": tiktoken.__version__, "encodings": {}}
    for name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(name)
        data["encodings"][name] = {k: capture(enc, v) for k, v in SAMPLES.items()}
    if args.check:
        if data != json.loads(OUT.read_text()):
            raise SystemExit("Saved examples differ from the installed tokenizer")
        print("All eight token sequences match, including IDs, slices and byte boundaries.")
    else:
        OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
