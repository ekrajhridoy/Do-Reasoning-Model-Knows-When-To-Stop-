"""Shared helpers: file I/O, answer parsing, language detection, trace chunking."""
import json, re
from pathlib import Path

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
FORCE_SUFFIX = "\n</think>\n\n**Final Answer**\n\n\\boxed{"

# Zhang et al. Table 3 cues, plus Bangla cues. Edit the Bangla list after reading real traces.
CUES = ["wait", "double-check", "alternatively", "make sure", "another way", "verify", "to confirm",
        "অপেক্ষা", "দাঁড়ান", "যাচাই", "নিশ্চিত করি", "বিকল্পভাবে", "অন্যভাবে", "আবার দেখি"]

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_number(text):
    """Last number in text as float; understands Bangla digits and thousands commas."""
    if text is None:
        return None
    text = str(text).translate(BN_DIGITS).replace("{,}", "")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    found = NUMBER.findall(text)
    return float(found[-1]) if found else None


def final_answer(text):
    """Answer inside the last \\boxed{...}, else the last number in the text."""
    if "\\boxed{" in text:
        return to_number(text.rsplit("\\boxed{", 1)[1].split("}\n")[0].rsplit("}", 1)[0])
    return to_number(text)


def same(pred, gold):
    return pred is not None and gold is not None and abs(pred - gold) < 1e-6


def bangla_ratio(text):
    bn = sum("\u0980" <= c <= "\u09ff" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    return bn / max(bn + latin, 1)


def chunk_ends(ids, decode, max_chunk_tokens=256, max_chunks=24):
    """Exclusive token indices where each reasoning chunk ends.

    Paragraphs are split on blank lines. A new chunk starts at a paragraph containing
    a cue word, or when the current chunk would exceed max_chunk_tokens.
    """
    breaks = [i + 1 for i, t in enumerate(ids) if "\n\n" in decode([t])]
    if not breaks or breaks[-1] != len(ids):
        breaks.append(len(ids))
    ends, start, prev = [], 0, 0
    for end in breaks:
        paragraph = decode(ids[prev:end]).lower()
        if prev > start and (any(c in paragraph for c in CUES) or end - start > max_chunk_tokens):
            ends.append(prev)
            start = prev
        prev = end
    ends.append(len(ids))
    if len(ends) > max_chunks:  # keep an even spread, always including the last one
        step = (len(ends) - 1) / (max_chunks - 1)
        ends = [ends[round(i * step)] for i in range(max_chunks)]
    return ends
