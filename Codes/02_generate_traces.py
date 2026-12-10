"""Generate full chain-of-thought traces. Safe to re-run: finished problems are skipped."""
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import PROMPT_SUFFIX, read_jsonl, append_jsonl, final_answer, same, bangla_ratio

p = argparse.ArgumentParser()
p.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--max_new_tokens", type=int, default=2048)
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    a.model, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()


def build_prompt(question):
    text = tok.apply_chat_template([{"role": "user", "content": question + PROMPT_SUFFIX}],
                                   tokenize=False, add_generation_prompt=True)
    return text if text.rstrip().endswith("<think>") else text + "<think>\n"


for path in sorted(Path("data").glob("*.jsonl")):
    out = Path("traces") / path.name
    done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in read_jsonl(path) if r["id"] not in done]
    for i in range(0, len(todo), a.batch_size):
        batch = todo[i:i + a.batch_size]
        enc = tok([build_prompt(r["question"]) for r in batch], return_tensors="pt",
                  padding=True, add_special_tokens=False,
                  return_token_type_ids=False).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        rows = []
        for j, r in enumerate(batch):
            ids = gen[j, enc.input_ids.shape[1]:].tolist()
            finished = tok.eos_token_id in ids
            if finished:
                ids = ids[:ids.index(tok.eos_token_id)]
            text = tok.decode(ids)
            finished = finished and "</think>" in text
            pred = final_answer(text.split("</think>")[-1]) if finished else None
            rows.append({**r, "prompt": build_prompt(r["question"]), "gen_ids": ids, "text": text,
                         "finished": finished, "correct": same(pred, r["gold"]),
                         "bn_ratio": bangla_ratio(text.split("</think>")[0])})
        append_jsonl(out, rows)
        print(f"{path.stem}: {min(i + a.batch_size, len(todo))}/{len(todo)}", flush=True)
    all_rows = read_jsonl(out)
    ok = [r for r in all_rows if r["finished"]]
    print(f"== {path.stem}: finished {len(ok)}/{len(all_rows)}, "
          f"accuracy on finished {sum(r['correct'] for r in ok) / max(len(ok), 1):.1%}, "
          f"Bangla share of reasoning {sum(r['bn_ratio'] for r in ok) / max(len(ok), 1):.1%}")
