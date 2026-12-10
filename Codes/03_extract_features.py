"""Cut traces into chunks, save hidden states at each chunk end, and label each chunk."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import FORCE_SUFFIX, read_jsonl, append_jsonl, to_number, same, chunk_ends

p = argparse.ArgumentParser()
p.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
p.add_argument("--batch_size", type=int, default=8)
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    a.model, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
encode = lambda s: tok(s, add_special_tokens=False).input_ids
force_ids = encode(FORCE_SUFFIX)


def forced_answers(prefixes):
    """Stop thinking at each prefix and make the model answer now."""
    preds = []
    for i in range(0, len(prefixes), a.batch_size):
        batch = [x + force_ids for x in prefixes[i:i + a.batch_size]]
        width = max(map(len, batch))
        ids = torch.tensor([[pad] * (width - len(x)) + x for x in batch], device=device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch], device=device)
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=24,
                                 do_sample=False, pad_token_id=pad)
        preds += [to_number(tok.decode(g[width:], skip_special_tokens=True).split("}")[0]) for g in gen]
    return preds


Path("features").mkdir(exist_ok=True)
for path in sorted(Path("traces").glob("*.jsonl")):
    X, y, pid, tokens = [], [], [], []
    meta_path = Path("features") / f"{path.stem}.meta.jsonl"
    meta_path.unlink(missing_ok=True)
    rows = [r for r in read_jsonl(path) if r["finished"]]
    for n, r in enumerate(rows, 1):
        end_id = encode("</think>")[0]
        if end_id not in r["gen_ids"]:
            continue
        think = r["gen_ids"][:r["gen_ids"].index(end_id)]
        if not think:
            continue
        prompt = encode(r["prompt"])
        ends = chunk_ends(think, tok.decode)
        with torch.no_grad():
            hidden = model.base_model(torch.tensor([prompt + think], device=device),
                                      output_hidden_states=True, use_cache=False).hidden_states
        pos = [len(prompt) + e - 1 for e in ends]
        X.append(torch.stack([h[0, pos] for h in hidden], dim=1).float().cpu().numpy().astype(np.float16))
        del hidden
        preds = forced_answers([prompt + think[:e] for e in ends])
        y += [int(same(v, r["gold"])) for v in preds]
        pid += [r["id"]] * len(ends)
        tokens += ends
        append_jsonl(meta_path, [{"id": r["id"], "full_correct": int(r["correct"]),
                                  "full_tokens": len(think), "bn_ratio": r["bn_ratio"]}])
        if n % 20 == 0 or n == len(rows):
            print(f"{path.stem}: {n}/{len(rows)}", flush=True)
    if not X:
        print(f"{path.stem}: no usable traces, skipped")
        continue
    np.savez(Path("features") / f"{path.stem}.npz", X=np.concatenate(X), y=np.array(y),
             pid=np.array(pid), tokens=np.array(tokens))
    print(f"== {path.stem}: {len(y)} chunks, {np.mean(y):.1%} positive")
