"""Build the pilot sets from your three GSM8K CSV files.

train_en        English training problems for the probe (from train.csv)
test_bn         Bangla problems from train_bn.csv, never used in training
test_en         the English originals of exactly those problems (from train.csv)
test_enofficial problems from the official GSM8K test.csv
"""
import argparse, csv, json, random, sys
from pathlib import Path
from common import to_number

p = argparse.ArgumentParser()
p.add_argument("--train_csv", default="raw/gsm8k train.csv")
p.add_argument("--bn_csv", default="raw/gsm8k train_bn.csv")
p.add_argument("--test_csv", default="raw/gsm8k test.csv")
p.add_argument("--n_train", type=int, default=400)
p.add_argument("--n_test", type=int, default=250)
p.add_argument("--n_official", type=int, default=250, help="0 skips test.csv")
p.add_argument("--q_col", help="question column in the Bangla file")
p.add_argument("--a_col", help="answer column in the Bangla file")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
csv.field_size_limit(10**7)


def load(path, q_col=None, a_col=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0])
    print(f"{path}: {len(rows)} rows, columns {cols}")
    q = q_col or next((c for c in ["question_bn", "bn_question", "question"] if c in cols), None)
    ans = a_col or next((c for c in ["answer_bn", "bn_answer", "answer"] if c in cols), None)
    if q not in cols or ans not in cols:
        sys.exit(f"Column not found in {path}. Set --q_col and --a_col.")
    return [{"question": r[q].strip(), "gold": to_number(r[ans].split("####")[-1])} for r in rows]


def save(name, rows):
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"data/{name}.jsonl: {len(rows)} problems")


train, bn = load(a.train_csv), load(a.bn_csv, a.q_col, a.a_col)

# Row i of the Bangla file must be a translation of row i of train.csv
both = [i for i in range(min(len(train), len(bn))) if bn[i]["gold"] is not None]
agree = sum(bn[i]["gold"] == train[i]["gold"] for i in both) / max(len(both), 1)
print(f"Answers matching row by row: {agree:.1%}")
if agree < 0.95:
    sys.exit("The Bangla and English rows are not aligned. Do not continue; check the row order.")
usable = [i for i in both if bn[i]["gold"] == train[i]["gold"] and bn[i]["question"]]

rng = random.Random(a.seed)
test_ids = sorted(rng.sample(usable, min(a.n_test, len(usable))))
rest = [i for i in range(len(train)) if i not in set(test_ids) and train[i]["gold"] is not None]
train_ids = rng.sample(rest, min(a.n_train, len(rest)))

Path("data").mkdir(exist_ok=True)
for old in Path("data").glob("*.jsonl"):  # only removes files made by this script
    old.unlink()
save("train_en", [{"id": i, **train[i]} for i in train_ids])
save("test_en", [{"id": i, **train[i]} for i in test_ids])
save("test_bn", [{"id": i, **bn[i]} for i in test_ids])
if a.n_official:
    save("test_enofficial", [{"id": i, **r} for i, r in enumerate(load(a.test_csv)[:a.n_official])])