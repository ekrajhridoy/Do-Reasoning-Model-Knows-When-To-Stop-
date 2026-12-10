"""Download English GSM8K (probe training) and MGSM en/bn/de (paired testing)."""
import argparse, csv, io, json, random, urllib.request
from pathlib import Path
from common import read_jsonl, to_number

GSM_TRAIN = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"
MGSM = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{}.tsv"


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def load_file(path):
    """Read .csv, .tsv, .json or .jsonl into a list of dicts."""
    if path.endswith((".csv", ".tsv")):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if path.endswith(".tsv") else ","))
    if path.endswith(".json"):
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    return read_jsonl(path)


def pick(rows, wanted, candidates, path):
    for name in [wanted] if wanted else candidates:
        if name in rows[0]:
            return name
    raise SystemExit(f"{path}: column not found. Columns are {list(rows[0])}; set --q_col / --a_col.")


def load_pairs(path, q_col=None, a_col=None):
    rows = load_file(path)
    q = pick(rows, q_col, ["question_bn", "bn_question", "question"], path)
    ans = pick(rows, a_col, ["answer", "answer_bn", "gold"], path)
    return [(r[q], r[ans]) for r in rows]


def save(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{path}: {len(rows)} problems")


p = argparse.ArgumentParser()
p.add_argument("--n_train", type=int, default=400)
p.add_argument("--n_test", type=int, default=250)
p.add_argument("--langs", nargs="+", default=["en", "bn", "de"])
p.add_argument("--bn_file", help="your translations: .csv, .tsv, .json or .jsonl")
p.add_argument("--en_file", help="English originals of the same problems (columns question,answer)")
p.add_argument("--q_col", help="question column in --bn_file")
p.add_argument("--a_col", help="answer column in --bn_file")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
Path("data").mkdir(exist_ok=True)

own_en = load_pairs(a.en_file) if a.en_file else None

train = [json.loads(x) for x in fetch(GSM_TRAIN).splitlines() if x.strip()]
if own_en:  # never train on a problem that is also in your test set
    held_out = {" ".join(q.split()) for q, _ in own_en}
    train = [r for r in train if " ".join(r["question"].split()) not in held_out]
random.Random(a.seed).shuffle(train)
save("data/train_en.jsonl", [{"id": i, "question": r["question"],
                              "gold": to_number(r["answer"].split("####")[-1])}
                             for i, r in enumerate(train[:a.n_train])])

for lang in a.langs:
    if lang == "bn" and a.bn_file:
        pairs = load_pairs(a.bn_file, a.q_col, a.a_col)
    elif lang == "en" and own_en:
        pairs = own_en
    else:
        reader = csv.reader(io.StringIO(fetch(MGSM.format(lang))), delimiter="\t", quoting=csv.QUOTE_NONE)
        pairs = [(row[0].strip('"'), row[1]) for row in reader if len(row) >= 2]
    save(f"data/test_{lang}.jsonl", [{"id": i, "question": q, "gold": to_number(str(g).split("####")[-1])}
                                     for i, (q, g) in enumerate(pairs[:a.n_test])])
