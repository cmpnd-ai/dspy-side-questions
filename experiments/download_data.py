"""Download the benchmark datasets into experiments/data/.

Usage: download_data.py [dataset ...]    (default: all)
Datasets: opspam, beemo, ghostbuster, legalbench, circl, cvss, hatespeech, helpsteer2, summeval.

Each dataset is fetched from its public source, pinned to a revision, and written in the layout the
experiment scripts read. The script also writes two derived files that no runner builds:
circl/probe_100.csv and hatespeech/sample.csv. Other splits are built by the runners on their first run.
Files that already exist are skipped, so the script is safe to rerun. Set SIDEQ_DATA_DIR to write
somewhere other than experiments/data/. Sources and licenses are listed in experiments/README.md.
"""

import io
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SIDEQ_DATA_DIR", os.path.join(HERE, "data"))
HF = "https://huggingface.co/datasets"

# Each source is pinned to the revision behind the published results. CIRCL publishes a new snapshot weekly.
REVISIONS = {
    "toloka/beemo": "9c014107fe9b85c4c784c1ce3a43b0b7b0a6d162",
    "nguha/legalbench": "daec8237410aa23e3faf4bc41ad8b3a7e1696826",
    "CIRCL/vulnerability-scores": "58b483351be74f81ece78ff255a329027a6a8863",
    "AI4Sec/cti-bench": "9237e1636ee3e168fbe5ebdcc1c571de0525e568",
    "ucberkeley-dlab/measuring-hate-speech": "5468f6e118396646b02a2f691e771f6b6d9502ea",
    "nvidia/HelpSteer2": "990b2711a36180dd19d9c94b8627844866f8982a",
    "mteb/summeval": "bfc121155064afa2d81b5505682ffc0d96f4334c",
}
GHOSTBUSTER_REVISION = "86ebd72590556a81622986fab736ab9227a948af"

LEGALBENCH_TASKS = [
    "abercrombie", "contract_nli_confidentiality_of_agreement", "contract_nli_permissible_copy",
    "cuad_governing_law", "definition_classification", "hearsay", "international_citizenship_questions",
    "learned_hands_consumer", "learned_hands_crime", "nys_judicial_ethics", "overruling",
    "personal_jurisdiction", *(f"diversity_{i}" for i in range(1, 7)),
]


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "dspy-side-questions-data"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def hf(repo: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/{REVISIONS[repo]}/{path}"


def target(*parts: str) -> str | None:
    """The output path, or None when the file already exists."""
    path = os.path.join(DATA, *parts)
    if os.path.exists(path):
        print(f"  exists  {os.path.relpath(path, DATA)}")
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def download(url: str, *parts: str) -> None:
    path = target(*parts)
    if path:
        data = fetch(url)
        with open(path, "wb") as f:
            f.write(data)
        print(f"  wrote   {os.path.relpath(path, DATA)} ({len(data) / 1e6:.1f} MB)")


def write_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
    print(f"  wrote   {os.path.relpath(path, DATA)} ({len(df)} rows)")


def opspam():
    """Deceptive Opinion Spam v1.4 (Ott et al.), one row per review. Folds group reviews by hotel."""
    path = target("opspam", "reviews.csv")
    if not path:
        return
    archive = zipfile.ZipFile(io.BytesIO(fetch("https://myleott.com/op_spam_v1.4.zip")))
    rows = []
    for name in sorted(archive.namelist()):
        if not name.endswith(".txt") or "fold" not in name:
            continue
        _, polarity, source, fold, file = name.split("/")
        stem = file[:-4]
        rows.append({"id": stem, "label": "Deceptive" if source.startswith("deceptive") else "Truthful",
                     "polarity": polarity.split("_")[0], "hotel": stem.split("_")[1], "fold": int(fold[4:]),
                     "text": archive.read(name).decode("utf-8").strip()})
    write_csv(pd.DataFrame(rows), path)


def beemo():
    """Beemo (toloka/beemo): per prompt, the human response, the model response and its expert edit."""
    path = target("beemo", "responses.csv")
    if not path:
        return
    d = pd.read_parquet(io.BytesIO(fetch(hf("toloka/beemo", "data/train-00000-of-00001.parquet"))))
    rows = [{"prompt_id": r.prompt_id, "category": r.category, "model": r.model, "kind": kind,
             "prompt": r.prompt, "response": response}
            for r in d.itertuples()
            for kind, response in (("human", r.human_output), ("model", r.model_output),
                                   ("expert_edited", r.human_edits))]
    write_csv(pd.DataFrame(rows), path)


def essay_text(raw: str) -> str:
    """An essay without the "Prompt: ... Essay:" header that a few GPT files carry."""
    text = raw.strip()
    if text.startswith("Prompt:"):
        text = text.split("\nEssay:\n", 1)[1] if "\nEssay:\n" in text else text[len("Prompt:"):]
    return text.strip()


def ghostbuster():
    """Ghostbuster student essays (vivek3141/ghostbuster-data): essay i by a student and by GPT form pair i."""
    path = target("ghostbuster", "essays.csv")
    if not path:
        return
    base = f"https://raw.githubusercontent.com/vivek3141/ghostbuster-data/{GHOSTBUSTER_REVISION}/essay"
    jobs = [(i, label, f"{base}/{folder}/{i}.txt") for i in range(1, 1001)
            for label, folder in (("Human", "human"), ("AI", "gpt"))]
    with ThreadPoolExecutor(16) as pool:
        texts = list(pool.map(lambda job: essay_text(fetch(job[2]).decode("utf-8")), jobs))
    write_csv(pd.DataFrame([{"pair": i, "label": label, "text": text}
                            for (i, label, _), text in zip(jobs, texts)]), path)


def legalbench():
    """The LegalBench subtasks in legalbench/tasks.py (nguha/legalbench), test split only."""
    for task in LEGALBENCH_TASKS:
        download(hf("nguha/legalbench", f"data/{task}/test.tsv"), "legalbench", task, "test.tsv")


def circl():
    """CIRCL/vulnerability-scores test split, plus the 100 CVEs of the first probe, which run_user.py excludes."""
    download(hf("CIRCL/vulnerability-scores", "data/test-00000-of-00001.parquet"),
             "circl", "raw", "test.parquet")
    path = target("circl", "probe_100.csv")
    if not path:
        return
    ids = open(os.path.join(HERE, "circl", "probe_100_ids.txt")).read().split()
    d = pd.read_parquet(os.path.join(DATA, "circl", "raw", "test.parquet"))
    d = d[d.source == "cvelistv5"].drop_duplicates("id").set_index("id").loc[ids].reset_index()
    d["severity"] = d.cvss_v3_1.map(lambda s: "Low" if s < 4 else "Medium" if s < 7 else "High" if s < 9 else "Critical")
    write_csv(d[["id", "title", "description", "cvss_v3_1", "severity"]], path)


def cvss():
    """CTIBench-VSP (AI4Sec/cti-bench): NVD descriptions with their CVSS v3.1 vectors."""
    download(hf("AI4Sec/cti-bench", "cti-vsp.tsv"), "cvss", "raw", "cti-vsp.tsv")


def hatespeech():
    """Measuring Hate Speech (ucberkeley-dlab/measuring-hate-speech), and the 900-comment sample of the
    several-output runs, which excludes the 100 comments of probes/probe.py."""
    download(hf("ucberkeley-dlab/measuring-hate-speech", "measuring-hate-speech.parquet"),
             "hatespeech", "raw", "measuring-hate-speech.parquet")
    path = target("hatespeech", "sample.csv")
    if not path:
        return
    names = ["sentiment", "respect", "insult", "humiliate", "status", "dehumanize", "violence", "genocide",
             "attack_defend", "hatespeech"]
    d = pd.read_parquet(os.path.join(DATA, "hatespeech", "raw", "measuring-hate-speech.parquet"))
    g = d.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "first"),
                                    raters=("annotator_id", "nunique"), **{n: (n, "mean") for n in names})
    g = g[(g.raters >= 3) & (g.raters <= 20)]
    # The probe sample: 20 comments from each fifth of the hate speech score, as in probes/probe.py.
    bins = pd.qcut(g.score, 5, labels=False)
    probe = pd.concat([b.sample(20, random_state=0) for _, b in g.assign(bin=bins).groupby("bin")])
    g = g[~g.index.isin(probe.index)]
    g["bin"] = pd.qcut(g.score, 5, labels=False)
    g = pd.concat([b.sample(180, random_state=1) for _, b in g.groupby("bin")]).sample(frac=1, random_state=1)
    for n in names:
        g[n] = g[n].round().astype(int)
    g["part"] = ["test"] * 300 + ["train"] * 400 + ["val"] * 200
    write_csv(g.reset_index()[["comment_id", "text", "score", *names, "part"]], path)


def helpsteer2():
    """HelpSteer2 (nvidia/HelpSteer2), train and validation splits."""
    for split in ("train", "validation"):
        download(hf("nvidia/HelpSteer2", f"{split}.jsonl.gz"), "helpsteer2", "raw", f"{split}.jsonl.gz")


def summeval():
    """SummEval (mteb/summeval): 100 news articles, 16 machine summaries each, with expert ratings."""
    download(hf("mteb/summeval", "data/test-00000-of-00001-35901af5f6649399.parquet"),
             "summeval", "summeval.parquet")


DATASETS = {f.__name__: f for f in (opspam, beemo, ghostbuster, legalbench, circl, cvss, hatespeech, helpsteer2,
                                    summeval)}

if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        sys.exit(f"Unknown datasets: {', '.join(unknown)}. Choose from: {', '.join(DATASETS)}.")
    for name in names:
        print(name)
        DATASETS[name]()
