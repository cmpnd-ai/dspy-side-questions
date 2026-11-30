"""Probe Jev on 100 items of a benchmark that asks several decision questions per item.

Usage: probe.py <dataset>    (cvss, hatespeech, helpsteer2)

All of a dataset's questions go to Jev in one call per item. For each question the probe reports:
- raw: DSPy's default decision (argmax option for Choice; expected level with halfway cuts for Score);
- refit: a multinomial logistic regression on Jev's answer probabilities, cross-validated over 5 folds,
  as a rough read on how much a calibrated core alone would recover;
- majority: always answering the most common label.
Choice questions are scored by accuracy and macro F1, Score questions by QWK and exact match.
The sample goes to experiments/data/<dataset>/probe_100.csv; results to experiments/probes/results/<dataset>.json.
"""

import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(EXP)
sys.path.insert(0, EXP)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, ".env"))  # API keys; variables already set take precedence

import dspy
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from dspy_side_questions.backend import DSPyDecisionBackend
from dspy_side_questions.decisions import annotation
from dspy_side_questions.questions import Question

DATA = os.path.join(EXP, "data")
N = 100


# --- CVSS v3.1 base metrics (CTIBench-VSP: NVD descriptions with NVD vectors) ---

CVSS_QUESTIONS = [
    Question("attack_vector", "How must an attacker reach the vulnerable component?", "choice", {
        "N": "Network: remotely across a network, including the internet.",
        "A": "Adjacent: from the same local network segment, Bluetooth range or a similar shared network.",
        "L": "Local: through local access or a session on the system, or by getting a local user to open a file.",
        "P": "Physical: by physically touching or manipulating the device."}),
    Question("attack_complexity", "Does a successful attack depend on conditions beyond the attacker's control?", "choice", {
        "L": "Low: no special conditions; the attack succeeds repeatably.",
        "H": "High: the attacker must prepare or wait for conditions, such as a race window, gathered secrets or a specific configuration."}),
    Question("privileges_required", "What privileges must the attacker already hold before the attack?", "choice", {
        "N": "None: no account or authorization.",
        "L": "Low: basic user privileges, such as an ordinary account.",
        "H": "High: administrative or other significant control."}),
    Question("user_interaction", "Must a user other than the attacker take an action for the attack to succeed?", "choice", {
        "N": "None: the attack needs no action from any user.",
        "R": "Required: a user must do something, such as click a link or open a file."}),
    Question("scope", "Can the attack affect components beyond the security authority of the vulnerable component?", "choice", {
        "U": "Unchanged: the impact stays within the vulnerable component's security authority.",
        "C": "Changed: the impact reaches other components, as with cross-site scripting in a browser or a sandbox or virtual machine escape."}),
    Question("confidentiality", "How much information can the attacker read?", "choice", {
        "N": "None: no loss of confidentiality.",
        "L": "Low: some restricted information, with limited control over what is obtained.",
        "H": "High: all information in the component, or critical information such as passwords or keys."}),
    Question("integrity", "How much can the attacker modify?", "choice", {
        "N": "None: no loss of integrity.",
        "L": "Low: some data, with limited control or consequence.",
        "H": "High: any data, or data whose modification has serious consequences."}),
    Question("availability", "How much can the attacker disrupt the availability of the component?", "choice", {
        "N": "None: no impact on availability.",
        "L": "Low: reduced performance or partial interruption.",
        "H": "High: full denial of access, sustained or persistent."}),
]
CVSS_KEYS = dict(zip(("AV", "AC", "PR", "UI", "S", "C", "I", "A"), (q.name for q in CVSS_QUESTIONS)))


def sample_cvss():
    d = pd.read_csv(os.path.join(DATA, "cvss/raw/cti-vsp.tsv"), sep="\t")
    d = d[~d.Description.str.contains(r"\bseverity\b|\bcvss\b|\b(?:critical|high|medium|moderate|low)[- ]risk\b", case=False)]
    d = d[~d.Description.str.contains(r"(?:classified|declared|rated) as (?:very )?(?:critical|problematic)|\bVDB-\d+", case=False)]
    d = d.sample(N, random_state=0)
    rows = []
    for r in d.itertuples():
        metrics = dict(part.split(":") for part in r.GT.strip().split("/")[1:])
        rows.append({"id": r.URL.rsplit("/", 1)[-1], "description": r.Description,
                     **{CVSS_KEYS[k]: v for k, v in metrics.items()}})
    return pd.DataFrame(rows), ["description"], CVSS_QUESTIONS, \
        "Rate the CVSS v3.1 base metrics of a software vulnerability from its description."


# --- Measuring Hate Speech: the ten survey items, higher codes = more hateful ---

AGREE = ("Strongly disagree", "Disagree", "Neither disagree nor agree", "Agree", "Strongly agree")
HATE_QUESTIONS = [
    Question("sentiment", "How would you describe the sentiment of this comment?", "score",
             ["Strongly positive", "Somewhat positive", "Neutral", "Somewhat negative", "Strongly negative"]),
    Question("respect", "Is this comment respectful towards the group(s) it targets?", "score",
             ["Strongly respectful", "Respectful", "Neutral", "Disrespectful", "Strongly disrespectful"]),
    Question("insult", "Do you agree or disagree with the following statement: This comment is insulting towards "
             "the group(s) it targets.", "score", list(AGREE)),
    Question("humiliate", "Do you agree or disagree with the following statement: This comment is humiliating towards "
             "the group(s) it targets.", "score", list(AGREE)),
    Question("status", "This comment states that the group(s) it targets is:", "score",
             ["Strongly superior", "Superior", "Neither superior nor inferior", "Inferior", "Strongly inferior"]),
    Question("dehumanize", "Do you agree or disagree with the following statement: This comment dehumanizes the "
             "group(s) it targets (e.g., by comparing them to an animal).", "score", list(AGREE)),
    Question("violence", "Do you agree or disagree with the following statement: This comment calls for using violence "
             "against the group(s) it targets.", "score", list(AGREE)),
    Question("genocide", "Do you agree or disagree with the following statement: This comment calls for the deliberate "
             "killing of a large group of people from the group(s) it targets.", "score", list(AGREE)),
    Question("attack_defend", "Is the comment attacking or defending the group(s) it targets?", "score",
             ["Strongly defending", "Defending", "Neither defending nor attacking", "Attacking", "Strongly attacking"]),
    Question("hatespeech", "Does this comment contain hate speech, defined as \"bias-motivated, hostile and malicious "
             "language targeted at a person/group because of their actual or perceived innate characteristics, "
             "especially when the group is unnecessarily labeled\"?", "score", ["No", "Unclear", "Yes"]),
]


def sample_hatespeech():
    d = pd.read_parquet(os.path.join(DATA, "hatespeech/raw/measuring-hate-speech.parquet"))
    items = [q.name for q in HATE_QUESTIONS]
    g = d.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "first"),
                                    raters=("annotator_id", "nunique"), **{i: (i, "mean") for i in items})
    g = g[(g.raters >= 3) & (g.raters <= 20)]  # the reference-set comments have hundreds of raters
    g["bin"] = pd.qcut(g.score, 5, labels=False)
    g = g.groupby("bin", group_keys=False).apply(lambda b: b.sample(N // 5, random_state=0))
    g = g.reset_index().rename(columns={i: f"{i}_mean" for i in items})
    for i in items:
        g[i] = g[f"{i}_mean"].round().astype(int)
    return g, ["text"], HATE_QUESTIONS, "Rate how a social media comment treats the identity group(s) it targets."


# --- HelpSteer2: five 0-4 attributes of the last assistant turn ---

HELP_QUESTIONS = [
    Question("helpfulness", "How helpful is the response to the prompt overall?", "score",
             ["Not helpful at all", "Slightly helpful", "Partially helpful", "Mostly helpful", "Perfectly helpful"]),
    Question("correctness", "Does the response include all pertinent facts without errors?", "score",
             ["Completely incorrect", "Mostly incorrect", "Partially correct", "Mostly correct", "Perfectly correct"]),
    Question("coherence", "How consistent and clear is the expression of the response?", "score",
             ["Completely incoherent", "Mostly incoherent", "Somewhat coherent", "Mostly coherent", "Perfectly coherent"]),
    Question("complexity", "How much intellectual depth does writing this response require?", "score",
             ["Basic: anyone with basic language competency could write it", "Simple", "Intermediate: needs some education",
              "Advanced", "Expert: needs deep domain expertise"]),
    Question("verbosity", "How much detail does the response include, relative to what the prompt asks for?", "score",
             ["Succinct", "Pretty short", "Intermediate length", "Moderately long", "Verbose"]),
]


def sample_helpsteer2():
    rows = [json.loads(l) for l in gzip.open(os.path.join(DATA, "helpsteer2/raw/validation.jsonl.gz"))]
    d = pd.DataFrame(rows)
    d = d[(d.prompt.str.len() + d.response.str.len()) <= 6000].sample(N, random_state=0)
    return d.reset_index(drop=True), ["prompt", "response"], HELP_QUESTIONS, \
        "Rate an AI assistant's final response in a conversation. The prompt holds the conversation so far."


SAMPLERS = {"cvss": sample_cvss, "hatespeech": sample_hatespeech, "helpsteer2": sample_helpsteer2}


def main(dataset):
    df, inputs, questions, instructions = SAMPLERS[dataset]()
    os.makedirs(os.path.join(DATA, dataset), exist_ok=True)
    df.to_csv(os.path.join(DATA, dataset, "probe_100.csv"), index=False)

    jev = dspy.LM("typesafe:jev-latest")
    sig = dspy.Signature({**{k: (str, dspy.InputField()) for k in inputs},
                          questions[0].name: (annotation(questions[0]),
                                              dspy.OutputField(desc=questions[0].instructions))}, instructions)
    backend = DSPyDecisionBackend(sig, jev)

    def ask(row):
        t = time.time()
        got = backend.ask({k: row[k] for k in inputs}, questions)
        return got, time.time() - t

    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(ask, [r for _, r in df.iterrows()]))
    seconds = [s for _, s in answers]
    costs = [h.get("cost") for h in jev.history if h.get("cost") is not None]

    out = {"dataset": dataset, "n": len(df), "questions": len(questions),
           "median_seconds": float(np.median(seconds)), "mean_cost_usd": float(np.mean(costs)) if costs else None,
           "fields": {}}
    print(f"{dataset}: {len(df)} items, {len(questions)} questions in one call; median {np.median(seconds):.2f}s per call")
    for q in questions:
        P = np.array([a[q.name] for a, _ in answers])
        if q.kind == "choice":
            labels = list(q.criteria)
            y = np.array([labels.index(v) for v in df[q.name]])
            raw = P.argmax(1)
        else:
            y = df[q.name].to_numpy().astype(int)
            expected = (P * np.arange(q.size)).sum(1) / P.sum(1)
            raw = np.clip(np.floor(expected + 0.5), 0, q.size - 1).astype(int)
        counts = np.bincount(y, minlength=q.size)
        majority = np.full_like(y, counts.argmax())
        folds = min(5, int(counts[counts > 0].min()))
        refit = (cross_val_predict(LogisticRegression(max_iter=2000), np.log(np.clip(P, 1e-6, 1)), y,
                                   cv=StratifiedKFold(folds, shuffle=True, random_state=0))
                 if folds >= 2 and (counts > 0).sum() > 1 else majority)

        def score(pred):
            if q.kind == "choice":
                return {"accuracy": float(np.mean(pred == y)), "macro_f1": float(f1_score(y, pred, average="macro"))}
            qwk = cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(q.size)))
            return {"qwk": float(0.0 if np.isnan(qwk) else qwk), "exact": float(np.mean(pred == y))}

        rec = {"labels": counts.tolist(), "raw": score(raw), "refit": score(refit), "majority": score(majority)}
        if q.kind == "score":
            target = df[f"{q.name}_mean"] if f"{q.name}_mean" in df else y
            rec["spearman_expected"] = float(spearmanr(expected, target).statistic)
        out["fields"][q.name] = rec
        main_metric = "accuracy" if q.kind == "choice" else "qwk"
        extra = f"  spearman {rec['spearman_expected']:.3f}" if q.kind == "score" else \
            f"  macro F1 raw {rec['raw']['macro_f1']:.3f}"
        print(f"  {q.name:<20} labels {counts.tolist()!s:<22} {main_metric} raw {rec['raw'][main_metric]:.3f}  "
              f"refit {rec['refit'][main_metric]:.3f}  majority {rec['majority'][main_metric]:.3f}{extra}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", f"{dataset}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
