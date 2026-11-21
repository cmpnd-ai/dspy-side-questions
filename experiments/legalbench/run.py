"""LegalBench subtasks: task configs, data loading and stratified folds."""

import csv
import os
import random
import sys

sys.path.insert(0, "/Users/dbreunig/Development/cmpnd/dspy-question-decompose")
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # experiments/

from dotenv import dotenv_values

env = dotenv_values("/Users/dbreunig/Development/cmpnd/grand-comfort-bench/.env")
os.environ["OPENAI_API_KEY"] = env["OPENAI_API_KEY"]
os.environ["TYPESAFE_API_KEY"] = env["TYPESAFE_API_KEY"]


YN = {"Yes": "Yes.", "No": "No."}
TASKS = {
    "abercrombie": dict(
        key="text", input_desc="A trademark and the product it is used for.",
        instructions="Classify a trademark on the Abercrombie spectrum of distinctiveness.",
        question="What is the type of mark?",
        criteria={"generic": "The mark is the common name for the product.",
                  "descriptive": "The mark describes a purpose, nature, or attribute of the product.",
                  "suggestive": "The mark suggests or implies a quality or characteristic of the product.",
                  "arbitrary": "The mark is a real English word that has no relation to the product.",
                  "fanciful": "The mark is an invented word."}),
    "contract_nli_confidentiality_of_agreement": dict(
        key="text", input_desc="A clause from a non-disclosure agreement.",
        instructions="Identify if the clause provides that the Receiving Party shall not disclose the fact that Agreement was agreed or negotiated.",
        question="Does the clause provide that the Receiving Party shall not disclose the fact that the Agreement was agreed or negotiated?"),
    "contract_nli_permissible_copy": dict(
        key="text", input_desc="A clause from a non-disclosure agreement.",
        instructions="Identify if the clause provides that the Receiving Party may create a copy of some Confidential Information in some circumstances.",
        question="Does the clause provide that the Receiving Party may create a copy of some Confidential Information in some circumstances?"),
    "cuad_governing_law": dict(
        key="text", input_desc="A clause from a commercial contract.",
        instructions="Identify if the clause specifies which state or country's law governs the contract.",
        question="Does the clause specify which state/country's law governs the contract?"),
    "definition_classification": dict(
        key="text", input_desc="A sentence from a court opinion.",
        instructions="Identify if the sentence defines a term.",
        question="Does the sentence define a term?"),
    "hearsay": dict(
        key="text", input_desc="A piece of evidence and the issue it is offered to prove.",
        instructions="Hearsay is an out-of-court statement introduced to prove the truth of the matter asserted.",
        question="Is there hearsay?"),
    "international_citizenship_questions": dict(
        key="question", input_desc="A question about citizenship law.",
        instructions="Answer the question considering the state of international law on January 1st, 2020.",
        question="What is the answer to the question?"),
    "learned_hands_consumer": dict(
        key="text", input_desc="A post from someone seeking legal help.",
        instructions="Classify the legal issue described in the post.",
        question="Does the post discuss issues people face regarding money, insurance, consumer goods and contracts, taxes, and small claims about quality of service?"),
    "learned_hands_crime": dict(
        key="text", input_desc="A post from someone seeking legal help.",
        instructions="Classify the legal issue described in the post.",
        question="Does the post discuss issues in the criminal system including when people are charged with crimes, go to a criminal trial, go to prison, or are a victim of a crime?"),
    "nys_judicial_ethics": dict(
        key="question", input_desc="A question sent to the committee.",
        instructions="Imagine you are the New York State Unified Court System Advisory Committee on Judicial Ethics. You've received the following question.",
        question="What is the committee's answer to the question?"),
    "overruling": dict(
        key="text", input_desc="A sentence from a court opinion.",
        instructions="Identify if the sentence contains language overruling a previous case.",
        question="Does the sentence contain language overruling a previous case?"),
    "personal_jurisdiction": dict(
        key="text", input_desc="A fact pattern describing a lawsuit.",
        instructions=("There is personal jurisdiction over a defendant in the state where the defendant is domiciled, or when "
                      "(1) the defendant has sufficient contacts with the state, such that they have availed itself of the "
                      "privileges of the state and (2) the claim arises out of the nexus of the defendant's contacts with the state."),
        question="Is there personal jurisdiction?"),
}
for _i in range(1, 7):
    TASKS[f"diversity_{_i}"] = dict(
        key="text", input_desc="A fact pattern describing a lawsuit.",
        instructions=("Diversity jurisdiction exists when there is (1) complete diversity between plaintiffs and "
                      "defendants, and (2) the amount-in-controversy (AIC) is greater than $75k."),
        question="Is there diversity jurisdiction?")
CAP = 300


def load(task):
    csv.field_size_limit(1 << 30)
    rows = list(csv.DictReader(open(f"{S}/data/legalbench/{task}/test.tsv", encoding="utf-8"), delimiter="\t"))
    rng = random.Random(f"{task}-sample")
    if len(rows) > CAP:  # stratified cap
        by = {}
        for r in rows:
            by.setdefault(r["answer"], []).append(r)
        keep = []
        for label, group in sorted(by.items()):
            rng.shuffle(group)
            keep += group[: round(CAP * len(group) / len(rows))]
        rows = keep
    return rows


def stratified_folds(rows, k, seed):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    order.sort(key=lambda i: rows[i]["answer"])
    fold = [0] * len(rows)
    for pos, i in enumerate(order):
        fold[i] = pos % k
    return fold

