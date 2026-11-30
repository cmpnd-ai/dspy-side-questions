# Experiments

## Setup

Install the package and the script dependencies from the project root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The scripts read API keys from the environment: `OPENAI_API_KEY` for the reflection LM, `TYPESAFE_API_KEY` for Jev, and `LUNAROUTE_API_KEY` for `students/run.py`. They also load a `.env` file in the project root when one exists. Variables already set in the shell take precedence over the file.

## Scripts

Every script makes live decision-LM and reflection-LM calls, except the chart, aggregate and download scripts. A script overwrites the files in its results folder.

### Benchmarks in the README

| Script | What it runs |
| --- | --- |
| `opspam/run_user.py` | Deceptive hotel reviews, one Choice field. |
| `beemo/run_user.py <model\|expert_edited>` | Human or machine responses. |
| `ghostbuster/run_user.py` | Human or GPT student essays. |
| `legalbench/run_user.py <task>` | One LegalBench subtask. `legalbench/tasks.py` holds the task configs. |
| `circl/run_user.py` | Vulnerability severity, one Score field. |
| `cvss/run_user.py [metric ...]` | One compile per CVSS v3.1 base metric. |
| `summeval/run_user.py` | Summary consistency, one Score field. `summeval/task.py` holds the task text and loader. |
| `multi_output/smoke.py <cvss\|reviews\|hate>` | Small runs on students with several output fields. |
| `students/run.py <djev\|clef-flash\|pplx-decider\|deepseek>` | The hotel-review benchmark on other decision models. `students/luna_baseline.py` runs GPT-6-Luna on it, and `luna_baseline.py` runs it on Beemo and Ghostbuster. |
| `reanchor/run.py [task ...]` | ReAnchor on each benchmark's student, for the chart's ReAnchor bars. |
| `jev_cost.py` | Per-call cost and latency, imported by the runners. |
| `hero_chart.py`, `benchmark_chart.py`, `students_chart.py`, `multi_output_chart.py` | The README charts, drawn from the saved results. `chart_style.py` holds their look and layout. |

### Research scripts

These scripts run the research experiments behind the package design. Most fit a field's combiner to gold labels through `label_fit.py`, which wraps the package's `FieldFit`.

| Script | Question |
| --- | --- |
| `probes/probe.py <cvss\|hatespeech\|helpsteer2>` | How well does Jev answer each field of a several-question benchmark? |
| `cvss/shared.py`, `cvss/reanchor.py` | Does one shared pool of side questions match eight separate compiles? |
| `hatespeech/run.py`, `helpsteer2/run.py` | The shared pool on Score fields, through `shared_pool.py`. |
| `prompts/one_call.py`, `prompts/nominate.py`, `prompts/selection.py`, `prompts/answerer.py`, `prompts/side/shotgun/shotgun.py` | Which teacher prompt, penalty rule and answering model work best? |
| `ablation/prompted.py`, `ablation/rewrite_core.py` | Do the side questions help as prompt text, or folded into the original question? |
| `confidence/coverage.py`, `confidence/features.py` | Does the returned confidence rank answers, and does it help the combiner? |
| `evolve/core_and_side.py` | Does GEPA gain from rewriting the original question too? |
| `legalbench/aggregate.py`, `legalbench/compare.py`, `summeval/aggregate.py`, `summeval/aggregate_compile.py`, `summeval/run_compile.py` | Summaries of the earlier fold-based runs. |

## Data

`download_data.py` fetches each dataset from its public source and writes it to `experiments/data/`, which git ignores. Each source is pinned to the revision behind the published results. The script skips files that already exist, so it is safe to rerun.

```bash
.venv/bin/python experiments/download_data.py                  # all datasets, about 90 MB
.venv/bin/python experiments/download_data.py opspam circl     # selected datasets
```

Set `SIDEQ_DATA_DIR` to write somewhere else. The experiment scripts always read `experiments/data/`.

| Dataset | Source | License | Files in `experiments/data/` | Used by |
| --- | --- | --- | --- | --- |
| `opspam` | [Deceptive Opinion Spam v1.4](https://myleott.com/op-spam.html) (Ott et al.) | CC BY-NC-SA 3.0 | `opspam/reviews.csv` | `opspam/`, `students/`, `multi_output/` |
| `beemo` | [`toloka/beemo`](https://huggingface.co/datasets/toloka/beemo) | MIT | `beemo/responses.csv` | `beemo/` |
| `ghostbuster` | [`vivek3141/ghostbuster-data`](https://github.com/vivek3141/ghostbuster-data), `essay/human` and `essay/gpt` | None stated | `ghostbuster/essays.csv` | `ghostbuster/` |
| `legalbench` | [`nguha/legalbench`](https://huggingface.co/datasets/nguha/legalbench), 18 subtasks | Per subtask; see the dataset card | `legalbench/<task>/test.tsv` | `legalbench/` |
| `circl` | [`CIRCL/vulnerability-scores`](https://huggingface.co/datasets/CIRCL/vulnerability-scores), test split | CC BY 4.0 | `circl/raw/test.parquet`, `circl/probe_100.csv` | `circl/` |
| `cvss` | [`AI4Sec/cti-bench`](https://huggingface.co/datasets/AI4Sec/cti-bench), `cti-vsp.tsv` | CC BY-NC-SA 4.0 | `cvss/raw/cti-vsp.tsv` | `cvss/`, `multi_output/`, `probes/` |
| `hatespeech` | [`ucberkeley-dlab/measuring-hate-speech`](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) | CC BY 4.0 | `hatespeech/raw/measuring-hate-speech.parquet`, `hatespeech/sample.csv` | `multi_output/`, `probes/` |
| `helpsteer2` | [`nvidia/HelpSteer2`](https://huggingface.co/datasets/nvidia/HelpSteer2), train and validation | CC BY 4.0 | `helpsteer2/raw/{train,validation}.jsonl.gz` | `probes/` |
| `summeval` | [`mteb/summeval`](https://huggingface.co/datasets/mteb/summeval) | MIT | `summeval/summeval.parquet` | `summeval/` |

The script converts three sources:

- **opspam:** one row per review, with the label, polarity, hotel and fold taken from the archive's folder and file names.
- **beemo:** three rows per prompt: the human response, the raw model response and the expert-edited model response.
- **ghostbuster:** a human essay and a GPT essay per prompt, which form one pair. A few GPT files start with a "Prompt: … Essay:" header, which the script removes.

The script also writes two derived files:

- **`circl/probe_100.csv`:** the 100 CVEs of the first CIRCL probe, listed in `circl/probe_100_ids.txt`. `circl/run_user.py` keeps them out of its sample.
- **`hatespeech/sample.csv`:** the 900-comment sample of the several-output runs. It leaves out the 100 comments that `probes/probe.py` samples.

Some splits are built on a script's first run. `circl/run_user.py` writes `circl/severity.csv`, `cvss/run_user.py` writes `cvss/vectors.csv`, and `probes/probe.py` writes `<dataset>/probe_100.csv`. Some scripts read another script's output, so run them in this order:

- `cvss/run_user.py` before `multi_output/smoke.py cvss`, which reads `cvss/vectors.csv`.
- `cvss/reanchor.py` before `cvss/shared.py`, which reads `cvss/results/reanchor/`.
- The runners and `reanchor/run.py` before `benchmark_chart.py`, which reads both sets of results.
- The runners, `luna_baseline.py` and `students/luna_baseline.py` before `hero_chart.py`.
- `opspam/run_user.py` before `students/run.py`, which reuses its saved program.
- The runners before `ablation/*` and `confidence/*`, which load each benchmark's saved `results/user/` program.
- `prompts/nominate.py` before `prompts/selection.py`, which reads its question pools.
