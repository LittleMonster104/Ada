# AdaCoalition: Adaptive Coalition Formation for Multi-Hop Question Answering

When the participants and messages stay fixed, does choosing different partners for each question improve the answer? This repository contains the experiments and numerical results for studying that question on HotpotQA and MuSiQue.

The primary experiment evaluates every reciprocal pairing of four roles. It compares the learned selector with a fitted fixed pairing, local reuse, broadcast and other controls. The follow-ups test both readers on matched inputs, replace lexical receiver scores with MiniLM similarity, and enumerate up to 945 matchings with deterministic roles. The receiving fields score evidence; they are not autonomous conversational agents.

## Quick start: reproduce the tables

Use **Python 3.11** and run the following commands from the repository root. The numerical replay requires only NumPy. It does not download data, invoke a model, require a GPU or use an API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -I -B verify.py
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell.

The verifier checks the study files against `SHA256SUMS`, runs 38 tests, regenerates the 21 LaTeX table bodies and five JSON summaries in a temporary directory, and compares them with [the checked results](study/tables/). To keep the regenerated files, pass a new output path:

```bash
python -I -B verify.py --output regenerated
```

The destination must not exist. The verifier never overwrites the reference results. The original numerical environment used Python 3.11.7 and NumPy 2.4.6. Exact output checks may expose differences in numerical libraries on other platforms. The manifest describes the archived experiment files, not new runs or edited implementations. Git should preserve LF line endings as specified in `.gitattributes`.

## What can be reproduced?

| Goal | Entry point | Additional inputs |
| --- | --- | --- |
| Recompute statistics and tables from recorded scores | [verify.py](verify.py) | None after installing NumPy |
| Rebuild the question panels and lexical controls | [panel.py](study/panel.py), [check_panel.py](study/check_panel.py), [controls.py](study/controls.py) | Public training files and PyArrow |
| Evaluate larger matching spaces | [pools.py](study/pools.py) | Same public training files and PyArrow |
| Recompute semantic receiver scores | [receivers.py](study/receivers.py) | Training files and the pinned MiniLM snapshot |
| Generate new sender and reader responses | [experiment.py](study/experiment.py), [senders.py](study/senders.py), [validation.py](study/validation.py), [fresh_readers.py](study/fresh_readers.py), [reader9.py](study/reader9.py) | Public files, local Ollama and the specified Qwen models |
| Check ranking changes on a fresh run | [crossing.py](study/crossing.py) | Local selection caches, public files and MiniLM |

For optional runs, install `python -m pip install -r requirements-optional.txt` from the repository root. Follow the [reproduction guide](study/README.md) for dataset sources, file hashes, model versions, commands and compute limits. Commands in that guide run **inside `study/`**. Only explicit `--live` commands generate responses. Store raw data and private model caches outside the repository.

## Reading the results

The main panels contain 96 fitting and 128 evaluation questions per corpus, selected from public training data. The 64-question rule-sender reading subset overlaps those evaluation panels. The LLM-sender study uses both readers on the original 256 evaluation questions and separately on 128 new MuSiQue development questions. These are controlled samples, not official benchmark test scores.

| Analysis | Numerical summary | Study notes |
| --- | --- | --- |
| Retrieval, message ablations, rule-sender reading and costs | [summary.json](study/tables/summary.json) | [Analysis code](study/analyze.py) |
| LLM sentence selection and reassignment controls | [supplement.json](study/tables/supplement.json), [alignment.json](study/tables/alignment.json) | [Sender analysis](study/sender_stats.py), [alignment analysis](study/alignment.py) |
| Frozen-selector replication, fitting sensitivity and semantic receivers | [validation.json](study/tables/validation.json) | [Validation protocol](study/protocol.md) |
| Matched readers, ranking diagnostics and larger role pools | [matched.json](study/tables/matched.json) | [Reader plan](study/reader9_plan.md), [pool plan](study/pool_plan.md) |

Most switches in the primary evaluation leave the evidence unchanged. A change in retrieved support does not guarantee a better answer. The larger-pool analysis distinguishes gains over a fitted fixed pairing from gains over an adaptive selector restricted to fewer choices with the same roles.

## Data and usage

The repository contains code, experimental protocols, hashed exclusion keys and derived numerical results. It does not contain benchmark passages, model weights, raw response caches, manuscript files or review correspondence. Offline replay verifies statistics from stored scores; it cannot independently establish the contents of the original answers. New model generations can differ.

See the [reproduction guide](study/README.md) for the applicable dataset and model terms and the assistance disclosure. This repository does not grant an additional software or data license.
