# AdaCoalition: Adaptive Coalition Formation for Multi-Hop Question Answering

This repository contains the experimental code and numerical records for HotpotQA and MuSiQue. The fixed-budget study asks whether selecting a different sender for each candidate retrieves more supporting evidence than using one sender for the whole question. It evaluates all policies with four returned paragraphs. The exact-set experiments use a different budget and are exploratory.

## Quick start

To check the first-sender analysis in Section 6.3, run this command from the repository root with Python 3.11. It needs only the standard library.

```sh
python3 -I -B study/first_sender.py
```

For the complete offline replay, use a fresh Python 3.11 environment. The commands below use a POSIX shell. A CPU build of PyTorch is sufficient. After installation, replay needs no network access, datasets, pretrained weights, GPU or model server.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -I -B verify.py --output regenerated
```

[verify.py](verify.py) checks the release manifest, runs 147 tests, and regenerates 41 LaTeX table bodies and five JSON summaries. It compares them byte-for-byte with the [reference outputs](study/tables/), checks the [first-sender diagnostic](study/first_sender.json), and renders Figure 3. The table bodies include supplementary diagnostics; some appear together in a single numbered table. The output directory must be new. Omit `--output regenerated` to verify in a temporary directory only.

The reference environment used Python 3.11.7 and the package versions in [requirements.txt](requirements.txt). Numerical libraries can affect rounding and PDF renderers may produce different bytes on other platforms. The manifest records the original release; use a separate copy for modified experiments. Preserve LF line endings when checking out the files.

## Map to the paper

| Result | Code | Reference |
| --- | --- | --- |
| Table 1: 16 policies, fixed four paragraphs | [main_report.py](study/main_report.py) | [maincompare.tex](study/tables/maincompare.tex) |
| Table 2: matched sender policies and holdout | [matched_routing.py](study/matched_routing.py), [routing_report.py](study/routing_report.py) | [routing.tex](study/tables/routing.tex) |
| Table 3: two readers on four policies | [routing_readers.py](study/routing_readers.py) | [expanded.tex](study/tables/expanded.tex) |
| Section 6.3: which changes affect supports? | [first_sender.py](study/first_sender.py) | [first_sender.json](study/first_sender.json) |
| Figure 3: paired coverage differences | [main_report.py](study/main_report.py) | [paired.tex](study/tables/paired.tex) |
| Support counts and retrieval time | [depth_report.py](study/depth_report.py), [bridge_timing.py](study/bridge_timing.py) | [depth.tex](study/tables/depth.tex) |
| Reader validity and passage overlap | [routing_report.py](study/routing_report.py) | [validexpanded.tex](study/tables/validexpanded.tex), [grouped.tex](study/tables/grouped.tex) |
| Reciprocal pairings and sample size | [experiment.py](study/experiment.py), [routing_curve.py](study/routing_curve.py) | [switch.tex](study/tables/switch.tex), [curve.tex](study/tables/curve.tex) |
| Exploratory exact-set retrieval | [chain_report.py](study/chain_report.py), [set_report.py](study/set_report.py), [span_report.py](study/span_report.py) | [fullcompare.tex](study/tables/fullcompare.tex) |

Table 1 measures retrieval on 256 development questions per corpus and answer quality on the first 64. Table 3 extends four policies to all 256, including those 64. The 650-question HotpotQA holdout comes from the public training archive, not an official test split. The 2,161-question MuSiQue remainder is a reanalysis. Do not pool these panels or supply grading labels to a predictor.

First uses only the top-ranked sender. Single and Bridge use the same conditional scores, but Single chooses one sender per question while Bridge can choose per candidate. On the holdout, First covers 639 questions and Bridge covers 641. Of their 38 changed sets, 36 differ only in distractors. Single and Bridge cover the same 641 questions. These are observations on this sample, not a claim of population equivalence.

## Reconstructing experiments

The [experiment guide](study/README.md) describes source data, input hashes, checkpoints, fitting, scoring and individual commands. Optional reconstruction dependencies are in [requirements-optional.txt](requirements-optional.txt). Some original inference and timing runs require MPS; the numerical replay does not. Live reader runs require separately obtained local models and Ollama. New generations and timings can differ from the recorded run.

This repository includes derived scores, candidate indices, grouping information and fingerprints. It excludes raw benchmark text, generated answers, private caches, embeddings, model weights, the manuscript and review correspondence. Offline verification recomputes statistics from the released records; it does not independently regrade undistributed model responses. Keep new data and model runs outside this repository. See the experiment guide for third-party terms and disclosures.
