# AdaCoalition: Adaptive Coalition Formation for Multi-Hop Question Answering

[Back to the project overview](../README.md)

Run these commands from `study/` after installing the dependencies described in the project overview. The scripts and numerical inputs are already present. The repository's `verify.py` runs Section 1 automatically in a temporary directory. It checks the release hashes before starting. If you run individual commands, keep new outputs separate from the reference files.

## 1. Reproduce the reported tables without models

Tested on Python 3.11.7 and NumPy 2.4.6. Python 3.11+ is required. PyArrow 25.0.0 is needed only to read the public corpus files. Use a separate environment. With the dependencies already installed, the following steps are offline:

```sh
python -I -B test_study.py
python -I -B test_validation.py
python -I -B test_matched.py
python -I -B analyze.py regenerated
python -I -B sender_stats.py regenerated
python -I -B alignment.py regenerated
python -I -B robustness.py regenerated
python -I -B matched.py regenerated
```

`regenerated` must be new for the first command that writes to it. No command overwrites an existing report. The 21 generated TeX table bodies and five JSON summaries should match `tables/` (the tests compare parsed summaries and exact LaTeX). NumPy versions may affect rounding. The tests also check model-run report digests, retrieval accounting, schemas, eligibility, invalid outputs, matching constraints, ties, a finite counterexample and the exact permutation expectation against brute force. They cannot verify the contents of raw model responses.

- `results.json`: settings, fitted parameters, ordered per-question decisions, recall, and per-reader EM, F1, usage, invalid flag and physical call ID. Equal IDs mean the same physical response. `i` is zero-based within a corpus. `uid` is a digest, not a model feature. `raw` is a digest of the ordered list of response-record digests, not the responses.
- `controls.json`: supplementary lexical controls, training-selected subsets and evaluation record fingerprints. `greedy` = Free sender, `greedy_pair` = Peak pairing. `sub0123` must agree with Broadcast. These are not reproductions of native multi-agent systems.
- `sender_results.json`: exploratory Qwen sentence selection, refitted parameters, evaluation decisions, numerical retrieval scores, and budget by phase and corpus. `duplicates` counts equal nonempty texts from the two roles on a seed; `abstain` counts index zero separately from malformed outputs. No answers were generated at this stage; the subsequent reader extension is a separate report.
- `diagnostics.json`: paragraph- and support-set change counts, support distributions, seed hits, and the post hoc ceiling with two unrestricted additional paragraphs. Recompute with the public inputs below.
- `tables/summary.json`, `tables/supplement.json`, `tables/alignment.json`: fractions, not percentages. `gap` is oracle minus best fixed in hindsight, `lost` is oracle minus adaptive, and `fixed` in policy comparisons is the fitting-set choice. `shuffled` is a one-place cyclic shift, not a randomized permutation. Alignment averages over all permutations analytically. Each percentile interval uses 10,000 paired question resamples, seed 20261226, without refitting. Values are rounded only for display.

## 2. Rebuild the panel and verify retrieval without any LLM

Obtain these two public files separately, subject to their terms. The code refuses changed inputs. The relative paths below are examples. Replace them with paths to your own copies outside the repository. Do not concatenate training shards or substitute validation/test splits.

1. HotpotQA, Yang et al. (2018), [project](https://hotpotqa.github.io/), CC BY-SA 4.0. Use [distractor/train-00000-of-00002.parquet](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet), first shard only, 45,224 records, SHA-256 `76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68`. The study used the `main` file via the public HF mirror. If the revision path differs, check the [dataset files](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/main/distractor) and require the same digest.
2. MuSiQue-Ans v1.0, Trivedi et al. (2022), [project and original distribution](https://github.com/StonyBrookNLP/musique), CC BY 4.0. Use `musique_ans_v1.0_train.jsonl`, 19,938 records, SHA-256 `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`. The [mirror copy](https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_train.jsonl) used here agrees with the original archive directory in length and CRC32, not an independent cryptographic verification of that archive's contents.

```sh
HOT=../../inputs/train-00000-of-00002.parquet
MUS=../../inputs/musique_ans_v1.0_train.jsonl
python -I -B panel.py "$HOT" "$MUS"
python -I -B check_panel.py "$HOT" "$MUS" new_diagnostics.json
python -I -B controls.py "$HOT" "$MUS" new_controls.json
```

Expected plan digest: `2ed3c1f458703a36a5380dafb487e5ba6a393d57b6bbd95498c6771c9187af71`. The two new JSON files should match the distributed reports. `check_panel.py` rebuilds all three rule-based policies for each corpus, checks disjointness against the frozen exclusion list and across examples, verifies all evaluation actions and scores, and checks the 304 distinct reader inputs against the shared call IDs. It does not regenerate answers. `exclude.txt` is a fixed list of exclusion keys from earlier development, not an additional evaluation set. Each is SHA-256 of compact UTF-8 JSON `[namespace,value]`: q for question, t for title, b for paragraph body, id for a source subquestion identifier. Text uses case folding and whitespace normalization. No raw development records are needed. The list is supplied as an input, not regenerated here. Appendix A.1 details the eligibility and selection rules.

## 3. Optional local inference

This requires running Ollama locally on loopback port 11434 (environment checked with Ollama 0.40.19). Obtain permitted local model builds separately. Both runners check **both** digests before and after live inference. Review the upstream [Qwen2.5-VL-3B-Instruct research license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) and [Qwen3.5-9B Apache-2.0 terms](https://huggingface.co/Qwen/Qwen3.5-9B) and the applicable distribution terms before use. Tags can change; a tag alone is not a version pin.

- `qwen2.5vl:3b`: `fb90415cde1ef08aa669ae74b082d49b158729b6db1ab183c941417d507e71a1`
- `qwen3.5:9b`: `6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7`

Select fresh private cache paths on a local filesystem. The live commands actually invoke models and write response records. Do not share those directories. Empty or invalid reader outputs and truncations score zero. Out-of-range or malformed sender outputs count as invalid and yield an empty message. Provider or configuration errors abort the run. No automatic retries. The main run allows up to 768 physical calls (304 observed) with 96 output tokens each; the exploratory one uses 1,792 calls capped at 12 tokens each. Before launching each request the elapsed-time guards are 2,700 and 1,800 seconds, respectively.

```sh
umask 077
python -I -B experiment.py "$HOT" "$MUS" private_readers --live
python -I -B experiment.py "$HOT" "$MUS" private_readers --output new_results.json
python -I -B senders.py "$HOT" "$MUS" private_senders --live
python -I -B senders.py "$HOT" "$MUS" private_senders --output new_sender_results.json
```

Omitting `--live` replays **your own complete local cache** without a server, verifies the request and freeze records, and writes a numerical report to a fresh file. The exact prompts, structured output schemas, seed, inference options and parsers are in `experiment.py` and `senders.py`. A fresh run may differ because of inference/runtime variability and will have different timings and response digests. To analyze new runs use a separate copy with those reports under the canonical names; the original digest tests intentionally attest only the distributed run. Raw prompts, original completions and weights are not in this repository. Score-based reproduction is not independent verification of the original response text.

## 4. Extended validation

`protocol.md` records the scope and endpoints of the follow-ups. `receivers.json` contains numerical fitting and evaluation features, scores, margins, and metadata. `replication.json` records numerical retrieval and answer scores for 128 new MuSiQue-Ans development questions. `extension.json` holds scores of separately generated answers on the original 256 evaluation questions using cached Qwen sentence selections. Call IDs are local to each report. `robustness.py` reproduces the extended tables, including the strict 24-question sensitivity check, without the corpora or any model dependencies. `tables/validation.json` contains unrounded summary values and intervals. Results are conditional on the panels, not official benchmark scores.

**Switching the receiver.** Obtain [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/fa97f6e7cb1a59073dff9e6b13e2715cf7475ac9) (Apache-2.0) separately. The optional CPU run used `onnxruntime==1.27.0`, `tokenizers==0.22.2`, four intra-op threads and one inter-op thread. `receivers.py` checks the digests of `onnx/model.onnx` and `tokenizer.json`, performs masked mean pooling followed by L2 normalization, and checks the original lexical predictions before scoring. All fitting and evaluation feature rows are saved in numerical form; no text or vectors are distributed. Tiny numerical differences can occur on other hardware. Compare the score fields, not elapsed times.

```sh
MODEL=../../inputs/all-MiniLM-L6-v2
python -I -B receivers.py "$HOT" "$MUS" "$MODEL" new_receivers.json
```

**Replication and reader extension.** Obtain `musique_ans_v1.0_dev.jsonl` from the same [MuSiQue project](https://github.com/StonyBrookNLP/musique) (CC BY 4.0), 2,417 rows, SHA-256 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`. Development sampling uses the supplied exclusions and the two pinned training files, sorting by the digest of `["replication-r2",id]` twice, first with all title exclusions, then allowing repeated titles. Replication uses the original frozen sender policy supplied in `sender_results.json`. The same reader, limit, output schema and no-retry rules apply. Each question has six logical reading paths including BM25. Identical passage lists share one call. Use private, nonexistent cache destinations. Both local models must pass the version check; only the 3B model is invoked here. Request ceilings: 1,280 for replication, 1,536 for the reader extension; elapsed-time guard 3,000 s per stage. No hosted service is used.

```sh
DEV=../../inputs/musique_ans_v1.0_dev.jsonl
python -I -B validation.py "$HOT" "$MUS" "$DEV" private_dev --live
python -I -B validation.py "$HOT" "$MUS" "$DEV" private_dev --output new_replication.json
```

The original-panel extension is an exact-cache reuse study. `validation.py --old` requires the matching raw selection cache, including its original timing records, which is not distributed. A fresh end-to-end run must use its own sender generations. `fresh_readers.py` replays your own `private_senders` from Section 3, verifies the local report against the cache, and binds a separate extension run to that report. Its tables may differ from the paper. The report-only path in Section 1 does not require any local cache.

```sh
python -I -B fresh_readers.py "$HOT" "$MUS" "$DEV" private_senders private_extension --live
python -I -B fresh_readers.py "$HOT" "$MUS" "$DEV" private_senders private_extension --output new_extension.json
```

## 5. Matched 9B reader and routing checks

`reader9_plan.md` and `pool_plan.md` state the scope of these secondary analyses. `reader9.json` contains only numerical response measurements and fingerprints. Each score is linked by question, arm and local call ID. `crossing.json` stores score movements and certificate outcomes for actual switches, not text. `pools.json` stores the fitting and evaluation recall matrices in units of 1/12, fitted parameters and choices. `matched.py` uses these reports and the original scores to reproduce the four new tables and `tables/matched.json`. It checks the paired 3B and 9B call mapping, invalid-response handling, original choices and nesting of the matching sets. No raw cache is needed for these checks.

**Larger lexical pools** require just the public training files. Run `python -I -B pools.py "$HOT" "$MUS" new_pools.json`. Four-role inputs, choices and recall are checked against the archived run. The larger spaces are exploratory, not a new evaluation sample. Matchings are enumerated by assigning the lowest unmatched role a partner in ascending order, then recursing. The three restricted actions have indices returned by `pools.restricted(n)`.

**Fresh reader replication** requires the completed private sender, extension and development caches from Sections 3 and 4. Keep the same roles and paragraph lists for both readers. `--fresh` verifies your local sender report and cached 3B request signatures instead of requiring the original cache hashes. `--check` verifies inputs without invoking Ollama. Only `--live` generates additional responses. Select a nonexistent local output directory. The cap is 2,304 reader calls for a new run (six logical paths per question), 3,600 seconds before starting a request, no retries. The archived study used exactly 856. The development selector is always the archived one. A fresh run is a new experiment: it does not replace the release digests or the original tables.

```sh
python -I -B reader9.py "$HOT" "$MUS" "$DEV" private_senders private_extension private_dev private_9b --fresh --check
python -I -B reader9.py "$HOT" "$MUS" "$DEV" private_senders private_extension private_dev private_9b --fresh --live
python -I -B reader9.py "$HOT" "$MUS" "$DEV" private_senders private_extension private_dev private_9b --fresh --output new_reader9.json
python -I -B crossing.py "$HOT" "$MUS" "$DEV" private_senders private_dev "$MODEL" new_crossing.json --fresh
```

The last command recomputes MiniLM embeddings with the optional dependencies in Section 4. No generations are made. The archived `reader9.py` and `crossing.py` paths without `--fresh` require the original private caches and check their fingerprints. For the ranking inequalities, `crossing.py` compares exact rational representations of the floating point scores, using direct rank as tie priority. The diagnostics describe already computed rankings, not an online routing shortcut.

## Scope and disclosure

These materials cover only the experiments reported in the revised manuscript. They contain derived numbers and hashed keys, not copies of the underlying corpora. Model and dataset terms remain with their respective rights holders. No additional redistribution license is granted here. Generative AI assisted with framing, implementation, testing, analysis, literature search and drafting. The scoring and table scripts use no generative service. The evaluated models run only in the explicitly selected local live mode.
