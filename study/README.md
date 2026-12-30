# AdaCoalition: Adaptive Coalition Formation for Multi-Hop Question Answering

The [repository quick start](../README.md) checks the released scores without model inference. This guide covers individual experiments. The examples below use `study/` as their working directory. For new runs, use a separate working copy outside version control. Store benchmark files, checkpoints, temporary outputs and reader caches outside the public repository. Set the uppercase input variables to your own files and directories. Dataset and model identifiers are in Sections 2–4 and the Bridge and Chain sections.

For the first-sender analysis in Section 6.3, `python -I -B first_sender.py` recomputes the two-support counts, distractor-only changes, complete-coverage gains and losses, and the restricted holdout ceiling. It reads only the frozen numerical records. A distractor-only change requires different returned sets with exactly the same retrieved supports, not just equal recall.

## Fixed-budget retrieval and answers

Run `python -I -B main_report.py --summary main_summary.json --full-table fullcompare.tex --paired-table paired.tex --coverage-figure coverage.pdf --replacement-table replacements.tex --scoring-table scoring.tex` with fresh output paths. Standard output reproduces `tables/maincompare.tex`. The four appendix tables report full-split results, paired contrasts, replacements and scoring costs. Figure 3 plots the paired coverage differences and 95% intervals from the same estimates as `paired.tex` (Matplotlib 3.10.9). The appendix replacement table groups changes from Independent to Bridge by the number of new paragraphs in the top four. It counts recall gains and losses separately from complete-coverage gains and losses; questions with no replacements are not in the table. This grouping is descriptive, not a forced replacement experiment. The appendix scoring table counts direct scores, full and replayed conditional scores, the fraction skipped (%) and questions stopping early. The replay must reproduce every four-paragraph set. These are not timing measurements. Run `python -I -B test_main_panel.py` for checks. The 16 methods in Table 1 use the same 256 development questions per corpus, the same 64-question reader subsets and four paragraphs. Bold identifies AdaCoalition variants. Underlining marks column maxima including ties, using unrounded scores. The five named graph methods are one-round adaptations, not native GPTSwarm, AgentPrune, G-Designer, AFlow or ReSo runs.

In the appendix, the MuSiQue comparison separates passage-set metrics on all 2,417 questions from answers on the same 64 questions as Table 1. BGE + count uses direct BGE scores with the same question-only count as Bridge; it has no reader run at this budget. On all 7,405 HotpotQA distractor development questions BGE selects its top two passages; Ordered (4) keeps the best ordered path from the top four first passages. Supervision and computation differ across methods. In `chain.tex`, Uniform uses equal weights at the text-predicted count. In `sets.tex`, Set w/o path removes the width-16 ranking term, not the count features. The numerical archive retains additional diagnostics not printed in the manuscript.

Using the same four source files and optional dependencies as Bridge, the following steps reconstruct the additional rankings, run the local readers, and replay the early-stopping policy from archived conditional scores:

```sh
python -I -B main_panel.py freeze "$HOT" "$MUS" "$HOTDEV" "$DEV" new_main_routes.json
python -I -B main_panel.py evaluate "$HOT" "$MUS" "$HOTDEV" "$DEV" new_main_results.json --routes new_main_routes.json --cache private_main --live
python -I -B lazy_bridge.py "$HOT" "$MUS" "$HOTDEV" "$DEV" new_lazy_routes.json
```

The reported run also used `--prior private_bridge/calls` with the original private Bridge cache. It checks the complete trace digest before sharing any responses. Each reader needs 404 distinct inputs for the eight additional methods, including 77 identical Bridge-study requests. Fresh decodes without this cache may differ. Omit `--live` and `--prior` to replay the new cache into a fresh output. The main report validates the published inputs and response sharing. `lazy_routes.json` contains the conditional score indices requested at each step, not a wall-clock benchmark.

For full-split MuSiQue retrieval, `python -I -B length_policy.py "$HOT" "$MUS" "$HOTDEV" "$DEV" full_cache new_length_routes.json new_length_results.json` uses the complete MuSiQue portion of `full_cache` from `bridge_full.py` and SciPy 1.17.1. This exploratory follow-up was developed after seeing the threshold results. It fits the count predictor on 19,938 training questions, including their support counts. The same predicted count is used for all four rankers. `main_mus.json` holds the initial MuSiQue threshold results with reference sizes added after scoring. `length_results.json` adds the top-four rankings, predicted counts and scores. The report verifies that threshold predictions are prefixes of the same rankings. The threshold results are in `main_mus.json`; `tables/chain.tex` includes all four question-count baselines. No training or inference is needed to regenerate the tables.

## Matched sender policies and new holdout

Run `python -I -B routing_report.py new_tables --summary new_routing_stats.json` followed by `python -I -B test_routing.py`. The five generated files are `routing.tex` (main Table 2), `expanded.tex` (main Table 3), `validexpanded.tex`, `grouped.tex` and `curve.tex`. The original 16-policy table still uses 64 answers per corpus. The four-policy expansion uses all 256 per corpus, not 256 additional questions. Scores on the identical inputs are shared within reader. Main coverage and expanded F1 are also resampled by connected components of normalized candidate bodies. A large component dominates MuSiQue: these intervals are a dependence diagnostic. The earlier-panel contrasts are exploratory.

`routing_holdout.json` contains the plan, predictions, and separate support indices for the 650-item HotpotQA follow-up. This is a filtered holdout from the public training archive, not the hidden test set. In addition to HOT, MUS, HOTDEV and DEV below, obtain `hotpot_train_v1.1.json` (TRAIN, SHA-256 `26650cf50234ef5fb2e664ed70bbecdfd87815e6bffc257e068efea5cf7cd316`) from the HotpotQA project. The reconstruction uses ijson 3.5.0 and the Bridge model files below. The `fresh` command freezes the question order, code fingerprints, tuning choices and endpoint before encoding, and seals all predictions before accessing the support indices. The main comparison is complete coverage against Single, two-sided exact conditional on discordant outcomes. Zero discordances return one by convention, not evidence of equivalence. The oracle is computed only in the report: use maximum feasible scores on gold candidates and minimum scores on others. It cannot be deployed.

```sh
python -I -B matched_routing.py fresh "$HOT" "$MUS" "$HOTDEV" "$DEV" "$TRAIN" new_holdout new_holdout.json --encode --bge "$BGE" --config "$CONFIG" --weights "$WEIGHTS"
python -I -B matched_routing.py fresh "$HOT" "$MUS" "$HOTDEV" "$DEV" "$TRAIN" new_holdout replay_holdout.json
python -I -B matched_routing.py existing "$HOT" "$MUS" "$HOTDEV" "$DEV" full_cache trial new_comparisons.json
python -I -B routing_curve.py "$HOT" "$MUS" new_curve.json
python -I -B routing_readers.py "$HOT" "$MUS" "$HOTDEV" "$DEV" private_expanded new_answers.json --live
```

`existing` uses the earlier `bridge_full.py` and `sender_depth.py encode` caches, never the new holdout. `routing_comparisons.json` records these four panels. On identical conditional BGE scores, Single chooses one sender per question, Mean averages eligible link logits, Mix tunes one global interpolation of the two single-sender scores, and Pool fits support membership using local and pooled conditional features with no sender selection. PRF adds lexical feedback from both BGE seeds without conditional BGE. The nested curves in `routing_curve.json` use the original 96 questions followed by distinct questions in `pair-curve-1` order up to 4,096. Within-fitting passage repeats are permitted; matching evaluation questions, subquestion IDs and bodies are excluded. These fits are diagnostic and do not feed Bridge.

`routing_answers.json` holds numerical grades only. The reported live command used `--prior private_bridge/calls` to reuse earlier identical responses after checking the full cache digest. Without it, `--live` generates every distinct input locally and results can vary. For interrupted calls use `--live --resume` with the same cache and prior settings. Omit `--live` to replay your completed private cache to a new output file. Do not distribute private caches. The two checkpoints differ in family and size; their difference is not a controlled scaling comparison.

## Sender choice at fixed four

`python -I -B depth_report.py --summary depth_summary.json` regenerates `tables/depth.tex` on stdout, with paired contrasts, recall, coverage, interaction and timing summaries in a new JSON file. `python -I -B test_depth.py` checks the trial, development and timing records. No reader calls are involved. `depth_dev.json` stores frozen slates for the entire MuSiQue development split. The report checks overlap with Table 1 and removes those 256 questions rather than counting them twice. No predicted length or reference information is used for selection. This is a reanalysis after earlier development results, not a new test split.

`depth_trial.json` stores a plan, frozen predictions and separate gold indices for a training-source panel held out **for Bridge only**. The original Bridge fit (96), tuning (128) and calibration (32) are unchanged. Exclude the pilot fingerprints for question and step IDs and the corresponding IDs from all 480 original/hybrid MuSiQue questions. Require 20 candidates, the original length filter, and no normalized candidate body from the 256 Bridge fitting, tuning or calibration questions. Take 100 distinct questions per decomposition length (2, 3, 4) in `sender-depth-1` hash order. Share the four-slot budget and score each candidate independently, with one sender, or with both. Single chooses one of the two optional single-sender rankings by its top-four sum; Mean averages available link logits before the local comparison. The planned contrast is complete coverage, Bridge minus First, on the 200 questions requiring three or four supports. First-step clusters may recur across strata; the difference of gains resamples clusters jointly. Additional contrasts are exploratory. Intervals do not account for shared later steps or repeated passages.

From the same local checkpoints, pinned sources and `full_cache` as Bridge, use fresh output paths:

```sh
python -I -B sender_depth.py encode "$MUS" "$BGE" "$CONFIG" "$WEIGHTS" trial
python -I -B sender_depth.py evaluate "$HOT" "$MUS" trial new_depth_trial.json
python -I -B sender_depth.py development "$HOT" "$MUS" "$DEV" full_cache new_depth_dev.json
python -I -B bridge_timing.py "$HOT" "$MUS" "$DEV" "$BGE" "$CONFIG" "$WEIGHTS" new_timing.json
```

`encode` saves the panel and contrast before running local models. `evaluate` locks the seven slates before grading; `development` checks every archived top-four ranking. Timing uses a warmed-up device, BGE FP16 on MPS and Contriever FP32 on four CPU threads. Each of the first 48 main MuSiQue items runs once per arm in cyclic order following four other warm-ups. Model loads, fitting, data loading and reader calls are excluded. Tokenization, feature generation, scoring and selection are included. First evaluates only the first nine conditional pairs, but prepares the same proposal list; lazy Bridge requests pairs in batches of two. Timings vary by hardware and batching; the appendix scoring replay uses frozen scores, not these timings.

## Chain: full MuSiQue development and paired readers

`python -I -B chain_report.py --summary chain_summary.json` prints `tables/chain.tex` and computes the evidence, count, overlap and reader comparisons. `python -I -B test_chain.py` checks the archives. Files `chain_plan.json`, `chain_routes.json`, `chain_support.json`, `chain_controls.json`, `chain_comparisons.json` and `chain_answers.json` hold training settings, predictions, numeric outcomes and input fingerprints. Never feed the scored files to a predictor. Reference cardinalities and overlap indicators are for analysis only.

To refit, obtain the same MuSiQue sources, the MiniLM checkpoint from the receiver section (use `config.json`, `tokenizer.json`, `model.safetensors`; digests checked by `chain_encode.py`), and the MuSiQue batches of `full_cache` above. The run used MiniLM snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, PyTorch 2.12.0, transformers 5.13.1, tokenizers 0.22.2, safetensors 0.8.0 and SciPy 1.17.1. MiniLM uses MPS half precision by default; `--device cpu` uses float32. Hardware and batching can change scores. Each new output or private work directory must be unused. Keep embeddings, weights and generations private.

```sh
python -I -B chain_encode.py "$MUS" "$DEV" "$MODEL" enc
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B chain_features.py "$MUS" "$DEV" enc features
python -I -B chain_model.py "$MUS" features models
python -I -B chain_search.py "$MUS" "$DEV" features models full_cache search
python -I -B chain_eval.py support "$DEV" search new_length_routes.json new_support.json
python -I -B chain_controls.py "$MUS" "$DEV" features models full_cache search sender_controls
python -I -B chain_eval.py answers "$DEV" search new_length_routes.json new_answers.json --cache private_chain --live
```

The pilot calibration set is the earlier 128-question MuSiQue training-split evaluation panel. The pilot omits its questions and all shared subquestion IDs. The full fit uses 19,938 training questions. A separate pilot count fit supplies calibration sizes; deployment reproduces the text-only count predictions in the locked length run. The additional sender controls require exact reproduction of the frozen search. They alter only the sender logits with all earlier passages still available. Answer trials use the original two local models and the first 64 MuSiQue questions in Table 1; `--prior private_bridge/calls` was used for the reported run. Without it, all requests are fresh. Omit `--live` and `--prior` to replay into another output. The variable-size answer scores must not be substituted for Table 1's four-paragraph scores.

`python -I -B chain_groups.py "$MUS" "$DEV" new_groups.json` checks train/dev overlap and regenerates `chain_groups.json`. This analysis runs after scoring. The anonymous group numbers describe repeated normalized questions and shared first subquestions. Each cluster bootstrap draws the original number of groups with replacement, retaining all examples in each sampled group; the denominator is the resulting number of examples, not the number of groups.

## Chain: full-split sender contrast

`chain_effect.json` contains the anonymized scores for 290 changed inputs. `python -I -B chain_trial.py "$DEV" private_sender new_effect.json --live` compares Beam at the common question-only count with uniform weights. Use `--prior private_chain/calls` only with the matching original private trace; otherwise collect fresh local responses. Omit both flags to replay an existing cache. Predictions come from the frozen routes and sender controls, not from the scored tables. Among 2,417 questions, 290 change evidence and require decoding. The other 2,127 have exactly zero paired differences by input sharing, not zero absolute scores. Compute a difference for each of the two readers before averaging within question. If the live session with the original prior cache reaches its wall-clock guard, wait for it to exit, then rerun the same command with `--resume --live --prior private_chain/calls`. This verifies the sealed plan, response prefix and request signatures before appending any missing calls. It refuses a completed cache. Only on the 64-question subset with complete Beam decodes can the corresponding Uniform absolute means also be recovered.

## Chain: HotpotQA distractor pairs

The first training shard is the only HotpotQA training file used, not the complete training split. The two-support task permits exact enumeration: add the probabilities of the two possible paths for each unordered pair. `chain_hot.py` fits the marginal likelihood plus local support loss. `chain_hot_eval.py` transfers the three score weights chosen on MuSiQue training only. It requires all HotpotQA `full_cache` batches and the completed `bridge_full.py` file and checks the older MuSiQue benchmark too. Use the same versions as Chain above. No HotpotQA answer generation or official test split is involved.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B chain_hot.py prepare "$HOT" "$HOTDEV" "$MODEL" hot_features hot_model
python -I -B chain_hot.py train "$HOT" "$HOTDEV" "$MODEL" hot_features hot_model
python -I -B chain_hot_eval.py "$HOTDEV" hot_features hot_model full_cache full_results.json hot_search
python -I -B test_chain_search.py
```

`python -I -B chain_hot_report.py` verifies `bridge_full_results.json`, `chain_hot_routes.json` and `chain_hot_scores.json`, then reports all nine passage EM/F1 means and selected paired differences. `test_chain_search.py` tests model behavior without pretrained weights or source data but does require PyTorch and safetensors. The Chain reports use the numerical archives and NumPy. For all studies, install the root `requirements.txt` for offline verification or `requirements-optional.txt` for reconstruction.

## Set: joint MuSiQue evidence and count selection

`python -I -B set_report.py --summary set_summary.json` prints `tables/sets.tex`, which uses the same 64 MuSiQue questions for absolute reader scores as the full-split appendix comparison. `test_set.py` is offline. `test_set_search.py` also needs PyTorch and safetensors, not raw data or pretrained models. `set_plan.json` contains the training-only split, fit metadata, 64 calibration trials and size coefficients. `set_routes.json` contains only prediction indices and provenance. `set_support.json` is the subsequent grading; `set_margin.json` records a post hoc stability test, not an inference shortcut. `set_answers.json` and `set_changed.json` contain anonymous paired reader outcomes. These files suffice to regenerate the tables without inference. The new graph-uniform policy is distinct from the Chain uniform policy.

Use the MuSiQue sources, MiniLM directory MODEL, BGE directory BGE, dependencies, Chain features, full Chain weights and full_cache above. Use new paths for new files and directories. The training allocation balances three support counts and removes shared normalized questions and subquestion IDs from pilot fitting. It is cluster-selected, not a held-out performance estimate. Both seeds are used. Only the pilot is used for calibration, then the full fit for inference. The selected scores add direct BGE and a width-16 path prior; the separate symmetric conditional coefficient is zero. The path still uses conditional scores. No development label or reader output enters selection. Checksums pin the reference run, including BGE batches, model sources and the Chain baseline. Different numerical backends may not reproduce these fingerprints; do not relabel a changed run as an exact replay.

```sh
python -I -B set_panel.py "$MUS" "$BGE" calibration
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B set_features.py "$MUS" "$DEV" "$MODEL" tokens
python -I -B set_model.py pilot "$MUS" features tokens pilot
python -I -B set_model.py full "$MUS" features tokens full
python -I -B set_search.py "$MUS" features tokens tune pilot calibration/scores.json new_set_plan.json
python -I -B set_search.py "$MUS" features tokens freeze new_set_plan.json "$DEV" full models/full.safetensors full_cache new_set_routes.json
python -I -B set_eval.py support "$DEV" new_set_plan.json new_set_routes.json new_set_support.json
python -I -B set_margin.py features tokens "$DEV" full models/full.safetensors full_cache new_set_margin.json
python -I -B set_eval.py answers "$DEV" set_plan.json set_routes.json new_set_answers.json --cache private_set --live
python -I -B set_eval.py changed "$DEV" set_plan.json set_routes.json new_set_changed.json --cache private_delta --live
```

The stability replay and reader commands use the archived predictions. The reported run passed `--prior private_chain/calls` for `answers` and `--prior private_sender/calls` for `changed`; these options require the original verified response traces. Without them, the live commands above decode all distinct requests locally. For replay, omit `--live` and `--prior` and use a fresh output file. For an interrupted live run only, wait for exit and add `--resume` with the original cache and prior settings. The 128-question panel is sampled by increasing digest of `["set-delta",uid]` among 903 changed inputs only. It is not a full-development answer score. Never distribute the private caches, vectors or learned weights.

## Tree and Verify: MuSiQue only

Run `python -I -B span_report.py tree` and `python -I -B span_report.py verify` to regenerate `trees.tex` and `verify.tex`. `--summary` takes a new JSON target. `test_span.py` checks the anonymous records without inference. `test_span_search.py` additionally needs PyTorch and safetensors. The `span_` and `verify_` archives each contain a calibration plan, frozen predictions, support scores, original 64-question reader scores (`answers`) and an additional 128-question reader panel (`sample`). The new sample takes the lowest digests of `["tree-sample",uid]` among the 2,225 rows outside the two Set reader panels. It does not condition on a retrieval change. Report these panels separately. The new models were developed after inspecting earlier results on the same development split.

Use the Set and Chain inputs and versions above. Model fitting used MPS mixed precision, not deterministic CPU refits. Exact replay of the recorded search requires the recorded numerical fingerprints. Repeated inference from saved checkpoints and repeated training are different checks; new fits or hardware can give different fingerprints. The offline reports need no private data. For reconstruction, keep the private model, token and response folders outside the distribution. Use fresh output paths. The two stages must never exchange weights. `span_inputs.py` saves training annotations for training only; the dev file contains IDs of tokens and separator positions only.

```sh
python -I -B span_inputs.py "$MUS" "$DEV" "$MODEL" packed
for stage in pilot full; do
  python -I -B span_encoder.py "$stage" "$MUS" features packed "$MODEL" "encoder-$stage"
  python -I -B span_count.py "$stage" "$MUS" "$DEV" packed "$MODEL" "count-$stage"
  if [ "$stage" = pilot ]; then
    source_file="$MUS"; chain=pilot/chain.safetensors; advice=calibration/scores.json
  else
    source_file="$DEV"; chain=models/full.safetensors; advice=full_cache
  fi
  python -I -B span_links.py "$stage" "$source_file" packed "$MODEL" "encoder-$stage" "links-$stage.npz"
  python -I -B span_search.py "$stage" "$MUS" features tokens "$stage" "$chain" "$advice" "links-$stage.npz" "count-$stage" "new-tree-$stage.json" --dev "$DEV" --plan new-tree-pilot.json
  python -I -B coalition_verify.py "$stage" "$MUS" features tokens "$stage" packed "$MODEL" "encoder-$stage" "verifier-$stage"
  python -I -B verify_search.py prepare "$stage" "$MUS" features tokens "$stage" "$chain" "$advice" "links-$stage.npz" "count-$stage" "pool-$stage.npz" --dev "$DEV"
  python -I -B verify_search.py verify "$stage" "$source_file" packed "$MODEL" "encoder-$stage" "verifier-$stage" "pool-$stage.npz" "scored-$stage.npy"
  python -I -B verify_search.py select "$stage" "pool-$stage.npz" "scored-$stage.npy" "new-verify-$stage.json" --train "$MUS" --plan new-verify-pilot.json
done
```

Compare the two new pilot files with `span_plan.json` and `verify_plan.json`, and the two full files with `span_routes.json` and `verify_routes.json`. Verify checks the archived Tree fingerprints. For a different run, retain separate artifacts; never substitute new predictions into an archived comparison. A shortlist ID is a zero-based index into lexicographically ordered combinations of 20 positions, first pairs, then triples, then quadruples. Padding is excluded. The following scoring commands use the released predictions, not a model refit:

```sh
for method in span verify; do
  python -I -B "${method}_eval.py" support "$DEV" "${method}_plan.json" "${method}_routes.json" "new-${method}-support.json"
  for panel in answers sample; do
    python -I -B "${method}_eval.py" "$panel" "$DEV" "${method}_plan.json" "${method}_routes.json" "new-${method}-${panel}.json" --cache "private-${method}-${panel}" --live
  done
done
```

The live commands use local Ollama. The reported Tree `answers` run used `--prior private_set/calls`; its `sample` run had no prior. Both Verify panels used `--prior` with the corresponding original Tree calls directory. The original traces are required for that option. Omit `--live` and `--prior` to replay an existing cache into a fresh file. For an interrupted live run only, use `--resume` after the process exits, with identical cache and prior settings. The offline reports audit input sharing and matching against prior outcomes.

The additional full-panel reader contrast compares Verify minus Tree, not Verify minus Set. `python -I -B verify_trial.py "$DEV" private_remaining new_paired.json --live` evaluates both policies on the 155 remaining changed questions. The other 15 changed inputs have outcomes on the 64- and 128-question panels above. The reported run used `--set-prior private_delta/calls --chain-prior private_sender/calls` with verified original traces; omit both to obtain fresh local calls. Omit all three flags to replay. The report combines changed inputs with 2,247 zero differences from identical requests, not zero absolute scores. Individual observed outputs, not questions or paragraphs, are represented by numerical grades and metadata in `verify_paired.json`.

## Original routing comparison

Run `python -I -B compare_routes.py report route_results.json` to validate the frozen inputs and print the archived training-split comparison in `tables/routes.tex`. The 21 table bodies in Section 1 cover the original study. The appendix uses `retrieval.tex` to report fixed-message controls. `compare_routes.summarize` returns paired intervals for original AdaCoalition minus each control.

For optional reconstruction, set HOT and MUS as in Section 2. Use the pinned `facebook/contriever-msmarco` configuration and tokenizer (revision `abe8c1493371369031bcb1e02acb754cf4e162fa`, directory CONFIG) and `model.safetensors` (revision `287db3b2d7662e688c051c351a0739de4ef2d6d7`, file WEIGHTS); `dense_control.py` checks their hashes. The run used CPU PyTorch 2.12.0, transformers 5.13.1, tokenizers 0.22.2 and safetensors 0.8.0 in addition to the dependencies below. Compare the outputs against `graph_routes.json` and `dense_scores.json` before evaluating; the evaluator uses the files beside the scripts.

```sh
python -I -B graph_controls.py "$HOT" "$MUS" new_graph_routes.json
python -I -B dense_control.py "$HOT" "$MUS" "$CONFIG" "$WEIGHTS" new_dense_scores.json
```

Only with the two local models in Section 3, `python -I -B compare_routes.py evaluate "$HOT" "$MUS" new_private_cache new_results.json --live` issues real requests (506 distinct inputs with these rankings). Supplying `--prior private_readers` additionally requires the original verified 304-response cache, not distributed; this reused 268 responses and reduced new calls to 238 in the reported run. Without `--prior`, identical requests within the new comparison still share one response. Fresh decodes can differ. To verify a completed run offline, omit `--live` and use the same cache with a fresh output filename.

## Hybrid follow-up on new questions

Run `python -I -B hybrid_eval.py report hybrid_results.json --summary new_summary.json` to print the hybrid table and write unrounded estimates, paired intervals and physical call counts. Differences are AdaCoalition-H minus the row method. `python -I -B test_hybrid.py` checks separation from previous evaluation IDs, ranking budgets, choices, contrasts and exact LaTeX. Neither command requires PyTorch or external datasets.

For reconstruction use HOT, MUS, DEV, CONFIG and WEIGHTS as described here and below, with the same dependencies as for the matched comparisons. Use a working copy of `study/`. The follow-up uses the original 96 fitting examples per corpus and 256 new evaluation questions per corpus. Primary endpoints for this extension are mean support recall differences from the original policy and from the no-message hybrid ranker separately on each corpus. Fixed pairing, equal weights, linear selection, unrestricted support ranking and the other communication strategies are diagnostic controls. Both readers use the first 32 new questions per corpus. This is an additional study, not a change to the original panels.

```sh
python -I -B hybrid_panel.py "$HOT" "$MUS" "$DEV" "$CONFIG" "$WEIGHTS" new_dense.json
python -I -B hybrid.py "$HOT" "$MUS" "$DEV" new_routes.json
python -I -B hybrid_eval.py evaluate "$HOT" "$MUS" "$DEV" new_private_readers new_results.json --live
```

Each step uses the preceding frozen file beside the scripts (`hybrid_dense.json`, then `hybrid_routes.json`). Compare regenerated files before advancing; for a fresh experiment use the regenerated files under those names in a separate copy. The ordered panel digest is fixed in `hybrid.py`. The last command uses the same local models and budgets per call as Section 3; at most 1,792 distinct requests, with identical requests shared and a 2,700-second guard. Omit `--live` and specify a fresh output file to replay the private cache. Do not publish raw responses. Fresh model outputs may differ.

## Flexible evidence selection on development questions

Run `python -I -B flex_report.py --summary new_flex_summary.json` to print the table and save the paired intervals (Flex minus each row). Run `python -I -B test_flex.py` for offline checks. The average F1 contrast averages the two readers within question before resampling. The 32 reader questions per corpus from the hybrid experiment are calibration data for this follow-up only. Evaluation uses 64 other development questions per corpus, the first 32 for both readers. Questions, available subquestion IDs and all training and calibration bodies are excluded. On MuSiQue, one body per question may recur from earlier non-training panels.

For reconstruction use the hybrid dependencies above, HOT and MUS from Section 2, DEV from Section 4, and HOTDEV pointing to the HotpotQA distractor validation parquet (7,405 rows, SHA-256 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`). Compare regenerated scores and routes with the archived files beside the scripts before each subsequent step. Use separate copies for new runs. Only `--live` sends requests, exclusively to the local readers. Replay with the same cache and a new output name without `--live`.

```sh
python -I -B reader_panel.py "$HOT" "$MUS" "$HOTDEV" "$DEV" "$CONFIG" "$WEIGHTS" new_reader_dense.json
python -I -B flexible.py freeze "$HOT" "$MUS" "$HOTDEV" "$DEV" new_flex_routes.json
python -I -B flexible.py evaluate "$HOT" "$MUS" "$HOTDEV" "$DEV" new_flex_results.json --cache new_private_flex --live
```

## Partner-only answer contrasts

Run `python -I -B partner_report.py --summary contrasts.json` and `python -I -B test_partners.py` offline. The report compares the frozen hybrid policy against the fitting-recall fixed action on questions 33--256 of each hybrid panel. The first 32 are excluded. These questions were previously scored for retrieval, not answers. The primary follow-up contrast averages reader F1 within question. Other contrasts, including the earlier Flex utility model restricted to pairing outputs, are exploratory. No policy is refitted. All differences are relative to the comparator indicated by the field (silent = hybrid retrieval with no message deliveries). Tables report points; JSON uses unit scores. The exploratory `transitions` counts classify questions with changed inputs by support recall change (gain/loss/tie) and then by the direction of the within-question mean F1 difference. The post hoc `sign_flip` check assumes adaptive and fixed outcomes are exchangeable within question under the null. Divide `extreme` by `total` for the two-sided probability of an absolute mean difference at least as large as observed, enumerating all signs of the nonzero question differences.

With the dependencies and original files for the hybrid experiment, `python -I -B partner_trial.py "$HOT" "$MUS" "$DEV" private_partners new_partner_results.json --live` verifies the paired and silent inputs and freezes the choices before invoking both pinned local models. Omit `--live` to replay your own private cache into a fresh output file. Current rankings require 354 distinct calls per reader. A question with four identical inputs for a given reader has no answer records; all within-question differences are exactly zero under response sharing. The summary includes these questions in every full-panel contrast and bootstrap, but cannot estimate absolute F1 from the partial decodes. The sensitivity check drops observed rows with invalid responses, not unobserved failures on identical inputs.

## Bridge: optional evidence sharing

Run `python -I -B bridge_report.py --summary bridge_summary.json` and `python -I -B test_bridge.py` offline. The Bridge routing ablations use the frozen 256-question development subsets and do not rank systems on either complete benchmark. Comparisons are Bridge minus the indicated row. Both readers process the first 64 questions per corpus. Reader metrics average readers within each question. `novel_support` excludes questions whose annotated support recurs in earlier panels; `first_seen` excludes questions with a paragraph seen earlier in this new sample. Repeated texts may correlate observations. The secondary `valid_f1` comparison drops questions where either reader has an invalid response on either of the two methods; this selection can introduce bias. The original 128-question panels are now tuning data for this extension, not its evaluation data. `bridge_counts.json` is a post-scoring stratification by the number of annotated supports; only the offline report reads it. To regenerate, use the source labels for the frozen keys and map each question digest to the cardinality of its support set.

For model reconstruction use HOT, MUS, HOTDEV, DEV, CONFIG and WEIGHTS above and the same optional PyTorch stack. BGE is the local directory for `BAAI/bge-reranker-large` revision `55611d7bca2a7133960a6d3b71e083071bbfc312`. Use the checkpoint under its published terms. `bridge_panel.py` checks input file hashes. The archived BGE logits use float16 on MPS; Contriever uses float32 on CPU. `--device cpu` selects float32 for BGE in both encoding commands; small numerical differences can change routes. No model remote code is used.

```sh
python -I -B bridge_panel.py "$HOT" "$MUS" "$HOTDEV" "$DEV" "$BGE" "$CONFIG" "$WEIGHTS" scores
python -I -B bridge_messages.py "$HOT" "$MUS" "$HOTDEV" "$DEV" "$BGE" scores messages
python -I -B bridge.py "$HOT" "$MUS" "$HOTDEV" "$DEV" scores messages new_routes.json
python -I -B bridge_eval.py "$HOT" "$MUS" "$HOTDEV" "$DEV" new_routes.json private_bridge new_results.json --live
```

The first two steps can instead use archived `bridge_scores.json`: write `train.raw` and `eval.raw` to `scores/train.json` and `scores/eval.json`, `dense` to `scores/dense.json`, and `train.conditional` and `eval.conditional` to `messages/train.json` and `messages/eval.json` as JSON. The third step uses only training, calibration and tuning outcomes. Compare its output with `bridge_routes.json`. Omit `--live` in the final step to verify an existing private cache. Do not share that cache. The report checks the published route digest; a fresh experiment with different rankings must not be presented as an exact replay.

`python -I -B bridge_full.py "$HOT" "$MUS" "$HOTDEV" "$DEV" "$BGE" "$CONFIG" "$WEIGHTS" full_cache full_results.json` is a separate, long-running retrieval benchmark on the complete development splits. It reuses the frozen classifiers, always returns two paragraphs on HotpotQA, and chooses each MuSiQue threshold by support set EM then F1 on the original training-split tuning questions. It never takes the target hop count as input. Rerunning with the same private cache verifies completed batches and computes missing ones. The results are passage-set EM and F1, not four-paragraph recall or answer quality. No LLM is invoked by this command.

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

Obtain these two public files separately, subject to their terms. The code refuses changed inputs. Set `DATA_DIR` to a separate directory containing these files. Do not concatenate training shards or substitute validation/test splits.

1. HotpotQA, Yang et al. (2018), [project](https://hotpotqa.github.io/), CC BY-SA 4.0. Use [distractor/train-00000-of-00002.parquet](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00000-of-00002.parquet), first shard only, 45,224 records, SHA-256 `76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68`. The study used the `main` file via the public HF mirror. If the revision path differs, check the [dataset files](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/main/distractor) and require the same digest.
2. MuSiQue-Ans v1.0, Trivedi et al. (2022), [project and original distribution](https://github.com/StonyBrookNLP/musique), CC BY 4.0. Use `musique_ans_v1.0_train.jsonl`, 19,938 records, SHA-256 `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`. The [mirror copy](https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_train.jsonl) used here agrees with the original archive directory in length and CRC32, not an independent cryptographic verification of that archive's contents.

```sh
HOT="${DATA_DIR:?Set DATA_DIR}/train-00000-of-00002.parquet"
MUS="$DATA_DIR/musique_ans_v1.0_train.jsonl"
python -I -B panel.py "$HOT" "$MUS"
python -I -B check_panel.py "$HOT" "$MUS" new_diagnostics.json
python -I -B controls.py "$HOT" "$MUS" new_controls.json
```

Expected plan digest: `2ed3c1f458703a36a5380dafb487e5ba6a393d57b6bbd95498c6771c9187af71`. The two new JSON files should match the distributed reports. `check_panel.py` rebuilds all three rule-based policies for each corpus, checks disjointness against the frozen exclusion list and across examples, verifies all evaluation actions and scores, and checks the 304 distinct reader inputs against the shared call IDs. It does not regenerate answers. `exclude.txt` is a fixed list of exclusion keys from earlier development, not an additional evaluation set. Each is SHA-256 of compact UTF-8 JSON `[namespace,value]`: q for question, t for title, b for paragraph body, id for a source subquestion identifier. Text uses case folding and whitespace normalization. No raw development records are needed. The list is supplied as an input, not regenerated here. Appendix A.1 details the eligibility and selection rules.

## 3. Optional local inference

This requires Ollama on loopback port 11434 (tested with version 0.40.19). Obtain permitted local model builds separately. Both runners check **both** digests before and after live inference. Review the upstream [Qwen2.5-VL-3B-Instruct research license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) and [Qwen3.5-9B Apache-2.0 terms](https://huggingface.co/Qwen/Qwen3.5-9B) and the applicable distribution terms before use. Tags can change; a tag alone is not a version pin.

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

Omitting `--live` replays **your own complete local cache** without a server, verifies the request and freeze records, and writes a numerical report to a fresh file. The exact prompts, structured output schemas, seed, inference options and parsers are in `experiment.py` and `senders.py`. A fresh run may differ because of inference/runtime variability and will have different timings and response digests. To analyze new runs use a separate copy with those reports under the canonical names; the original digest tests intentionally attest only the distributed run. Raw prompts, original completions and weights are not in the archives. Score-based reproduction is not independent verification of the original response text.

## 4. Extended validation

`protocol.md` records the scope and endpoints of the follow-ups. `receivers.json` contains numerical fitting and evaluation features, scores, margins, and metadata. `replication.json` records numerical retrieval and answer scores for 128 new MuSiQue-Ans development questions. `extension.json` holds scores of separately generated answers on the original 256 evaluation questions using cached Qwen sentence selections. Call IDs are local to each report. `robustness.py` reproduces the extended tables, including the strict 24-question sensitivity check, without the corpora or any model dependencies. `tables/validation.json` contains unrounded summary values and intervals. Results are conditional on the panels, not official benchmark scores.

**Switching the receiver.** Obtain [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/fa97f6e7cb1a59073dff9e6b13e2715cf7475ac9) (Apache-2.0) separately. The optional CPU run used `onnxruntime==1.27.0`, `tokenizers==0.22.2`, four intra-op threads and one inter-op thread. `receivers.py` checks the digests of `onnx/model.onnx` and `tokenizer.json`, performs masked mean pooling followed by L2 normalization, and checks the original lexical predictions before scoring. All fitting and evaluation feature rows are saved in numerical form; no text or vectors are distributed. Tiny numerical differences can occur on other hardware. Compare the score fields, not elapsed times.

```sh
MODEL="${MODEL_DIR:?Set MODEL_DIR}/all-MiniLM-L6-v2"
python -I -B receivers.py "$HOT" "$MUS" "$MODEL" new_receivers.json
```

**Replication and reader extension.** Obtain `musique_ans_v1.0_dev.jsonl` from the same [MuSiQue project](https://github.com/StonyBrookNLP/musique) (CC BY 4.0), 2,417 rows, SHA-256 `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`. Development sampling uses the supplied exclusions and the two pinned training files, sorting by the digest of `["replication-r2",id]` twice, first with all title exclusions, then allowing repeated titles. Replication uses the original frozen sender policy supplied in `sender_results.json`. The same reader, limit, output schema and no-retry rules apply. Each question has six logical reading paths including BM25. Identical passage lists share one call. Use private, nonexistent cache destinations. Both local models must pass the version check; only the 3B model is invoked here. Request ceilings: 1,280 for replication, 1,536 for the reader extension; elapsed-time guard 3,000 s per stage. No hosted service is used.

```sh
DEV="${DATA_DIR:?Set DATA_DIR}/musique_ans_v1.0_dev.jsonl"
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

**Fresh reader replication** requires the completed private sender, extension and development caches from Sections 3 and 4. Keep the same roles and paragraph lists for both readers. `--fresh` verifies your local sender report and cached 3B request signatures instead of requiring the authors' cache hashes. `--check` verifies inputs without invoking Ollama. Only `--live` generates additional responses. Select a nonexistent local output directory. The cap is 2,304 reader calls for a new run (six logical paths per question), 3,600 seconds before starting a request, no retries. The archived study used exactly 856. The development selector is always the archived one. A fresh run is a new experiment: it does not replace the release digests or the original tables.

```sh
python -I -B reader9.py "$HOT" "$MUS" "$DEV" private_senders private_extension private_dev private_9b --fresh --check
python -I -B reader9.py "$HOT" "$MUS" "$DEV" private_senders private_extension private_dev private_9b --fresh --live
python -I -B reader9.py "$HOT" "$MUS" "$DEV" private_senders private_extension private_dev private_9b --fresh --output new_reader9.json
python -I -B crossing.py "$HOT" "$MUS" "$DEV" private_senders private_dev "$MODEL" new_crossing.json --fresh
```

The last command recomputes MiniLM embeddings with the optional dependencies in Section 4. No generations are made. The archived `reader9.py` and `crossing.py` paths without `--fresh` require the original private caches and check their fingerprints. For the ranking inequalities, `crossing.py` compares exact rational representations of the floating point scores, using direct rank as tie priority. The diagnostics describe already computed rankings, not an online routing shortcut.

## Scope and disclosure

These materials include the reported experiments and the complete offline diagnostic tables, including analyses omitted from the condensed appendix. They contain derived numbers and hashed keys, not copies of the underlying corpora. No model or dataset license is superseded by this supplement. The submitted scripts are provided for anonymous review; no additional public redistribution license is asserted. Generative AI assisted with framing, implementation, testing, analysis, literature search and drafting. The scoring and table scripts use no generative service. The evaluated models run only in the explicitly selected local live mode.
