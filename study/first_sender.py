"""Recompute Section 6.3 from the released rankings and support indices."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def compare(rows, gold):
    first = bridge = changed = distractors = gains = losses = 0
    for row in rows:
        target = set(gold[row['uid']])
        a = set(row['slates']['first'])
        b = set(row['slates']['bridge'])
        first += target <= a
        bridge += target <= b
        changed += a != b
        distractors += a != b and (a & target) == (b & target)
        gains += target <= b and not target <= a
        losses += target <= a and not target <= b
    return dict(questions=len(rows), first_complete=first, bridge_complete=bridge,
                changed_sets=changed, distractors_only=distractors,
                coverage_gains=gains, coverage_losses=losses)


def two_supports(rows, gold, scores):
    questions = retained = completed = 0
    for row in rows:
        uid = row['uid']
        target = set(gold[uid])
        if len(target) != 2:
            continue
        questions += 1
        logits = scores[uid]
        top = logits.index(max(logits))
        if top != row['roots'][0]:
            raise ValueError('Top BGE passage does not match the first sender')
        selected = set(row['slates']['first'])
        if top in target and top in selected:
            retained += 1
            completed += target <= selected
    return dict(questions=questions, first_sender_retained_support=retained,
                other_support_also_retrieved=completed)


def report():
    main = read('bridge_routes.json')['rows']
    gold = read('routing_comparisons.json')['gold']
    scores = read('bridge_scores.json')['eval']['raw']['scores']
    counts = {}
    for corpus in ('hot', 'mus'):
        rows = [r for r in main if r['dataset'] == corpus]
        counts[corpus] = compare(rows, gold)
        counts[corpus]['two_supports'] = two_supports(rows, gold, scores)

    holdout = read('routing_holdout.json')
    rows = holdout['predictions']['rows']
    targets = holdout['gold']
    counts['holdout'] = compare(rows, targets)
    ceiling = 0
    for row in rows:
        target = set(targets[row['uid']])
        values = [row['upper'][j] if j in target else score
                  for j, score in enumerate(row['local'])]
        best = sorted(range(len(values)), key=lambda j: -values[j])[:4]
        ceiling += target.issubset(best)
    counts['holdout']['oracle_complete'] = ceiling
    counts['holdout']['repairable_first_misses'] = ceiling - counts['holdout']['first_complete']

    main_ids = {r['uid'] for r in main}
    remainder = [r for r in read('depth_dev.json')['rows'] if r['uid'] not in main_ids]
    counts['mus_remainder_four_supports'] = compare(
        [r for r in remainder if len(gold[r['uid']]) == 4], gold)
    return counts


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
