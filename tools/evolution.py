"""Bounded offline candidate qualification. No code execution or automatic promotion."""
import hashlib
import json
import math
from collections import Counter


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def qualify(baseline, candidates, validation, holdout, predict):
    """Select on validation alone, qualify once on independent holdout.

    Inputs are [example_id, input, expected] triples; caller owns independence.
    Configurations are JSON data and predict is a trusted local function.
    """
    if not 1 <= len(candidates) <= 32 or not 8 <= len(validation) <= 4096 or not 8 <= len(holdout) <= 4096:
        raise ValueError('qualification bounds')
    def ids(rows):
        result = set()
        for row in rows:
            if len(row) != 3 or not isinstance(row[0], str) or not row[0] or row[0] in result:
                raise ValueError('example identity')
            result.add(row[0])
        return result
    if ids(validation) & ids(holdout) or {fingerprint(r[1]) for r in validation} & {fingerprint(r[1]) for r in holdout}:
        raise ValueError('qualification overlap')
    def scored(config, rows):
        return [predict(config, row[1]) == row[2] for row in rows]
    def comparison(base, new):
        return {'baseline_correct': sum(base), 'candidate_correct': sum(new), 'regressions': sum(a and not b for a,b in zip(base,new)), 'cases': len(base)}
    base_v = scored(baseline, validation)
    attempts = []
    for config in candidates:
        metrics = comparison(base_v, scored(config, validation))
        attempts.append({'config': config, **metrics})
    eligible = [x for x in attempts if not x['regressions'] and x['candidate_correct'] > x['baseline_correct']]
    winner = max(eligible, key=lambda x: x['candidate_correct'])['config'] if eligible else baseline
    test = comparison(scored(baseline, holdout), scored(winner, holdout))
    qualified = bool(eligible and not test['regressions'] and test['candidate_correct'] > test['baseline_correct'])
    report = {'version': 1, 'baseline': baseline, 'selected': winner, 'validation': attempts,
              'holdout': test, 'validation_sha256': fingerprint(validation), 'holdout_sha256': fingerprint(holdout),
              'eligible_for_review': qualified, 'promoted': False}
    return {**report, 'report_sha256': fingerprint(report)}


def tokens(text):
    if not isinstance(text, str) or not 1 <= len(text.encode('utf-8')) <= 4096:
        raise ValueError('text bounds')
    import re
    return set(re.findall(r'[a-z0-9]{1,64}', text.casefold()))


def one_edit(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 5 or abs(len(a)-len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x,y in zip(a,b)) == 1
    if len(a) > len(b):
        a,b = b,a
    for i in range(len(b)):
        if b[:i] + b[i+1:] == a:
            return True
    return False


class EvidenceMemory:
    """Read-only bounded local retrieval research, not learned embeddings."""
    def __init__(self, records):
        if not isinstance(records, dict) or not 1 <= len(records) <= 256:
            raise ValueError('memory size')
        self.records = {key: tokens(value) for key,value in records.items()}
        if any(not isinstance(k, str) or not k or len(k)>64 for k in records):
            raise ValueError('record identity')
        self.df = Counter(t for terms in self.records.values() for t in terms)

    def predict(self, config, query):
        if config not in ('overlap','idf','idf-edit'):
            raise ValueError('retrieval method')
        q = tokens(query)
        scores = []
        for key, terms in self.records.items():
            score = 0.0
            for word in sorted(q):
                matches = [t for t in terms if t == word or (config == 'idf-edit' and one_edit(t,word))]
                if matches:
                    score += max((1.0 if config == 'overlap' else math.log1p(len(self.records)/self.df[t])) * (1.0 if t == word else .6) for t in matches)
            scores.append((score,key))
        scores.sort(reverse=True)
        if scores[0][0] <= 0 or (len(scores)>1 and scores[0][0] <= scores[1][0]):
            return None
        return scores[0][1]


class GuardianRegistry:
    """Explicit in-memory activation and rollback for trusted local reports.

    A report digest detects accidental changes, not forgery or authorization.
    The caller must retain the evidence and independently authorize activation.
    """
    def __init__(self, baseline):
        self._history = [json.loads(json.dumps(baseline, allow_nan=False))]

    @property
    def active(self):
        return json.loads(json.dumps(self._history[-1]))

    def activate(self, report, *, approved=False):
        if approved is not True or len(self._history) >= 64:
            raise ValueError('activation requires explicit approval and capacity')
        raw = dict(report)
        digest = raw.pop('report_sha256', None)
        if digest != fingerprint(raw) or raw.get('version') != 1 or raw.get('promoted') is not False:
            raise ValueError('invalid report')
        if raw.get('baseline') != self.active or raw.get('eligible_for_review') is not True:
            raise ValueError('stale or ineligible candidate')
        test = raw['holdout']
        if test['regressions'] or not test['candidate_correct'] > test['baseline_correct']:
            raise ValueError('holdout gate')
        self._history.append(json.loads(json.dumps(raw['selected'], allow_nan=False)))
        return self.active

    def rollback(self):
        if len(self._history) < 2:
            raise ValueError('no previous activation')
        self._history.pop()
        return self.active
