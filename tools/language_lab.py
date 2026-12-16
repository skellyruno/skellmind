"""Local phrase knowledge and quarantined evidence-driven learning; no automatic promotion."""
import hashlib
import json
import os
from pathlib import Path
from structured_model import _unique


def normalize(text):
    if not isinstance(text, str) or not 1 <= len(text.encode('utf-8')) <= 512:
        raise ValueError('phrase bounds')
    text = ' '.join(text.strip().casefold().split())
    if text.endswith('.'):
        text = text[:-1].rstrip()
    if not text:
        raise ValueError('empty phrase')
    return text


def read_pack(path):
    with Path(path).open('rb') as f:
        raw = f.read(1048577)
    if len(raw) > 1048576:
        raise ValueError('pack size')
    obj = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(obj, dict) or set(obj) != {'revision', 'pairs'} or not isinstance(obj['revision'], str) or not 1 <= len(obj['revision']) <= 128:
        raise ValueError('pack schema')
    return obj['revision'], table(obj['pairs']), hashlib.sha256(raw).hexdigest()


def table(pairs):
    if not isinstance(pairs, list) or len(pairs) > 4096:
        raise ValueError('pair bounds')
    out = {}
    for row in pairs:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('pair schema')
        a, b = map(normalize, row)
        if a in out and out[a] != b:
            raise ValueError('conflicting phrase')
        out[a] = b
    return out


def translate(prompt, path):
    revision, pairs, _ = read_pack(path)
    key = normalize(prompt)
    if key in pairs:
        return {'answer': pairs[key], 'engine': 'language_pack', 'assumption': revision + '; exact phrase only'}
    reverse = sorted(a for a, b in pairs.items() if b == key)
    if len(reverse) == 1:
        return {'answer': reverse[0], 'engine': 'language_pack', 'assumption': revision + '; reverse lookup'}
    raise ValueError('Unknown or ambiguous phrase. No translation invented.')


def configured_translation(prompt):
    path = os.environ.get('SKELLMIND_LANGUAGE_PACK')
    if not path:
        raise RuntimeError('Set SKELLMIND_LANGUAGE_PACK to a private local language pack.')
    return translate(prompt, path)


def propose(base_path, observations, qualification):
    """Learn candidate additions from corroborated examples; evaluate frozen holdout.

    observations: [phrase, gloss, evidence_id] with at least two independent IDs.
    Independence/accuracy of user-provided evidence is not established by this code.
    No file writes or model weight modification. No automatic promotion.
    """
    revision, base, digest = read_pack(base_path)
    if not isinstance(observations, list) or len(observations) > 4096:
        raise ValueError('observation bounds')
    held = table(qualification)
    if not held:
        raise ValueError('qualification required')
    support = {}
    evidence = set()
    for row in observations:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError('observation schema')
        a, b = map(normalize, row[:2]); source = normalize(row[2])
        if (a, source) in evidence:
            raise ValueError('duplicate evidence')
        evidence.add((a, source))
        support.setdefault(a, {}).setdefault(b, set()).add(source)
    candidate = dict(base)
    rejected = []
    for a, meanings in sorted(support.items()):
        if a in candidate or a in candidate.values() or len(meanings) != 1:
            rejected.append(a); continue
        b, ids = next(iter(meanings.items()))
        if len(ids) < 2 or b == a or b in candidate or b in candidate.values():
            rejected.append(a); continue
        candidate[a] = b
    before = sum(base.get(a) == b for a, b in held.items())
    after = sum(candidate.get(a) == b for a, b in held.items())
    regressions = sum(base.get(a) == b and candidate.get(a) != b for a, b in held.items())
    added = sorted(set(candidate) - set(base))
    # Require every addition to be independently checked. Keep the active pack immutable.
    coverage = all(held.get(a) == candidate[a] for a in added)
    return {'base_revision': revision, 'base_sha256': digest, 'added': [[a, candidate[a]] for a in added],
            'rejected': rejected, 'baseline_correct': before, 'candidate_correct': after,
            'regressions': regressions, 'qualification_cases': len(held),
            'eligible_for_review': bool(added and coverage and not regressions and after > before),
            'promoted': False}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('qualification', type=Path)
    args = parser.parse_args()
    def bounded_json(path):
        with path.open('rb') as f:
            raw = f.read(1048577)
        if len(raw) > 1048576:
            raise ValueError('evidence file size')
        return json.loads(raw, object_pairs_hook=_unique)
    print(json.dumps(propose(args.base, bounded_json(args.observations),
                             bounded_json(args.qualification)), indent=2))
