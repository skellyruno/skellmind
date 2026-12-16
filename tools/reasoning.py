"""Verified arithmetic routes; unsupported requests remain unverified model output."""
import re
from structured_model import structured_chat

LIMIT = 2**63
_INT = r'(-?[0-9]{1,18})'
_ARITH = re.compile(r'(?:what is )?' + _INT + r'\s*(\+|-|\*|times)\s*' + _INT + r'\s*\??', re.I)
_SEQ = re.compile(r'what comes next:\s*(-?[0-9]{1,18}(?:\s*,\s*-?[0-9]{1,18}){2,15})\s*\?', re.I)


def exact(prompt):
    if not isinstance(prompt, str) or not 1 <= len(prompt.encode('utf-8')) <= 8192:
        raise ValueError('prompt bounds')
    match = _ARITH.fullmatch(prompt.strip())
    if match:
        a, op, b = match.groups(); a, b = int(a), int(b)
        value = a + b if op == '+' else a - b if op == '-' else a * b
        if not -LIMIT <= value < LIMIT:
            raise OverflowError('exact integer overflow')
        return {'answer': value, 'engine': 'exact_integer', 'assumption': None}
    match = _SEQ.fullmatch(prompt.strip())
    if match:
        seq = [int(x) for x in match.group(1).split(',')]
        delta = seq[1] - seq[0]
        if all(b-a == delta for a,b in zip(seq, seq[1:])):
            value = seq[-1] + delta
            if not -LIMIT <= value < LIMIT:
                raise OverflowError('exact integer overflow')
            return {'answer': value, 'engine': 'exact_progression', 'assumption': 'constant difference'}
    return None


def answer(prompt, kind, port=8080):
    if kind not in ('integer', 'string'):
        raise ValueError('answer type')
    result = exact(prompt) if kind == 'integer' else None
    if result is not None:
        return result
    return {'answer': structured_chat(prompt, kind, port), 'engine': 'model_unverified', 'assumption': None}
