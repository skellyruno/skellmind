"""Schema-constrained local inference. The schema constrains type, not truth."""
import http.client
import json
from local_model import SYSTEM


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def structured_chat(prompt, kind, port=8080, timeout=90):
    if kind not in ('integer', 'string'):
        raise ValueError('answer type')
    if not isinstance(prompt, str) or not 1 <= len(prompt.encode('utf-8')) <= 8192:
        raise ValueError('prompt bounds')
    if not 1024 <= port <= 65535 or not 1 <= timeout <= 180:
        raise ValueError('request bounds')
    schema = {'type': 'object', 'properties': {'answer': {'type': kind}},
              'required': ['answer'], 'additionalProperties': False}
    body = json.dumps({'model': 'skellmind-qwen3-0.6b', 'messages': [
        {'role': 'system', 'content': SYSTEM + ' Return the answer as a JSON object with one answer field.'},
        {'role': 'user', 'content': prompt + '\n/no_think'}],
        'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'seed': 4606,
        'chat_template_kwargs': {'enable_thinking': False}, 'max_tokens': 128, 'stream': False,
        'response_format': {'type': 'json_schema', 'schema': schema}}).encode()
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError('local model HTTP status: ' + str(response.status))
        raw = response.read(131073)
        if len(raw) > 131072:
            raise RuntimeError('response bound')
        msg = json.loads(raw, object_pairs_hook=_unique)['choices'][0]['message']
        if msg.get('role') != 'assistant' or not isinstance(msg.get('content'), str):
            raise ValueError('invalid assistant message')
        obj = json.loads(msg['content'], object_pairs_hook=_unique)
        if not isinstance(obj, dict) or set(obj) != {'answer'}:
            raise ValueError('answer schema')
        value = obj['answer']
        if kind == 'integer' and (type(value) is not int or not -(2**63) <= value < 2**63):
            raise ValueError('integer bounds')
        if kind == 'string' and (not isinstance(value, str) or not 1 <= len(value.encode('utf-8')) <= 256 or not value.strip()):
            raise ValueError('string bounds')
        return value
    finally:
        conn.close()
