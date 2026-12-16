"""SkellMind local-only open-weight adapter; no tool execution or cloud calls."""
import argparse
import http.client
import json

SYSTEM = ("You are SkellMind, a Skelly research assistant running on Qwen3 open weights. "
          "Be concise and accurate. Never invent measurements or claim actions you did not take. "
          "You have no tools or operating system permissions. Identify the upstream model honestly.")


def chat(prompt, port=8080, max_tokens=128, timeout=90):
    if not isinstance(prompt, str) or not 1 <= len(prompt.encode('utf-8')) <= 8192:
        raise ValueError('prompt bounds')
    if not 1024 <= port <= 65535 or not 1 <= max_tokens <= 512 or not 1 <= timeout <= 180:
        raise ValueError('request bounds')
    body = json.dumps({'model': 'skellmind-qwen3-0.6b', 'messages': [
        {'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt + '\n/no_think'}],
        'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'seed': 4507,
        'chat_template_kwargs': {'enable_thinking': False},
        'max_tokens': max_tokens, 'stream': False}).encode()
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError('local model HTTP status: ' + str(response.status))
        raw = response.read(131073)
        if len(raw) > 131072:
            raise RuntimeError('response bound')
        result = json.loads(raw)
        message = result['choices'][0]['message']
        answer = message.get('content')
        if message.get('role') != 'assistant' or not isinstance(answer, str) or not answer.strip():
            raise RuntimeError('empty or invalid response')
        return answer
    finally:
        connection.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompt')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    print(chat(args.prompt, args.port))
