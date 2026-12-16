import json
import unittest
from test_local_model import AdapterTests
from structured_model import structured_chat


class StructuredTests(AdapterTests):
    def test_schema(self):
        def respond(content):
            self.server.raw = json.dumps({'choices': [{'message': {'role': 'assistant', 'content': content}}]}).encode()
        respond('{"answer": 42}')
        self.assertEqual(structured_chat('a question', 'integer', self.server.server_port), 42)
        schema = self.server.request_body['response_format']['schema']
        self.assertEqual(schema['properties'], {'answer': {'type': 'integer'}})
        self.assertNotIn('42', json.dumps(schema))
        for bad in ('{"answer": true}', '{"answer": 1, "answer": 2}', '{"answer": 1, "extra": 0}', '{"answer": 9223372036854775808}', 'not json'):
            respond(bad)
            with self.assertRaises(ValueError):
                structured_chat('a question', 'integer', self.server.server_port)
        respond('{"answer": "Paris"}')
        self.assertEqual(structured_chat('a question', 'string', self.server.server_port), 'Paris')
        respond('{"answer": " "}')
        with self.assertRaises(ValueError):
            structured_chat('a question', 'string', self.server.server_port)


if __name__ == '__main__':
    unittest.main()
