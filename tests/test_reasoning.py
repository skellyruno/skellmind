import pathlib
import random
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
from reasoning import answer, exact


class ReasoningTests(unittest.TestCase):
    def test_integer_cases(self):
        rng = random.Random(4607)
        for _ in range(1024):
            a,b = rng.randrange(-1000000,1000000),rng.randrange(-1000000,1000000)
            for op, want in [('+',a+b),('-',a-b),('*',a*b)]:
                result = exact(f'What is {a} {op} {b}?')
                self.assertEqual(result, {'answer': want, 'engine': 'exact_integer', 'assumption': None})
        with self.assertRaises(OverflowError):
            exact('999999999999999999 * 999999999999999999')
        self.assertIsNone(exact('1 + 2; print(1)'))

    def test_progressions(self):
        rng = random.Random(4608)
        for _ in range(1024):
            start,delta = rng.randrange(-1000000,1000000),rng.randrange(-1000,1000)
            result = exact(f'What comes next: {start}, {start+delta}, {start+2*delta}?')
            self.assertEqual(result['answer'], start+3*delta)
            self.assertEqual(result['assumption'], 'constant difference')
        self.assertIsNone(exact('What comes next: 1, 2, 4?'))

    def test_routing(self):
        with patch('reasoning.structured_chat', return_value='Tokyo') as model:
            self.assertEqual(answer('What is 7 + 6?', 'integer')['answer'], 13)
            model.assert_not_called()
            self.assertEqual(answer('Capital of Japan?', 'string')['engine'], 'model_unverified')
            model.assert_called_once()


if __name__ == '__main__':
    unittest.main()
