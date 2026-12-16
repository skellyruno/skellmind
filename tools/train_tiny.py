"""Two-layer transformer training on synthetic sequences; not natural language."""
import json
import torch
from torch import nn

def run():
    torch.set_num_threads(2)
    torch.manual_seed(4503)
    vocab = 16
    def samples(n, seed):
        g = torch.Generator().manual_seed(seed)
        start = torch.randint(vocab, (n, 1), generator=g)
        delta = torch.randint(1, 5, (n, 1), generator=g)
        seq = (start + delta * torch.arange(9)) % vocab
        return seq[:, :-1], seq[:, 1:]
    x, y = samples(1024, 4504)
    tx, ty = samples(256, 4505)
    # Independent draws from finite patterns; may overlap training sequences.
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, 32)
            self.pos = nn.Parameter(torch.zeros(8, 32))
            self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True), 2)
            self.out = nn.Linear(32, vocab)
        def forward(self, tokens):
            n = tokens.shape[1]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            return self.out(self.net(self.emb(tokens) + self.pos[:n], mask=mask))
    model = Tiny()
    def evaluate():
        model.eval()
        with torch.no_grad():
            logits = model(tx)
            return {'loss': float(nn.functional.cross_entropy(logits[:, 1:].reshape(-1, vocab), ty[:, 1:].reshape(-1))),
                    'accuracy': float((logits[:, 1:].argmax(-1) == ty[:, 1:]).float().mean())}
    before = evaluate()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    g = torch.Generator().manual_seed(4506)
    model.train()
    for _ in range(300):
        idx = torch.randint(len(x), (32,), generator=g)
        logits = model(x[idx])
        loss = nn.functional.cross_entropy(logits[:, 1:].reshape(-1, vocab), y[idx, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    after = evaluate()
    report = {'task': 'synthetic modular sequence completion', 'seed': 4503, 'steps': 300,
              'parameters': sum(p.numel() for p in model.parameters()), 'test_tokens': 256 * 7,
              'before': before, 'after': after, 'torch': torch.__version__}
    print(json.dumps(report, indent=2))
    assert after['loss'] < before['loss'] and after['accuracy'] > .8

if __name__ == '__main__':
    run()
