"""Reproducible bounded neural adaptation: disjoint synthetic grid splits."""
import copy
import json
import pathlib
import torch
import numpy as np
from torch import nn


def run(out):
    torch.set_num_threads(2)
    torch.manual_seed(4602)
    coords = torch.cartesian_prod(torch.arange(-20, 21), torch.arange(-20, 21)).float() / 20
    order = torch.randperm(len(coords), generator=torch.Generator().manual_seed(4603))
    train, val, test = order[:1000], order[1000:1300], order[1300:]
    assert not set(train.tolist()) & set(test.tolist()) and not set(val.tolist()) & set(test.tolist())

    def data(ids, task):
        xy = coords[ids]
        label = ((xy[:, 0] * xy[:, 1] >= 0) if task == 0 else (xy.square().sum(1) < .5)).long()
        x = torch.cat((xy, torch.full((len(ids), 1), float(task))), dim=1)
        return x, label

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))

        def forward(self, x):
            return self.layers(x)

    def fit(model, x, y, seed, steps):
        gen = torch.Generator().manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=.006)
        model.train()
        for _ in range(steps):
            idx = torch.randint(len(x), (64,), generator=gen)
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()

    def score(model, ids):
        model.eval()
        with torch.no_grad():
            return [int((model(x).argmax(1) == y).sum()) for x, y in (data(ids, 0), data(ids, 1))]

    old = Net(); xa, ya = data(train, 0); xb, yb = data(train, 1)
    fit(old, xa, ya, 4604, 350)
    recent, replay = copy.deepcopy(old), copy.deepcopy(old)
    fit(recent, xb, yb, 4605, 400)
    fit(replay, torch.cat((xa[:256], xb)), torch.cat((ya[:256], yb)), 4605, 400)
    models = {'original': old, 'recent_only': recent, 'rehearsal': replay}
    validation = {k: score(v, val) for k, v in models.items()}
    # Frozen qualification policy, independent of final test: require <=2 old
    # validation losses and >=90% new accuracy; otherwise keep original.
    eligible = [k for k in ('recent_only', 'rehearsal') if validation[k][0] >= validation['original'][0] - 2 and validation[k][1] >= 270]
    selected = max(eligible, key=lambda k: sum(validation[k])) if eligible else 'original'
    result = {'seed': 4602, 'split_seed': 4603, 'train_points': len(train), 'validation_points': len(val),
              'test_points_per_task': len(test), 'replay_points': 256, 'adaptation_steps_each': 400,
              'validation_correct': validation, 'test_correct': {k: score(v, test) for k, v in models.items()},
              'selected_on_validation': selected, 'torch': torch.__version__}
    out.mkdir(parents=True, exist_ok=True)
    # JSON numeric weights only, never executable pickle.
    weights = {k: v.detach().tolist() for k,v in models[selected].state_dict().items()}
    (out/'neural_weights.json').write_text(json.dumps(weights))
    restored = json.loads((out/'neural_weights.json').read_text())
    max_error = 0.0
    for task in (0, 1):
        x, _ = data(test, task)
        z = x.numpy().astype(np.float64)
        for layer in (0, 2, 4):
            z = z @ np.asarray(restored[f'layers.{layer}.weight']).T + np.asarray(restored[f'layers.{layer}.bias'])
            if layer != 4:
                z = np.tanh(z)
        with torch.no_grad():
            ref = models[selected](x).numpy()
        max_error = max(max_error, float(np.max(np.abs(z-ref))))
        assert np.array_equal(z.argmax(1), ref.argmax(1))
    assert max_error < 1e-4
    result['restored_test_predictions'] = 2*len(test)
    result['max_logit_error'] = max_error
    (out/'neural_adaptation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=pathlib.Path,default=pathlib.Path('neural-evidence'))
    run(parser.parse_args().out)
