"""Check how much the original CPU orthogonal initialization changes arm 000."""
import argparse
import torch
from scripts.emotic import d9_task0_factors as f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['smoke','formal'])
    args = parser.parse_args()
    common = f.BASE
    f.BASE = common / 'init72'
    # Only the QR/truncated-normal initialization uses the original thread count.
    base = f.r.MultiLaneModel

    def initialize(*a, **kw):
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(72)
            return base(*a, **kw)
        finally:
            torch.set_num_threads(previous)

    f.r.MultiLaneModel = initialize
    torch.use_deterministic_algorithms(True)
    f.fit(args.phase, '000')
    root = f.BASE / args.phase / '000'
    cfg = f.read(root/'config.json')
    cfg['initialization_threads'] = 72
    f.write(root/'config.json', cfg)
    state = torch.load(root/'task0.pt', map_location='cpu')
    anchor = torch.load(f.OLD/'checkpoints/task0.pth', map_location='cpu')['model']
    for name, value in state.items():
        if name.startswith('prompts.'):
            torch.testing.assert_close(value[:, 1:], anchor[name][:, 1:], rtol=0, atol=0)
    ref = f.read(common/args.phase/'000/history.json')
    history = f.read(root/'history.json')
    assert len(ref) == len(history)
    for a,b in zip(history,ref):
        assert a['order'] == b['order'] and a['pixel_probe'] == b['pixel_probe']
    print('Identical sample order and pixel probes; unused prompts match historical archive.')


if __name__ == '__main__':
    main()
