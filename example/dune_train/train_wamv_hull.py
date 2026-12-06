"""Reproducible offline hull training, isolated from existing checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml
from neupan.blocks import DUNETrain, ObsPointNet
from neupan.util import gen_inequal_from_vertex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='New output directory; existing directories are never overwritten')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = Path(__file__).with_name('usv_wamv_model.yaml')
    text = config_path.read_text()
    config = yaml.safe_load(text)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)  # small dense layers run faster without thread fan-out
    G, h = gen_inequal_from_vertex(np.array(config['robot']['vertices']).T)
    model = ObsPointNet(2, G.shape[0])
    trainer = DUNETrain(model, torch.tensor(G, dtype=torch.float32),
                        torch.tensor(h, dtype=torch.float32), str(args.output))
    (args.output / 'config.yaml').write_text(text)
    (args.output / 'geometry.json').write_text(json.dumps({
        'vertices': config['robot']['vertices'], 'G': G.tolist(), 'h': h.tolist(),
        'sdf_sha256': hashlib.sha256((ROOT / 'src/wamv_gz/models/wamv/wamv.sdf').read_bytes()).hexdigest(),
        'seed': 42, 'torch_version': torch.__version__, 'device': 'cpu',
    }, indent=2))
    trainer.start(**config['train'])


if __name__ == '__main__':
    main()
