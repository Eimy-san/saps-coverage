import argparse
import json
import random
from pathlib import Path


def seed_everything(seed: int):
    random.seed(seed)
    import numpy as np

    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Config:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    @staticmethod
    def from_json(path):
        with open(path) as f:
            return Config(**json.load(f))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.__dict__, f, indent=2)
