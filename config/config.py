import yaml
from types import SimpleNamespace

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    def to_ns(x):
        if isinstance(x, dict):
            # SimpleNamespace requires string keys
            return SimpleNamespace(**{str(k): to_ns(v) for k, v in x.items()})
        if isinstance(x, list):
            return [to_ns(v) for v in x]
        return x

    return to_ns(cfg)
