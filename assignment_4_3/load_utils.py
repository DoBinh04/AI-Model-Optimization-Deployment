import json
import os


def maybe_load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None
