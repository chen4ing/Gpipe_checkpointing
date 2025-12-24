import yaml
import argparse
from typing import Any


class LoadConfig(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # values is the path to the config file
        with open(values, "r") as f:
            cfg = yaml.safe_load(f)
        setattr(namespace, self.dest, cfg)
        for key, val in cfg.items():
            setattr(namespace, key, val)
