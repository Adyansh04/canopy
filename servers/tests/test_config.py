"""Reading the server's configuration and its overrides."""

import argparse
import sys
from pathlib import Path

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic.config import load_config  # noqa: E402
from semantic.server import (  # noqa: E402
    DESCRIBERS,
)

from .fakes import Scratch


class ConfigTest(Scratch):
    def test_flags_and_overrides(self):
        args = argparse.Namespace(
            config=None,
            host=None,
            port=None,
            device=None,
            detector="yoloe-pf",
            embedder=None,
            describer="openai",
            set=[
                "gemini.object=[gemma-4-26b-a4b-it]",
                "yoloe.imgsz=800",
                "yoloe-pf.max_det=50",
                f"gemini.key_file={self.dir}/none",
                f"gemini.usage_file={self.usage}",
            ],
        )
        config = load_config(args)
        self.assertEqual((config["detector"], config["describer"]), ("yoloe-pf", "openai"))
        self.assertEqual((config["yoloe"]["imgsz"], config["yoloe"]["half"]), (800, True))
        # A section named with a hyphen takes its own keys, not its prefix's.
        self.assertEqual(config["yoloe-pf"]["max_det"], 50)
        self.assertEqual(config["yoloe"]["max_det"], 100)
        self.assertEqual(DESCRIBERS["gemini"](config)._routes["object"], ["gemma-4-26b-a4b-it"])
