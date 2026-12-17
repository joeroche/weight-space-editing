"""Check the paper's single-pass comparisons against the released counts."""
import json
from math import isclose
from pathlib import Path


def verify(path):
    result = json.loads(path.read_text())
    arms = result["graded"]
    original = arms["original"]
    print(result["model"])
    for name, arm in arms.items():
        assert (arm["groups"], arm["rows"]) == (138, 548)
        delta = (arm["rescues"] - arm["losses"]) / arm["rows"]
        assert isclose(arm["paired_delta"], delta, abs_tol=1e-12), name
        assert isclose(arm["content_accuracy"], original["content_accuracy"] + delta), name
        if name.startswith("astra_"):
            control = arms["random_delta:" + name]
            assert arm["changed_params"] and set(arm["changed_params"]) == set(control["changed_params"])
            lo, hi = arm["ci95"]["paired_delta"]
            print(f"  {name:16} {100*delta:+.2f} pp   [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__ == "__main__":
    files = sorted(Path(__file__).with_name("results").glob("edit_*.json"))
    assert len(files) == 2
    for file in files:
        verify(file)
