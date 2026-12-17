"""Check the paper's single-pass comparisons against the released counts."""
import json
from math import isclose
from pathlib import Path


TABLE_ROWS = {
    "OLMo-2-0425-1B-RLVR1": [
        ("[OLMo](results/edit_olmo1b-rlvr1-full.json) · unedited", "original"),
        ("OLMo · rotations", "astra_compile"),
        ("OLMo · random control for rotations", "random_delta:astra_compile"),
        ("OLMo · synthetic probes", "astra_mech"),
        ("OLMo · random control for synthetic probes", "random_delta:astra_mech"),
    ],
    "SmolLM2-1.7B-Instruct": [
        ("[SmolLM2](results/edit_smollm2-17b-fast.json) · unedited", "original"),
        ("SmolLM2 · rotations", "astra_smollm"),
        ("SmolLM2 · random control for rotations", "random_delta:astra_smollm"),
    ],
}


def verify(path):
    result = json.loads(path.read_text())
    arms = result["graded"]
    original = arms["original"]
    readme = (path.parent.parent / "README.md").read_text().splitlines()
    for label, key in TABLE_ROWS[result["model"]]:
        arm = arms[key]
        counts = "— | —" if key == "original" else f"{arm['rescues']} | {arm['losses']}"
        consistent = arm["consistency"] * arm["groups"]
        assert isclose(consistent, round(consistent)), key
        row = f"| {label} | {counts} | {arm['content_accuracy']:.2%} | {round(consistent)} |"
        assert readme.count(row) == 1, f"Expected README row: {row}"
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
