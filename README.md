# Single-pass weight editing for multiple-choice models

Can an agent improve multiple-choice accuracy by changing model weights before inference? We tested three edits on 138 ARC questions with 548 answer orderings. Each prediction uses one forward pass.

![A targeted edit fixed 53 answers and broke 44. A random edit to the same matrices flipped none.](figures/outcomes.gif)

The [targeted edit](edits/olmo_compile.py) increased OLMo accuracy from **57.30% to 58.94%**. It modified three attention matrices in layer 13 and the output head. A [random control](results/edit_olmo1b-rlvr1-full.json) of similar magnitude on the same four matrices changed no right-or-wrong outcomes.

## What changed across models?

![Paired accuracy changes and 95% intervals for OLMo rotation editing (+1.64 points), OLMo synthetic probes (−0.36), and SmolLM2 rotation editing (+0.91). All intervals cross zero.](figures/paired_effects.png)

Each interval keeps all orderings of a question together during resampling. All three include zero. The changes in individual predictions are clearer than the evidence for a general accuracy gain.

**Where the edits overlap.** Two OLMo programs independently targeted layer 13, attention head 9. The [synthetic probe](edits/olmo_mech.py) also changed a layer 15 MLP. It made five more questions consistent across orderings while losing two correct responses overall. The [SmolLM2 edit](edits/smollm_compile.py) changed only attention outputs in layers 22 and 23.

## How often did each edit change correctness?

Each row compares a model with its own unedited predictions. A correction turns a wrong response into a right one. A loss does the reverse. Accuracy counts all 548 responses. A question counts as consistent if the model selects the same answer text across all orderings, even when that answer is wrong. There are 138 questions.

| Model and intervention | Corrections | Losses | Accuracy | Consistent questions |
|---|---:|---:|---:|---:|
| [OLMo](results/edit_olmo1b-rlvr1-full.json) · unedited | — | — | 57.30% | 43 |
| OLMo · rotations | 53 | 44 | 58.94% | 42 |
| OLMo · random control for rotations | 0 | 0 | 57.30% | 43 |
| OLMo · synthetic probes | 29 | 31 | 56.93% | 48 |
| OLMo · random control for synthetic probes | 0 | 2 | 56.93% | 43 |
| [SmolLM2](results/edit_smollm2-17b-fast.json) · unedited | — | — | 64.60% | 46 |
| SmolLM2 · rotations | 15 | 10 | 65.51% | 48 |
| SmolLM2 · random control for rotations | 2 | 1 | 64.78% | 48 |

The synthetic edit and its random control both lost two correct responses on balance. The edit changed correctness on **60** responses, the control on **2**. Each control represents one random draw, so these comparisons cannot establish how often random edits would produce similar effects.

## Check the results and reproduce the figures

Run `python3.12 verify_results.py` with the standard library to check the paired counts, accuracy changes, control targets and table above against the released aggregates.

To regenerate the interval plot and both PDF figures in an isolated environment, run these commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install matplotlib==3.11.2 numpy==2.5.5
.venv/bin/python paired_effects.py
.venv/bin/python make_figures.py
```

[Evaluation methods](figures/fig1_mc_reversal.pdf) · [Direct edits and controls](figures/fig2_debug_and_weight_edit.pdf)

The [edit functions](edits/), [baselines](baselines.py) and [evaluation code](main.py) document the model runs. The plots use [aggregate scores](results/) and saved confidence intervals. Recomputing the intervals requires per-question predictions, which are excluded from this release. Model runs require PyTorch, Transformers, local checkpoints and task inputs. Checkpoints, raw examples and answer keys are excluded.
