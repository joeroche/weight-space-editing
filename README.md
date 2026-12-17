# Weight-space editing

Can an agent improve multiple-choice accuracy by changing model weights before inference? We tested three edits on 138 ARC questions with 548 answer orderings. Each prediction uses one forward pass.

![A targeted edit fixed 53 answers and broke 44. A random edit to the same matrices flipped none.](figures/outcomes.gif)

The [OLMo edit](edits/olmo_compile.py) changed three attention matrices in layer 13 and the output head. A [random perturbation](results/edit_olmo1b-rlvr1-full.json) of similar size on those same matrices changed no right-or-wrong outcomes.

## Single-pass accuracy

| Model | Edit | Original | Edited | Paired change, 95% interval (pp) |
|---|---|---:|---:|---:|
| OLMo-2 1B RLVR1 | Attention and MLP | 57.30% | 56.93% | −0.36 [−2.97, +2.37] |
| OLMo-2 1B RLVR1 | Attention and output head | 57.30% | 58.94% | +1.64 [−1.47, +4.74] |
| SmolLM2 1.7B Instruct | Attention outputs | 64.60% | 65.51% | +0.91 [−0.92, +3.08] |

We resampled source questions together with their orderings. All three intervals include zero. The edits changed behavior, but the accuracy gains remain uncertain.

## Check the results and reproduce the figures

Run with Python 3.12 from the repository root.

```sh
python verify_results.py
python -m pip install matplotlib numpy
python make_figures.py
```

[Evaluation methods](figures/fig1_mc_reversal.pdf) · [Direct edits and controls](figures/fig2_debug_and_weight_edit.pdf)

The [edit functions](edits/), [baselines](baselines.py) and [evaluation code](main.py) document the model runs. Figure generation uses only [aggregate scores](results/). Model runs require PyTorch, Transformers, local checkpoints and task inputs. Checkpoints, raw examples and answer keys are excluded.
