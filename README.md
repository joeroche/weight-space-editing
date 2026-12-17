# Weight-space editing

Can an agent improve multiple-choice accuracy by changing model weights before inference? We tested three edits on 138 ARC questions with 548 answer orderings. Each prediction uses one forward pass.

![A targeted edit fixed 53 answers and broke 44. A random edit to the same matrices flipped none.](figures/outcomes.gif)

The [targeted edit](edits/olmo_compile.py) increased OLMo accuracy from **57.30% to 58.94%**. It modified three attention matrices in layer 13 and the output head. A [random control](results/edit_olmo1b-rlvr1-full.json) of similar magnitude on the same four matrices changed no right-or-wrong outcomes.

## What changed across models?

![Paired accuracy changes and 95% intervals for OLMo rotation editing (+1.64 points), OLMo synthetic probes (−0.36), and SmolLM2 rotation editing (+0.91). All intervals cross zero.](figures/paired_effects.png)

Each interval keeps all orderings of a question together during resampling. All three include zero. The changes in individual predictions are clearer than the evidence for a general accuracy gain.

**Where the edits overlap.** Two OLMo programs independently targeted layer 13, attention head 9. The [synthetic probe](edits/olmo_mech.py) also changed a layer 15 MLP. It made five more questions consistent across orderings while losing two correct responses overall. The [SmolLM2 edit](edits/smollm_compile.py) changed only attention outputs in layers 22 and 23.

## Check the results and reproduce the figures

Run with Python 3.12 from the repository root.

```sh
python verify_results.py
python -m pip install matplotlib numpy
python paired_effects.py
python make_figures.py
```

[Evaluation methods](figures/fig1_mc_reversal.pdf) · [Direct edits and controls](figures/fig2_debug_and_weight_edit.pdf)

The [edit functions](edits/), [baselines](baselines.py) and [evaluation code](main.py) document the model runs. Figure generation uses only [aggregate scores](results/). Model runs require PyTorch, Transformers, local checkpoints and task inputs. Checkpoints, raw examples and answer keys are excluded.
