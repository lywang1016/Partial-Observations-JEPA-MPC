# Partial Observations JEPA MPC

A recurrent JEPA estimates the current world from a forward-facing camera and predicts the next ten steps. A model predictive controller (MPC) uses those forecasts to choose a move, executes the first action and replans with the next observation.

The 8×8 world has a known static map and one or two moving obstacles. Each obstacle occupies one cell or a rigid horizontal or vertical pair. Bodies translate and reflect deterministically. A blocked move still turns the camera, while Wait preserves its orientation. Each real step supplies a 32×32 grayscale image and its visibility mask. A shared predictor and a ConvGRU update a 64×384 belief. Future rollouts use the same predictor without future observations. Training uses one realized trajectory per history (K1), a recurrent EMA teacher and seven jointly trained decoder heads.

## Setup

Run all commands from the repository root. Use Python 3.11 or 3.12. For GPU training, install a compatible CUDA build of PyTorch in the environment before installing the remaining requirements. The scripts automatically choose CUDA when available. CPU mode works for checks and is slow for a complete run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For a GPU run, confirm the last command prints `True`. Add `--device cuda` to training, evaluation or the GUI to require CUDA explicitly.

## Reproduce a run

Choose one column. Use the resume row only after pausing. Evaluation is optional and the GUI reads the trained checkpoint directly.

| Step | Full, default | Current, original augmented run |
| --- | --- | --- |
| 1. Generate locally | `python3 generate_data.py` | `python3 generate_data.py --scale current` |
| 2. Train | `python3 train.py` | `python3 train.py --scale current` |
| 3. Resume | `python3 train.py --resume` | `python3 train.py --scale current --resume` |
| 4. Evaluate | `python3 evaluate.py` | `python3 evaluate.py --scale current` |
| 5. Open Pygame | `python3 gui.py` | `python3 gui.py --scale current` |

### Data and training budgets

The default generator builds both profiles so either training command works. Use `--scale current` during generation to build just the smaller profile. Repeating generation verifies existing checksums. No external dataset, checkpoint or earlier project is required.

| Training setting | `full` | `current` |
| --- | ---: | ---: |
| Distinct maps | 65,536 | 16,384 |
| Episodes | 524,288 | 131,072 |
| Natural trajectories | 471,859 (90%) | 98,304 (75%) |
| Two singles at an asymmetric wall | 15,729 (3%) | 10,486 (8%) |
| Rigid bar at an asymmetric wall | 15,729 (3%) | 9,175 (7%) |
| Observed bodies with a later conflict | 20,971 (4%) | 13,107 (10%) |
| Epochs | 6 | 3 |
| Updates per epoch | 16,384 | 4,096 |
| Total updates | 98,304 | 12,288 |

The profiles share the same validation, test and paired challenge splits. Training maps are disjoint from held-out layouts under rotations and reflections. Both profiles use seed 42, 32 episodes per update, four forecast origins per episode and H10. The full run has eight times as many updates. Its data mixture and epoch budget both change, so a difference in scores cannot be attributed to dataset size alone.

### Pause and resume

Press **Ctrl+C once** during training and wait for the trainer to finish its update and print `PAUSED`. Resume using the same scale. The trainer restores the online model, EMA teacher, optimizer, update number and random state from `runs/<scale>/last.pt`. The deterministic sampler and learning rate resume at that update. A fresh run refuses to overwrite an existing run.

Use an absolute update limit to split a long run without changing its schedule. For example, these commands train the first full epoch and then finish the six-epoch schedule.

```bash
python3 train.py --stop-after 16384
python3 train.py --resume
```

Choose any custom total epoch count with `--epochs N` on the first launch. Resume inherits it. Changing the data scale or schedule requires a separate run. Use `--run-dir PATH` for an independent run and repeat that flag when resuming. When moving to another machine, copy the run directory and use the same generated dataset. CUDA probing selects a microbatch and gradient accumulation plan while preserving the effective batch size. Use `--resume --retune` to repeat probing after a change in available GPU memory.

### Evaluation

The trainer selects `runs/<scale>/best.pt` by the lowest mean validation occupancy Brier over H1–H10. Evaluation replays the validation sample (2,048 forecast origins by default), all 262,144 test origins from 4,096 episodes and 512 held-out pairs. Each pair compares the full observation history with a reset to an identical recent suffix. The four tasks cover hidden count, partial body, one versus two and asymmetric walls.

The terminal prints the occupancy Brier score (sum of squared errors over 64 cells, lower is better), the matched Bayes reference, squared distance to that reference, occupancy mass, subgroup results and seven accuracies at **H0, H1, H5, H10 and the H1–H10 mean**. H0 refers to the current belief after observing the frame.

| Decoder head | What counts as correct |
| --- | --- |
| Robot position | Highest-probability cell matches the robot |
| Static map | Fraction of cells correctly classified at 0.5 |
| Dynamic occupancy | All 64 cells match after thresholding at 0.5 |
| Heading | Correct direction on truly occupied cells |
| Actual motion | Correct displacement on truly occupied cells with a valid motion label |
| Body count | Correct class among 1 or 2 bodies |
| Occupied area | Correct class among 1 to 4 occupied cells |

Results go to `runs/<scale>/eval/step<update>_test.zip`. It contains `summary.json`, `decoder_accuracy.csv`, `horizons.csv`, `pairs.csv` and paired illustrations. CSV accuracies are fractions. Use `--pairs-only` for just the four challenges. Use `--test-episodes 16` for a shorter test preview with a separate archive. Evaluation and the GUI both accept `--checkpoint PATH` for a compatible checkpoint from the selected scale.

### Pygame and MPC

The GUI starts at asymmetric wall pair 421. **Swap A/B**, **Suffix** and **Compare** isolate the effect of earlier observations. **Prior** and **H0** show the belief before and after the current observation. Select a forecast tile and enable **Sync** to compare it with the simulator at that horizon.

Use **Random**, **Build**, **Save** and **Scenes** to explore or create worlds. Saved scenes are under `runs/gui/scenes/`. Risk and exploration weights default to 20 and 30. Press **Space** to play, **N** to step, the arrow keys to move or turn, **W** to wait and **F1** for help.

```bash
python3 gui.py --pair 421 --compare
python3 gui.py --showcase 3 --horizon 10 --risk 20 --explore 30
python3 gui.py --engine bayes
```

The last command opens the analytic reference after generation, even before training. Add `--scale current` if you generated only that profile.

## Optional checks

After default data generation, verify every transition, run the regression tests and check the GUI without opening a window. The last command needs a trained full checkpoint.

```bash
python3 generate_data.py --audit
python3 -m unittest discover -s tests -v
python3 gui.py --smoke
```

Datasets, runs, local environments and checkpoints are ignored by Git. The bundled DejaVu fonts retain their license in `lookout/fonts/LICENSE.txt`.
