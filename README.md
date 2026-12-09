# Headroom

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/demonjd2026-afk/headroom/actions/workflows/ci.yml/badge.svg)](https://github.com/demonjd2026-afk/headroom/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/PICO%20OS-6-4d7fff)
![Kotlin](https://img.shields.io/badge/Kotlin-2.0-7F52FF)
![Spatial SDK](https://img.shields.io/badge/PICO%20Spatial%20SDK-6.3.4-0B1020)

**Step inside a tiny transformer. Take out one of its attention heads. Watch it get the answer wrong.**

Headroom is a native PICO OS 6 spatial app. It runs a real two-layer transformer on the device, with
no network, and puts the model in front of you: the digits it reads, its eight attention heads, and
lines for where each head is looking. The answers, confidences, lines and "what this answer depends
on" sentences are computed on the device for the digits you chose. The evidence page shows offline
measurements, read from the same file the eval script wrote, beside tests you run on the device. The
guide strip is fixed wording around numbers from the model. Motion is for legibility only: the timing
of the moving dots, the slow sway of the 3D model, the brief flash when an answer changes, and a
pulled head coming forward carry no measurement.

Entry for the [Build with AI: PICO Space Program](https://pico-space-program.devpost.com/) hackathon, Android track.

## What you do in it

Everything starts in one console window, and a yellow strip tells you the next step.

1. **Lab page.** Pick six digits or press Shuffle. The model sorts them and shows how sure it was of
   each one. Two small heat maps show where each attention head is looking.
2. **Model page.** Press *See how it works* for a labelled diagram: what the model reads, its two
   layers of heads, and what it writes. Beside it, sentences such as "Layer 1 head 4: without it,
   confidence falls from 99% to 2%" are measured by removing each head for the input on screen.
3. **Break it.** Tap a head to remove it. The model runs again without it, and wrong answers turn red,
   often with the model still 99% sure.
4. **Evidence page.** Bars show how much the model depends on each head. Press *Test 500 random inputs
   now* and the device re-runs the experiment on fresh inputs, beside the offline measurement.
5. **Step inside it in 3D.** One press from the first page. The same model as a volume with depth:
   digits at the front, heads behind them, answers at the back, and dots of light moving along the
   lines. Press a head and pull it out of the model, or tap it: it comes towards you and leaves for a
   shelf at the side, and can be pulled or tapped back. Drag the dark panel to turn the model and see
   its depth; tap the panel to undo the turn. The guide, Test 500, Shuffle, Restore and Back are all
   inside the volume, so the whole experiment can be done without leaving it.

   Two things exist only in the 3D view. **White lines between the layers** show layer 1 feeding
   layer 2: how much a layer-2 head's output changes when that layer-1 head is removed, measured live
   for the digits on screen. Up to four of the strongest links are drawn; every layer-1 head feeds every layer-2 head to some degree. **A percentage beside each head** shows how often that head's strongest
   look lands on the digit being written (E8). Tap a different answer at the back and the percentages
   move from head to head: layer 1 head 1 finds the first digit 82% of the time, layer 1 head 4 finds the last one over 99% of the time (shown as 100%).
6. **Your turn: how much headroom does it have?** The guide ends with two experiments, each checked on
   the device with 500 fresh inputs. First find a head the model barely needs (one head out, 90% or
   more still sorted). Then find two it can lose together (80% or more; on the 20,000-input measurement
   the best pair keeps 89.2%, so a 500-input test of it usually lands between 86% and 92%). Only two
   pairs manage it, and no three heads can go: every one of the 256 ways to remove heads was measured (E7).

## Architecture

![Architecture](docs/architecture.png)

| Module | What it is | How it is checked |
| --- | --- | --- |
| `model/` | PyTorch definition, training script, float64 NumPy reference | torch and NumPy agree to 1.6e-5 on logits |
| `evals/` | The eval script and its output, `results.json` | see below |
| `core/` | Pure-Kotlin forward pass, ablation, state reducer, per-input head influence, guide wording, tap-or-drag gesture logic, layout and motion maths, tone synthesis. No Android imports | 34 JVM tests |
| `app/` | PICO Spatial SDK UI: one console window with three pages, and one volumetric 3D model | type-checked against SDK 6.3.4, then run on the PICO Emulator |

## Evals

`python evals/run_evals.py` writes `evals/results.json`. The app ships that file and the Evidence
page reads it. The few measured numbers that are written into the app's code (challenge thresholds,
head roles) are checked against that file by tests.

| # | Question | Result |
| --- | --- | --- |
| E1 | Does the model sort correctly? | **1,000,000 of 1,000,000** possible inputs, greedy decoding. Exhaustive, so there is no test split to argue about |
| E2 | Do the two reference implementations agree? | max logit difference 1.6e-5 (3.1e-5 with a head ablated) |
| E3 | Is removing a head an exact operation? | Residual stream equals embeddings + head outputs + MLP outputs to 1e-14 |
| E4 | What does each head do to accuracy when removed? | see table |
| E5 | Does gradient head importance predict ablation damage? | Spearman 0.74. Only eight heads, and gradients were taken per 500-example minibatch, so this is weak evidence |
| E6 | Are attention beams a faithful account of the answer? | Partly. See below |
| E7 | How many heads can it lose? | All 256 ways to remove heads, measured. One head: three choices keep 90%. Two heads: the best pair keeps 89%. Three: the best keeps 57% |
| E8 | Which head finds which answer? | Per head and answer slot, how often the head's strongest look is on the digit being written. Layer 1 head 1: 82% for the first digit (chance 22%). Layer 1 head 4: 99.7% for the last (shown as 100%), 0% for the first |

**E4. Sequences still sorted with one head removed** (100,000 inputs):

| | Head 1 | Head 2 | Head 3 | Head 4 |
| --- | --- | --- | --- | --- |
| Layer 1 | 30.7% | 67.5% | 41.5% | 5.9% |
| Layer 2 | 94.5% | 93.6% | 99.9% | 56.4% |

**E7. The model's headroom** (20,000 inputs for each of the 256 head subsets). Best result for each number
of heads removed:

| Heads removed | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Still sorted, best choice | 100% | 99.9% | 89.2% | 56.6% | 20.3% | 10.6% | 0.7% |

The two challenges in the app use thresholds read off these results, and a test fails if `results.json`
and the thresholds ever disagree. The one-head figures here (20,000 inputs) differ by a few tenths of a
percent from E4 (100,000 inputs) because the samples differ; the evidence page labels each number with
its sample size. Because every combination was measured, the evidence page shows an offline
number beside the on-device result whichever heads you remove.

**E6. How far to trust the beams.** Hiding the one to three positions the heads attend to most lowers the
model's confidence in its answer by 0.64 on a 0 to 1 scale (average over k = 1, 2, 3); hiding the same
number of random positions lowers it by 0.28. Showing only the attended positions still costs 0.36
(random: 0.64). Attention is clearly better than
chance as an account of what mattered, and clearly not complete. This was measured on the intact model, with
attention averaged over all heads, and the hidden positions can be the separator or earlier answers as well as digits. The evidence page states the two numbers and the "not the whole story" conclusion, and the app never
calls a beam the "reason" for an output.

## Research this is built on

| Paper | What it changed in the design |
| --- | --- |
| Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) | Heads write to the residual stream independently, so the model is built without attention biases and with per-head output matrices. Removing a head is then exact (E3) |
| Michel, Levy, Neubig, *Are Sixteen Heads Really Better than One?* (2019) | Zero-masking a head at test time is the ablation a tap performs, and the per-input "what this answer depends on" sentences are that same ablation run live; their gradient importance score is E5 |
| Jain and Wallace, *Attention is not Explanation* (2019) | Lines from the digits are labelled as where a head looks. Lines to the answer are not attention at all: they show the measured effect of removing that head |
| Wiegreffe and Pinter, *Attention is not not Explanation* (2019) | Attention is compared against a baseline rather than dismissed; hence the random baseline in E6 |
| DeYoung et al., *ERASER* (2020) | Comprehensiveness and sufficiency are the two E6 metrics |
| Makransky, Terkildsen, Mayer, *Adding immersive VR to a science lab simulation causes more presence but less learning* (2019) | One concept per page and short text. Immersion is spent on the one thing that needs space: the model |

## Security and privacy

- The manifest requests **no permissions**. There is no network code and no analytics.
- The weights file is checked for size, SHA-256 and non-finite values before use, and a file that fails
  is not loaded. The hash ships beside the file, so this catches corruption and mix-ups, not a
  deliberate attacker who can replace both.
- All input is validated in `core`: digits must be six values in 0..9, head indices must exist.
  Invalid actions leave the state unchanged.
- The PICO Maven repository is restricted to `com.pico.*` groups, so it cannot serve any other dependency.
- No secrets, keys or tokens exist in this project.

## Build and run

Requirements: Android Studio with the PICO Spatial Plugin, Android SDK Platform 35, the PICO Emulator.
See PICO's [setup guide](https://developer.picoxr.com/document/spatial-sdk/set-up-development-environment/).

```bash
./gradlew -PcoreOnly :core:test     # model core tests, JDK 17+, no Android SDK needed
./gradlew :app:assembleDebug        # APK at app/build/outputs/apk/debug/
```

Or open the folder in Android Studio, start a PICO Emulator from Device Manager, and Run `app`.

To retrain and re-evaluate from scratch (about four minutes of CPU for training, six for evals):

```bash
pip install -r requirements.txt
python model/train.py && python model/install_weights.py
python model/export_golden.py && python evals/run_evals.py
```

## Testing instructions for judges

1. Install the APK on the PICO Emulator and launch **Headroom**. Select the pointer tool in the emulator toolbar.
2. Follow the yellow strip: press **Shuffle**, then **See how it works**.
3. On the model page, tap head **4** in the Layer 1 row (blue). Wrong answers turn red and the strip reports how sure the model still is.
4. Press **Open the evidence**, then **Test 500 random inputs now**. The result should be close to the 5.9% measured offline.
5. Still on the evidence page, follow the strip's first challenge: tap the Layer 1 head 4 bar to put that head back, tap the Layer 2 head 3 bar to leave that head out, and press **Test 500** again (about 99.9%).
6. Second challenge: also leave Layer 2 head 1 out and press **Test 500** (about 89%). The strip then states the model's headroom.
7. Press **Back to the lab**, then **Step inside it in 3D**. Press and drag an orb away from its place: the head follows the pointer and moves to the shelf on the right when you let go. Drag the dark panel to turn the model. **Test 500**, **Shuffle**, **Restore** and **Back** work inside the volume.

## Status

| Verified | How |
| --- | --- |
| Model correctness and all eval numbers | `evals/run_evals.py`, run on the committed weights |
| Kotlin forward pass equals the reference | 34 JVM tests, including 400 reference decodes (300 with heads removed) and a check that the bundled weights are the ones the evals ran on |
| App source compiles against PICO Spatial SDK 6.3.4 | `tools/typecheck`, a JVM type-check with the Compose compiler |
| APK builds, installs and runs on PICO Emulator 6.3.0 | Built in Android Studio and exercised by hand: all three pages, head removal, the on-device spot check, the 3D volume, sound, and relaunch |

| Not verified | Why |
| --- | --- |
| A physical PICO headset | No hardware was available. The hackathon judges on the emulator |
| A release (minified) build | Only the debug APK is built and submitted |

## License

Apache License 2.0. See [LICENSE](LICENSE).
