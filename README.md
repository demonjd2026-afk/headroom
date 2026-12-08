# Headroom

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/demonjd2026-afk/headroom/actions/workflows/ci.yml/badge.svg)](https://github.com/demonjd2026-afk/headroom/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/PICO%20OS-6-4d7fff)
![Kotlin](https://img.shields.io/badge/Kotlin-2.0-7F52FF)
![Spatial SDK](https://img.shields.io/badge/PICO%20Spatial%20SDK-6.3.4-0B1020)

**Step inside a tiny transformer. Pinch out one of its attention heads. Watch it get the answer wrong.**

Headroom is a native PICO OS 6 spatial app. It runs a real two-layer transformer on the headset, with
no network, and puts the model in the room with you: the tokens it reads, its eight attention heads,
and beams of light for where each head is looking. Every number and every beam on screen is a value
the model computed for the digits you chose. Nothing is scripted or pre-recorded.

Entry for the [Build with AI: PICO Space Program](https://pico-space-program.devpost.com/) hackathon, Android track.

## What you do in it

1. **Console window.** Pick six digits. The model sorts them and shows how sure it was of each one.
2. **Model volume.** Open the model and walk around it. Tap an output slot and the beams show which
   input digits each head read to produce it.
3. **Break it.** Pinch a head orb. That head is removed from the model, the model runs again, and
   you see which outputs go wrong. Pinch again to put it back.
4. **Evidence window.** Read the measurements behind what you just saw, including how far the beams
   can be trusted.

## Architecture

![Architecture](docs/architecture.png)

| Module | What it is | How it is checked |
| --- | --- | --- |
| `model/` | PyTorch definition, training script, float64 NumPy reference | torch and NumPy agree to 1.6e-5 on logits |
| `evals/` | The eval script and its output, `results.json` | see below |
| `core/` | Pure-Kotlin forward pass, ablation, state reducer, layout maths. No Android imports | 12 JVM tests |
| `app/` | PICO Spatial SDK UI: one planar console, one volumetric model, one planar evidence sheet | type-checked against SDK 6.3.4 (see Status) |

## Evals

`python evals/run_evals.py` writes `evals/results.json`. The app ships that file and the Evidence
window reads it, so the numbers in the app cannot drift from the numbers here.

| # | Question | Result |
| --- | --- | --- |
| E1 | Does the model sort correctly? | **1,000,000 of 1,000,000** possible inputs, greedy decoding. Exhaustive, so there is no test split to argue about |
| E2 | Do the two reference implementations agree? | max logit difference 1.6e-5 (3.1e-5 with a head ablated) |
| E3 | Is removing a head an exact operation? | Residual stream equals embeddings + head outputs + MLP outputs to 1e-14 |
| E4 | What does each head do to accuracy when removed? | see table |
| E5 | Does gradient head importance predict ablation damage? | Spearman 0.74. Only eight heads, so this is weak evidence |
| E6 | Are attention beams a faithful account of the answer? | Partly. See below |

**E4. Sequences still sorted with one head removed** (100,000 inputs):

| | Head 1 | Head 2 | Head 3 | Head 4 |
| --- | --- | --- | --- | --- |
| Layer 1 | 30.7% | 67.5% | 41.5% | 5.9% |
| Layer 2 | 94.5% | 93.6% | 99.9% | 56.4% |

**E6. How far to trust the beams.** Hiding the one to three positions the heads attend to most lowers the
model's confidence in its answer by 0.64 on a 0 to 1 scale (average over k = 1, 2, 3); hiding the same
number of random positions lowers it by 0.28. Showing only the attended positions still costs 0.36
(random: 0.64). Attention is clearly better than
chance as an account of what mattered, and clearly not complete. The app says exactly that, and never
calls a beam the "reason" for an output.

## Research this is built on

| Paper | What it changed in the design |
| --- | --- |
| Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) | Heads write to the residual stream independently, so the model is built without attention biases and with per-head output matrices. Removing a head is then exact (E3) |
| Michel, Levy, Neubig, *Are Sixteen Heads Really Better than One?* (2019) | Zero-masking a head at test time is the ablation the pinch gesture performs; their gradient importance score is E5 |
| Jain and Wallace, *Attention is not Explanation* (2019) | Beams are labelled as where a head looks, not why the model answered |
| Wiegreffe and Pinter, *Attention is not not Explanation* (2019) | Attention is compared against a baseline rather than dismissed; hence the random baseline in E6 |
| DeYoung et al., *ERASER* (2020) | Comprehensiveness and sufficiency are the two E6 metrics |
| Makransky, Terkildsen, Mayer, *Adding immersive VR to a science lab simulation causes more presence but less learning* (2019) | One concept per window and short text. Immersion is spent on the one thing that needs space: the model |

## Security and privacy

- The manifest requests **no permissions**. There is no network code and no analytics.
- The weights file is checked for size, SHA-256 and non-finite values before use. A file that fails is
  not loaded and the app says so.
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

1. Install the APK on the PICO Emulator and launch **Headroom**.
2. In the console, press **Shuffle**. The answer row shows six green slots.
3. Press **Open the model**. Tap output slots in the console and watch the beams change.
4. Tap **Layer 1 head 4** (in the console, or pinch its orb in the volume). Most inputs now sort wrongly; wrong slots turn red.
5. Press **Restore all heads**, then **Open the evidence**.

## Status

| Verified | How |
| --- | --- |
| Model correctness and all eval numbers | `evals/run_evals.py`, run on the committed weights |
| Kotlin forward pass equals the reference | 12 JVM tests, including 400 ablated decodes |
| App source compiles against PICO Spatial SDK 6.3.4 | `tools/typecheck`, a JVM type-check with the Compose compiler |

| Not yet verified | Why |
| --- | --- |
| APK build, and everything at runtime on the PICO Emulator | Needs the Android SDK and the emulator. Scene scale, cylinder orientation and tap targets in the volume are the items to check first |

## License

Apache License 2.0. See [LICENSE](LICENSE).
