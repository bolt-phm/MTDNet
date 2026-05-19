# First Test Experiment Code

This directory contains the first clean experiment scaffold for the APG-Sim2Real-MTDNet graduation project.

The current priority is bolt-loosening detection. Fracture data is kept as an external validation task and must not be mixed with the 16-class loosening label space.

## Layout

```text
project/
  configs/first_test/
    loosen_resnet1d_debug.json
    fracture_resnet1d_debug.json
  experiments/first_test/
    inspect_data.py
    train.py
  src/apg_mtdnet/
    data/
    models/
    training/
    transforms/
    utils/
```

## First Smoke Test

From `F:\APG-Sim2Real-MTDNet`:

```powershell
python project\experiments\first_test\inspect_data.py --config project\configs\first_test\loosen_resnet1d_debug.json
python project\experiments\first_test\train.py --config project\configs\first_test\loosen_resnet1d_debug.json
```

The debug config intentionally uses a small number of windows per run so that the data pipeline, model, loss, metrics, and checkpoint writing can be tested quickly.

## Experiment Rules

1. Loosening detection is the main task. Use `真实松脱` and keep the 16-class label space independent.
2. Fracture detection is an external validation task. Use `真实断裂` or `仿真断裂` separately.
3. COMSOL intact simulation should use a fixed baseline, not a parameter scan.
4. Real ADC data and COMSOL displacement data must not be naively concatenated without normalization or domain alignment.
