# APG-Sim2Real-MTDNet Experiments

`project` is the root directory for all experiment code, configs, data indexes, and outputs. The structure is intentionally split by responsibility so that later experiments can be added without mixing code paths.

## Directory Layout

```text
project/
  datasets/
    raw/
      loosen_real_npy/
      fracture_real_txt/
    processed/
      fracture_binary/
    unified/
      npy/
        loosen_real/
        fracture_real/
        fracture_sim/
  configs/
    exp01_loosen_baseline/
    exp02_fracture_external_validation/
  experiments/
    exp01_loosen_baseline/
    exp02_fracture_external_validation/
  scripts/
  src/apg_mtdnet/
  runs/
```

## Experiment Rules

1. Loosening detection is the main task. Use `loosen_real` and keep it as an independent 16-class task.
2. Fracture detection is an external validation task. Use `fracture_real` and `fracture_sim` separately.
3. COMSOL intact simulation should use a fixed baseline, not a parameter scan.
4. Real ADC data and COMSOL displacement data must not be naively concatenated without normalization or domain alignment.
5. Every experiment must have a complete config file containing paths, data split, preprocessing, resampling, model, training, and output parameters.

## Smoke Tests

From `F:\APG-Sim2Real-MTDNet`:

```powershell
python project\experiments\exp01_loosen_baseline\inspect_data.py --config project\configs\exp01_loosen_baseline\resnet1d_adaptive_debug.json
python project\experiments\exp01_loosen_baseline\train.py --config project\configs\exp01_loosen_baseline\resnet1d_adaptive_debug.json

python project\experiments\exp02_fracture_external_validation\inspect_data.py --config project\configs\exp02_fracture_external_validation\resnet1d_real_debug.json
python project\experiments\exp02_fracture_external_validation\train.py --config project\configs\exp02_fracture_external_validation\resnet1d_real_debug.json
```
