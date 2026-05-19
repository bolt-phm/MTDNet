# Fracture Binary Dataset Preparation

Script: `prepare_fracture_binary_dataset.py`

Purpose:

1. Convert real fracture TXT samples under `project/datasets/raw/fracture_real_txt/{No,Yes}` to `.npy`.
2. Convert COMSOL long CSV exports from `fangzhen/mph/*.csv` to windowed `.npy`.
3. Use a default window length of 7000 to match the real fracture TXT samples.

Label mapping:

```text
No / intact      -> 0
Yes / fracture   -> 1
```

Recommended simulation command:

```powershell
python F:\APG-Sim2Real-MTDNet\project\scripts\prepare_fracture_binary_dataset.py `
  --root F:\APG-Sim2Real-MTDNet `
  --sim `
  --window-len 7000 `
  --stride 7000 `
  --fracture-csv F:\APG-Sim2Real-MTDNet\fangzhen\mph\实验数据.csv `
  --intact-csv F:\APG-Sim2Real-MTDNet\fangzhen\mph\实验数据3.csv
```

Recommended real-data command:

```powershell
python F:\APG-Sim2Real-MTDNet\project\scripts\prepare_fracture_binary_dataset.py `
  --root F:\APG-Sim2Real-MTDNet `
  --real `
  --window-len 7000 `
  --stride 7000
```

Default output directory:

```text
F:\APG-Sim2Real-MTDNet\project\datasets\processed\fracture_binary\fracture_binary_w7000_s7000
```

Output files:

```text
real_data2_X.npy
real_data2_y.npy
real_data2_metadata.csv
real_data2_summary.json
sim_comsol_X.npy
sim_comsol_y.npy
sim_comsol_metadata.csv
sim_comsol_summary.json
```

Current generated result:

```text
real_data2:
  X.shape = (20000, 7000), dtype = float32
  y.shape = (20000,)
  labels: 0 intact = 10000, 1 fracture = 10000

sim_comsol:
  X.shape = (280, 7000), dtype = float32
  y.shape = (280,)
  labels: 0 intact = 140, 1 fracture = 140
```

Important: future COMSOL intact simulation should use a fixed baseline instead of parameter scanning. If class balancing is needed, use windows from the same fixed intact baseline record rather than changing intact simulation parameters.
