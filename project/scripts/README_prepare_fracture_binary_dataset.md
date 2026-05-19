# 断裂二分类数据转换脚本

脚本：`prepare_fracture_binary_dataset.py`

用途：

1. 将真实数据 `project/data2/No`、`project/data2/Yes` 从 TXT 转为 `.npy`。
2. 将 COMSOL 长时 CSV 按窗口切成样本，并保存为 `.npy`。
3. 默认窗口长度为 7000，和真实 TXT 每条样本长度一致。

标签映射：

```text
No / intact      -> 0
Yes / fracture   -> 1
```

推荐先生成仿真数据：

```powershell
python F:\APG-Sim2Real-MTDNet\project\scripts\prepare_fracture_binary_dataset.py `
  --root F:\APG-Sim2Real-MTDNet `
  --sim `
  --window-len 7000 `
  --stride 7000 `
  --fracture-csv F:\APG-Sim2Real-MTDNet\fangzhen\mph\实验数据.csv `
  --intact-csv F:\APG-Sim2Real-MTDNet\fangzhen\mph\实验数据3.csv
```

生成真实数据：

```powershell
python F:\APG-Sim2Real-MTDNet\project\scripts\prepare_fracture_binary_dataset.py `
  --root F:\APG-Sim2Real-MTDNet `
  --real `
  --window-len 7000 `
  --stride 7000
```

输出目录默认：

```text
F:\APG-Sim2Real-MTDNet\project\prepared_data\fracture_binary_w7000_s7000
```

输出文件：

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

当前已生成结果：

```text
输出目录：F:\APG-Sim2Real-MTDNet\project\prepared_data\fracture_binary_w7000_s7000

真实数据 real_data2:
X.shape = (20000, 7000), dtype = float32
y.shape = (20000,)
标签数量：0 未断裂 = 10000，1 断裂 = 10000

COMSOL 仿真数据 sim_comsol:
X.shape = (280, 7000), dtype = float32
y.shape = (280,)
标签数量：0 未断裂 = 140，1 断裂 = 140
```

注意：未断裂 COMSOL 参数扫描中 10 组参数值完全相同，脚本已经按时间回到 0 的位置重新切组，因此不会把 10 组长时记录误连成 1 组。

Python 读取示例：

```python
import numpy as np
X = np.load(r"F:\APG-Sim2Real-MTDNet\project\prepared_data\fracture_binary_w7000_s7000\sim_comsol_X.npy", mmap_mode="r")
y = np.load(r"F:\APG-Sim2Real-MTDNet\project\prepared_data\fracture_binary_w7000_s7000\sim_comsol_y.npy", mmap_mode="r")
print(X.shape, y.shape)
```
