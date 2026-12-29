# torch-ash：Agent 指引（ASH 引擎 + Sparse-Dense 体素）

本仓库提供无碰撞、可扩展、GPU 优先的空间哈希引擎（"ASH"）以及稀疏-稠密体素网格表示，用于高速场景重建（SDF/TSDF fusion、可微查询、ray sampling、marching cubes）。

本文档帮助 coding agent 快速定位代码修改位置、明确需守住的不变量，并说明如何运行和调试 demo。

## 仓库地图（高信号）

- `ash/`：Python API 层（引擎包装、稀疏-稠密网格、autograd）。
- `ash/src/`：CUDA/C++ 扩展源码（`__ash`），通过 pybind 暴露。
- `ext/stdgpu/`：安装时由 CMake 构建的外部依赖。
- `demo/`：重建脚本（fusion + SDF 细化 / 渲染）。
- `unittests/`：正确性测试 + autograd gradcheck（重 GPU）。

## 心智模型（数据流）

ASH 是从整数坐标到索引的**无碰撞**哈希表。

1. **分配稀疏块**（网格坐标，`int32`）到 `ASHEngine`。
2. **查询**整数网格键：`indices, masks = engine.find(keys)`。
3. **用 `indices` 索引外部张量**（如体素 embeddings）。
4. **始终检查 `masks`**：与允许碰撞的哈希不同，查询可能失败。

对于 `SparseDenseGrid` 风格体素网格：

- 空间划分为**稀疏网格**（blocks）以及每个网格内的**稠密单元**（dense cells）。
- 查询点 `x`（float）分解为：
  - `x_sparse = floor(x / grid_dim)`（稀疏网格坐标，整数）
  - `x_dense = x - x_sparse * grid_dim`（块内稠密坐标）
  - `cell_index = linearize(floor(x_dense))` 与 `offset = frac(x_dense)`
- 插值使用预计算的邻居 LUT（稠密单元邻居 + 稀疏网格邻居）。

## 坐标与 dtype 约定（切勿破坏）

- **世界坐标**：float（`UnBoundedSparseDenseGrid` 为米制，`BoundedSparseDenseGrid` 为归一化坐标）。
- **单元空间坐标**：float（以单个稠密单元为单位）。
- **哈希键**：`torch.int32`（关键）。
- **索引**：`torch.int64`（`long`）。
- **Mask**：`torch.bool`。

若传入非 `int32` 键，代码会强转但可能告警并导致精度损失。

## 核心模块与职责

### ASH 引擎与包装器

- `ash/core.py`
  - `ASHEngine`：从 `int32` 坐标 → `long` 索引的无碰撞哈希表。
  - `state_dict()` / load hook：序列化活跃 keys/indices 以便重建哈希表。
  - 查询可能失败，因此 `find()` 返回 masks。
- `ash/hashmap.py`
  - `HashSet`：基于 `ASHEngine` 实现集合成员查询（去重/unique）。
  - `HashMap`：基于 `ASHEngine` + 内部 value buffer 存储 key→value(s)。
- `ash/embedding.py`
  - `HashEmbedding`：`ASHEngine` + `nn.Parameter` embedding 表（静态容量）。

### 稀疏-稠密体素网格（场景表示）

- `ash/grid.py`
  - `SparseDenseGrid`：稀疏块 + 稠密单元 + `embeddings` 张量。
  - `UnBoundedSparseDenseGrid`：米制 `cell_size`；世界↔单元变换为 `x/cell_size` 与 `x*cell_size`。
  - `BoundedSparseDenseGrid`：固定 bbox 归一化；`grids_in_bound()` 裁剪稀疏坐标。
  - 核心方法：
    - `spatial_init_()`：在输入点周围分配稀疏块（含 dilation）。
    - `query()` / `forward()`：将点映射为 `(grid_indices, cell_indices, offsets, masks)` 并执行插值。
    - `construct_grid_neighbor_lut_()`：拓扑变化（erase/prune）后**必须**刷新。
    - `ray_find_near_far()`、`ray_sample()`：光线遍历辅助（兼容 nerfacc）。
    - `marching_cubes()`：基于 SDF/TSDF + 权重阈值提取表面。

- `ash/grid_query.py`
  - `SparseDenseGridQuery`：调用 CUDA kernel 执行插值的 autograd 函数。
  - 支持二阶反向传播（对 eikonal 类损失很关键）。

### CUDA/C++ 扩展 API 面（Python 调用入口）

- `ash/src/pybind.cpp` 暴露：
  - `ASHEngine` 的 `HashMap` 后端
  - `query_forward`、`query_backward_forward`、`query_backward_backward`
  - `ray_find_near_far`、`ray_sample`
  - `marching_cubes`、`isosurface_extraction`
  - `convolution_forward`

若 `__ash` 加载失败，查看 `ash/common.py`（`_get_c_extension()`）。

## 硬性不变量 / 约束

- `SparseDenseGrid` 当前**仅支持 3D**（`in_dim == 3`）。
- `SparseDenseGrid` 在 Python 端强制限制 **`embedding_dim <= 16`**。
  - CUDA 端使用定长向量化（`ash/src/grid.cu` 中的 `MiniVec<..., 16>`）。
  - 扩到超过 16 需同步修改 Python 断言与 CUDA kernel。

## Demos：关键假设（非常重要）

### 当前 demo 的通道排布

`demo/rgbd_fusion.py` 和 `demo/train_scene_recon_dev.py` 通常都假定 `embedding_dim = 5`：

- 通道 `0`：SDF/TSDF 值
- 通道 `1:4`：RGB
- 通道 `4`：fusion weight / 占据置信度

新增特征通道（如语义、albedo、density 参数）时，须同步更新所有切片这些通道的位置。

### Fusion 初始化（TSDF/SDF 风格）

- `demo/rgbd_fusion.py`
  - `TSDFFusion.fuse_frame()`：
    - 深度反投影 → 点云
    - `grid.spatial_init_()` 分配稀疏块
    - 投影回 RGBD 计算每单元观测
    - 通过加权平均融进 `grid.embeddings`
  - 剪枝：
    - `prune_by_weight_()` 移除平均权重过低的稀疏块
    - 通过提取 mesh 并保留邻近表面的块进行连通域剪枝

### 可微细化（体渲染）

- `demo/train_scene_recon_dev.py`
  - 使用 `UnBoundedSparseDenseGrid` + `nerfacc`：
    - `grid.ray_find_near_far()` 与 `grid.ray_sample()` 获取采样点
    - `grid(x, interpolation="linear")` 可微查询 embedding
    - SDF→density 转换（`SDFToDensity`）并渲染 RGB/depth/normals
    - 损失包含 RGB、depth、normal consistency 与 eikonal（ray + uniform 采样）

## 构建 / 安装（扩展 + stdgpu）

本项目会编译 CUDA 扩展，并在安装期间通过 CMake 构建 `ext/stdgpu`。

- 推荐（editable 安装）：
  - `pip install -e . --verbose`

注意：

- `setup.py` 会运行 CMake 在本地构建安装 `ext/stdgpu`，随后编译 CUDA 扩展。
- 若 CUDA toolkit < 11，可能需要设置 `CUB_HOME`（见 `setup.py` 警告）。
- 仓库含 `pyproject.toml` 与 `uv.lock`；若使用 `uv`，注意与当前环境保持一致。

## 运行方式（常用入口）

- Fusion（传感器深度，无界米制）：
  - `python demo/rgbd_fusion.py --path /path/to/dataset --voxel_size 0.015 --depth_type sensor`

- 细化 / 训练调试：
  - `python demo/train_scene_recon_dev.py --path /path/to/dataset --voxel_size 0.015 --depth_type learned`

数据集目录约定（见 `demo/data_provider.py`）：

- `image/`（RGB 图像）
- `depth/`（传感器深度图）或 `omni_depth/`（学习深度数组）
- `poses.txt`、`intrinsic.txt`
- 可选法线图（当前代码查找 `normal/` 或修改后的路径）

## 测试与调试

GPU 测试位于 `unittests/`，包含自定义 autograd 算子的 gradcheck。

- 常用 pytest 入口：
  - `pytest -q unittests/test_engine.py`
  - `pytest -q unittests/test_sparsedense_grid.py`

常见故障模式：

- 扩展未加载（缺少 `__ash`）：检查安装/构建是否成功；查看 `ash/common.py`。
- Mask 误用：把缺失键当有效值会污染训练信号。
- LUT 过期：执行 `engine.erase()`/prune 后，在插值/marching cubes 前必须调用 `construct_grid_neighbor_lut_()`。
- 未计算 BBox（无界网格）：ray 算子依赖 `get_bbox()`，确保网格已初始化并算出 bbox。
- 容量溢出：插入的唯一稀疏块数量超过 `num_embeddings` 会导致未定义行为。

## 稀疏体素 SDF 研究的安全扩展点

- **新增每体素特征**：
  - 增大 `embedding_dim`（不改 CUDA 时 ≤16）。
  - 统一定义单一文档化的通道 schema，并同步更新：
    - fusion 脚本（`demo/rgbd_fusion.py`）
    - 训练/渲染脚本（`demo/train_scene_recon_dev.py`）
    - 所有 marching cubes 输入（SDF + weight 通道索引）。

- **修改插值行为**：
  - Python 端：`SparseDenseGrid.forward()` 选择 `"nearest" | "linear" | "smooth_step"`。
  - CUDA 端：在 `ash/src/grid.cu` 实现或修改插值，并保持 autograd 一致。

- **修改分配策略**：
  - 修改 `SparseDenseGrid.spatial_init_()`（dilation 策略、边界检查、去重逻辑）。
  - 保持 key dtype 不变，并确保新分配遵守 `BoundedSparseDenseGrid.grids_in_bound()`。

- **光线遍历 / 采样改动**：
  - 修改 `ash/src/sampler.cu` 以及 `ash/grid.py` 中的接口（`ray_*` 方法）。

## 集成说明（如 VoxelGS_dev）

推荐集成边界：

- 将 `UnBoundedSparseDenseGrid` 视为可学习的稀疏体素场（参数 + 查询 API）。
- 相机模型、数据集解析与渲染编排留在宿主仓库。

为保持接口稳定：

- 对外暴露单一流水线函数：
  - `query_world(points_world) -> (features, mask)`，其中 `features` 含 SDF（+ 可选额外特征）。
- 将通道排布集中放在一处（常量或小型 dataclass），避免“魔法索引”散落各文件。
