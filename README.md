# Optimal Hypersurface Decision Trees

Open `ohsdt_v1/run_hodt.py` in Code Runner with the repository's `venv-torch` interpreter. The script uses CUDA and includes a small dataset by default. Edit the settings at the bottom of the file to change the number of splits, maximum depth, polynomial degree, early stopping, or batch sizes. To try a CSV, set `dataset_path` to a file with labels in the last column.

Import `HODT` and `Tree` with `from ohsdt_v1 import HODT, Tree`. Call `HODT` with ordered sample indices, a feature matrix, non-negative integer labels starting at zero, and the required number of splits. The solver returns `(tree, objective)`. A search with no feasible tree returns `(None, len(X))`. The insufficient-sample result is `(None, inf, inds)` when the number of candidate samples is at most the embedded dimension.

```text
ODT/OHSDT/
├── README.md
└── ohsdt_v1/
    ├── __init__.py          # 导出 HODT 和 Tree
    ├── run_hodt.py          # 编辑参数并运行调试示例
    ├── hodt.py              # 串联候选生成、剪枝、求解和树重建
    ├── auxfuncs/
    │   ├── features.py      # 多项式嵌入和分裂权重拟合
    │   ├── candidates.py    # 直接枚举、补集枚举和候选规则的样本归属
    │   ├── ancestry.py      # 祖先关系矩阵更新、配置扩展和剪枝
    │   └── tree.py          # 树重建、预测和深度统计
    └── sodt/
        ├── __init__.py
        ├── search.py        # 分批求解并选出目标值最小的树
        ├── expansion.py     # 定位规则插入位置、扩展部分树、去重
        └── scoring.py       # 计算叶节点归属、类别计数和误分类数
```




# 参数设置建议


## candidate_prefix

- K=1 可以优先尝试 d+2。
- K=2 在 d>200 时优先使用 d+1。
- K=3 在 d>45 时优先使用 d+1。
