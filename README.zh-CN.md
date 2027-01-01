# ConOps (Consensus Operations)

[English](README.md) | [简体中文](README.zh-CN.md)

**ConOps** 让 Python 进程沿图的边与邻居同步交换 NumPy 数组。每个节点独立运行，可以在单机或多台机器上执行一致性与分布式优化算法，无需中心服务器。

新项目使用 `conops.Network`。它通过 Rust 和 TCP 交换数据，支持自动发现邻居、按次指定数据变换和动态切换拓扑。复现早期 Python/ZeroMQ 实验时，请使用 [`conops.legacy`](docs/network.md#legacy-api)。

## 安装

ConOps 要求 Python 3.10 或更高版本。从 [GitHub Releases](https://github.com/rui-huang-opt/conops/releases) 下载与平台和 Python 版本匹配的 wheel。安装 wheel 无需 Rust 工具链。

```bash
pip install ./conops-*.whl
```

也可以直接从 GitHub 安装，此时会从源码构建 Rust 扩展。

```bash
pip install git+https://github.com/rui-huang-opt/conops.git
```

本地开发时，在克隆的仓库根目录运行 `pip install -e .`。已安装 Rust 和 Maturin 时，可用 `maturin develop --release` 构建优化版本。

### 可选依赖

从 ConOps 0.10.1 起，默认安装包含 `conops.legacy` 源码，但不再自动安装 `pyzmq` 和 `zeromq-pyre`。使用旧版 Python/ZeroMQ 后端或运行对比两个后端的基准测试时，请安装 `legacy` 可选依赖。

在仓库根目录执行以下命令。

```bash
pip install -e ".[legacy]"
```

如需同时安装两个后端、示例和测试所需的依赖，可直接执行以下命令。

```bash
pip install -e ".[legacy,examples,test]"
```

通过 wheel 或 GitHub 安装旧版依赖的方式见[旧版接口指南](docs/network.md#legacy-api)。

## 图拓扑

`Graph` 描述无权、无向的通信拓扑。在下面的五节点环形图中，`graph["1"]` 返回邻居 ID 元组 `("2", "5")`。应用程序可以独立调整[聚合权重](docs/network.md#weighted-aggregation)，无需重建连接。

![环形拓扑](docs/images/ring_topology.png)

## 快速开始

对于连通的无向图，一个标准的 Laplacian 一致性迭代为

$$
x(k+1) = x(k) - \alpha Lx(k),
$$

这里的 $L$ 是无权图的 Laplacian 矩阵。在这个环形图上取 $\alpha=0.45$，各节点的状态会收敛到初始状态的平均值。

将下面的代码保存为 `ring.py`。每个进程根据自己的节点 ID 选择邻居。

```python
import sys

import numpy as np

from conops import Graph, Network

nodes = ["1", "2", "3", "4", "5"]
edges = [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("5", "1")]
graph = Graph(nodes, edges)

node_id = sys.argv[1]
network = Network(node_id, graph[node_id], group_id="ring-demo")
rng = np.random.default_rng(int(node_id))
x = rng.uniform(-100.0, 100.0, 3)

try:
    network.start()
    network.wait_connected()
    for k in range(50):
        x = x - 0.45 * network.laplacian(x)
finally:
    network.close()

print(f"Node {node_id}: {x}")
```

在同一目录下用 Bash 启动五个节点。

```bash
for id in 1 2 3 4 5; do
    python ring.py "$id" &
done
wait
```

五个进程打印的向量应几乎相同。默认通过 UDP 组播发现邻居。若环境不支持组播，可配置[静态 TCP 端点](docs/network.md#static-endpoints)。

默认情况下，`wait_connected()`、数据交换和 `reconfigure()` 都可能无限等待。如需限制等待时间，请参阅[超时与故障处理](docs/network.md#timeouts-and-failures)。

![Laplacian 一致性](docs/images/consensus.png)

## 通信操作

每次调用执行一轮交换。相邻节点需要按照相同的逻辑顺序交换格式兼容的数据。

| 方法 | 返回结果 |
|---|---|
| `exchange(x)` | 以邻居 ID 为键的状态字典 |
| `exchange_with_local(x)` | 本地重构状态和邻居状态字典 |
| `neighborwise_exchange(state_map)` | 向每个邻居发送不同数组后收到的邻居状态字典 |
| `laplacian(x)` | 图 Laplacian 作用于各节点状态后在本节点的取值 |

## 数据变换

以上方法均可通过 `transform` 单独指定本次变换。在连接建立后执行以下两次交换，第一次使用量化，第二次自动沿用网络的默认变换。

```python
from conops.transform import UniformQuantize

q8 = UniformQuantize(bits=8)
local, received = network.exchange_with_local(x, transform=q8)
received = network.exchange(x)
```

使用 `UniformQuantize(bits=4)` 可将两个量化值打包到一个字节中。`SignQuantize()` 每个元素只传输一位符号。实际载荷大小见[量化指南](docs/transforms.md#choosing-a-quantizer)。

## 动态拓扑

要在完成十轮交换后将环形图切换为链式图，在循环内的 Laplacian 更新前加入以下代码。所有节点要在同一交换边界切换，并指定相同且递增的 epoch。

```python
if k == 10:
    chain = Graph(nodes, edges[:-1])
    network.reconfigure(chain[node_id], epoch=1)
```

## 旧项目迁移

复现早期 Python/ZeroMQ 实验时，安装 `legacy` 可选依赖后即可导入带权图、旧版网络和仍接受 `dtype` 参数的量化器。

```python
from conops.legacy import Graph, Network, UniformQuantize
```

继续使用 Rust 后端时，请传入邻居 ID，并在应用层处理加权聚合。详见[迁移说明](docs/network.md#migration)。

## 更多文档

- [网络使用指南](docs/network.md)介绍连接配置、交换顺序、拓扑切换、故障处理和缓冲区管理。
- [数据变换指南](docs/transforms.md)介绍量化、稀疏化、噪声和自定义变换。
- [架构文档](docs/architecture.md)介绍 Rust 后端和通信协议。
- [示例目录](examples/)提供完整程序。
