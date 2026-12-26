# ConOps (Consensus Operations)

[English](README.md) | [简体中文](README.zh-CN.md)

**ConOps** 是一个 Python 软件包，为分布式一致性与优化算法提供图结构抽象，以及同步的邻居间通信原语。

它提供两种通信实现：

- **`Network`** — 基于 Rust 和 TCP 的实现，支持邻居发现、动态拓扑切换、自动分配交换 ID、快速失败（fail-fast）通信机制及优雅关闭。
- **`LiteNetwork`** — 原有的 Python/ZeroMQ 实现，用于轻量级实验、兼容旧代码及复现早期研究结果。

两种实现都提供相近的接口，可用于交换 NumPy 数组和执行常见的一致性操作。

## 安装

### 预编译 Wheels

预编译的 wheel 文件可以从 [GitHub Releases](https://github.com/rui-huang-opt/conops/releases) 获取。

下载兼容的 wheel 文件后，运行：

```bash
pip install ./conops-*.whl
```

安装预编译 wheel 不需要 Rust 工具链。目前提供 Linux x86-64 平台上 Python 3.10、3.11 和 3.12 对应的 wheel。

### 从源代码安装

直接从 GitHub 安装：

```bash
pip install git+https://github.com/rui-huang-opt/conops.git
```

或者克隆仓库，以可编辑模式安装，方便开发：

```bash
git clone https://github.com/rui-huang-opt/conops.git
cd conops
pip install -e .
```

从源代码安装时需要编译 Rust 扩展，构建后端可能会自动安装所需的 Rust 工具链。对于本地开发，在已安装 Rust 和 Maturin 的环境中，可以使用 `maturin develop --release` 构建优化版本。

## 图拓扑

无向通信图表示为

$$
\mathcal{G} = (\mathcal{V}, \mathcal{E}),
$$

其中，$\mathcal{V}$ 是节点集合，$\mathcal{E}$ 是无序边的集合。

例如，可以使用 `Graph` 构建一个包含五个节点的环形图：

```python
from conops import Graph

nodes = ["1", "2", "3", "4", "5"]
edges = [("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"), ("5", "1")]

graph = Graph(nodes, edges)

# 每个节点只需要知道自己的邻居及相应的边权重。
print(graph["1"])
```

![环形拓扑](docs/images/ring_topology.png)

## 快速开始

对于连通的无向图，一个标准的 Laplacian 一致性迭代为

$$
x(k+1) = x(k) - \alpha Lx(k),
$$

其中 $L$ 为图 Laplacian 矩阵，$\alpha>0$ 为合适的步长。在通常的步长条件下，节点状态收敛到初始状态的平均值。

每个节点独立运行，仅与其邻居通信，不需要中心通信服务器。

对于**每个**节点，在独立进程或机器上运行以下代码，并按节点修改 `node_id` 及对应的 `neighbors` 字典：

```python
import numpy as np

from conops import Network

node_id = "1"
neighbors = {"2": 0.45, "5": 0.45}

network = Network(node_id=node_id, neighbors=neighbors)

rng = np.random.default_rng(int(node_id))
x = rng.uniform(-100.0, 100.0, 3)
alpha = 0.45

print(f"Node {node_id} initial state: {x}")

try:
    network.start()
    network.wait_connected()

    for k in range(50):
        x = x - alpha * network.laplacian(x)

finally:
    network.close()

print(f"Node {node_id} final state: {x}")
```

如需在独立进程中启动全部节点，可以参考 `examples` 目录中的完整示例。

![Laplacian 一致性](docs/images/consensus.png)

## 网络配置

每个节点需要知道自己的 `node_id`，以及一个将邻居 ID 映射到边权重的字典。

基于 Rust 的 `Network` 支持自动发现和手动端点配置两种连接模式。

### 自动发现

默认情况下，UDP Scouting 通过组播 SCOUT 消息和单播 HELLO 响应发现邻居，两种消息均携带 TCP 监听端口信息。

```python
network = Network(node_id="1", neighbors={"2": 0.45, "5": 0.45})
```

可选参数 `group_id` 用于隔离不同的发现组。参与同一网络的节点应使用相同的组 ID。

### 手动配置

当组播发现不可用时，可以通过 `peer_endpoints` 显式提供 TCP 端点：

```python
peer_endpoints = {
    "1": "tcp://node-1:5001",
    "2": "tcp://node-2:5002",
    "5": "tcp://node-5:5005",
}

network = Network(
    node_id="1",
    neighbors={"2": 0.45, "5": 0.45},
    peer_endpoints=peer_endpoints,
)
```

该字典必须且只能包含当前节点及其所有已配置邻居的端点。示例中的主机名必须能够解析到可访问的机器或容器。

### 指定网络接口

如果机器有多个网络接口，可以通过 `interface` 指定用于 UDP 自动发现和 TCP 通信的网络接口：

```python
network = Network(
    node_id="1",
    neighbors={"2": 0.45, "5": 0.45},
    interface="wlan1",
)
```

指定的网络接口必须恰好具有一个 IPv4 地址。该参数同时适用于自动发现和手动配置 TCP 连接的模式。

为了保持跨平台兼容性，网络接口选择通过使用指定接口的 IPv4 地址实现，而不是直接绑定物理网卡。实际通信路径仍取决于操作系统的路由配置。

如果不指定 `interface`，则按照操作系统的默认机制选择网络接口。

## 通信语义

以下章节介绍基于 Rust 的 `Network` 的通信行为。

### 交换顺序

`Network` 提供以下通信操作：

- `exchange()` — 与所有邻居交换相同的状态。
- `exchange_with_local()` — 与所有邻居交换相同的状态，并返回本地重构的状态。
- `neighborwise_exchange()` — 与各个邻居交换不同的状态。
- `laplacian()` — 计算局部图 Laplacian 运算。
- `weighted_mix()` — 计算本地状态与邻居状态的加权组合。

交换 ID 由系统自动分配，无需也不支持显式传入 `key`。

在每个拓扑 epoch 内，交换 ID 从零开始，每次完成数据交换后递增。参与通信的邻居必须使用相同的 epoch，并按照相同的逻辑顺序执行相互兼容的交换操作。

### 本地状态重构

`exchange_with_local()` 返回本地重构的状态 `local` 和邻居状态字典 `received`。字典格式与 `exchange()` 的返回值相同。

```python
local, received = network.exchange_with_local(x, timeout=30)
```

ConOps 在本地直接解码发给邻居的那份载荷，得到 `local`。即使编码过程包含随机性，压缩通信和误差反馈算法也能复用同一次编码的结果，无需重新编码或额外通信。

### 动态拓扑

在每个 epoch 内，邻居集合保持固定，但可以在两次交换之间通过 `reconfigure()` 更新拓扑。例如，在节点 1 运行期间，将邻居 5 替换为邻居 3：

```python
network.reconfigure(
    neighbors={"2": 0.45, "3": 0.45},
    epoch=1,
    timeout=30,
)
```

初始 epoch 默认为 `0`，也可以在构造 `Network` 时指定。当前 epoch 可通过 `network.epoch` 获取。每次切换拓扑时，必须显式指定一个大于当前值的 epoch。

在拓扑切换过程中：

- 保留共同邻居的 TCP 连接。
- 优雅关闭被移除邻居的连接。
- 建立与新增邻居的连接。
- 更新邻居字典（包括边权重），并将交换 ID 重置为零。
- 本地 TCP 监听端口和邻居发现模式保持不变。

自动发现模式下，无需提供 `peer_endpoints`。手动配置模式下，必须提供更新后的端点字典，其中仅包含当前节点及其新的邻居。本地监听端口以及保留邻居的地址必须保持不变。

拓扑切换要求当前网络正常运行、所有旧邻居已经连接，且没有正在进行的数据交换。应用程序必须在共同的逻辑交换边界协调继续参与通信的节点，并使用相同的目标 epoch。退出的节点可以优雅关闭，新加入的节点可以使用新的 epoch 构造网络。

`reconfigure()` 在当前节点的所有新邻居连接后返回，而不是全局同步屏障。不要在同一网络上并发执行拓扑切换与其他网络操作。如果应用程序需要确认所有节点均已就绪后再继续计算，应由应用程序另行协调。

可选参数 `timeout` 覆盖整个拓扑切换过程，包括旧拓扑的握手和新连接的建立。默认值为 `None`，表示无限等待。如果拓扑切换在提交后失败，当前会话将失效，需要关闭网络并协调恢复后才能继续通信。

有关实现细节，请参考[架构文档](docs/architecture.md)。

### 故障处理

在拓扑配置阶段，连接建立失败后会自动重试。连接建立后，通信采用快速失败（fail-fast）机制。

已建立连接发生故障、协议错误或已提交的交换失败，都会使当前会话失效。通信后端不提供透明重连或消息重放机制。

提交交换之前发生的本地输入验证错误不会消耗交换 ID，也不会使会话失效。

上述通信操作均支持可选的 `timeout` 参数：

```python
received = network.exchange(x, timeout=30)
```

默认情况下，`timeout=None` 允许交换操作无限等待。由于某些网络故障可能不会立即导致 TCP 连接断开，如果需要限制等待时间，建议显式指定超时时间。

会话失效后，应用程序需要协调所有参与节点建立新的通信会话。

### 数据复制行为

上述通信操作均支持可选的 `copy` 参数。

默认的 `copy=True` 会为待发送载荷创建一份独立的快照，用于数据传输。

设置 `copy=False` 可以避免这次额外的载荷复制，并可能减少内存开销：

```python
network.exchange(x, copy=False)
network.laplacian(x, copy=False)
```

当 `copy=False` 时，只要通信后端仍可能使用底层载荷，其数据就必须保持不变。交换完成或超时均不能保证外发缓冲区已不再被使用。

非原地更新通常与这一要求兼容：

```python
x = x - alpha * grad
```

原地更新、通过共享视图修改数据，以及自定义 Transform 重用缓冲区，都可能是不安全的。

```python
# copy=False 时可能不安全
x -= alpha * grad
```

无法保证载荷保持不变时，建议使用默认的 `copy=True`。减少数据复制不一定能够提升整体通信性能。

### 优雅关闭

默认情况下，`close()` 会在此前排队的 DATA 消息发送完成后，与所有邻居交换 FINISH 消息，实现优雅关闭。

```python
network.close(timeout=5.0)
```

正常关闭要求相邻节点完成相同次数的数据交换，并参与 FINISH 握手。各节点无需同时调用 `close()`，也不需要额外的同步屏障（barrier）。

尚未启动、已经关闭、已检测到会话失效或尚未完成初始化的网络会跳过 FINISH 握手，直接释放资源。

如果优雅关闭失败或超时，将抛出异常，但通信后端仍然会关闭。

如果需要立即停止而不执行 FINISH 握手，可以使用：

```python
network.close(timeout=0)
```

该方式可用于主动中止当前会话，或在应用程序发生异常后清理通信资源。

## LiteNetwork

`LiteNetwork` 是 ConOps 原有的 Python/ZeroMQ 实现，之前以 `Network` 的名称提供。

它使用 Pyre 进行邻居发现，并使用 ZeroMQ ROUTER/DEALER 套接字直接通信。也可以显式提供 `peer_endpoints`，跳过 Pyre 发现。

与基于 Rust 的 `Network` 不同，`LiteNetwork` 在构造时完成初始化：

```python
from conops import LiteNetwork

network = LiteNetwork(node_id=node_id, neighbors=neighbors)

try:
    for k in range(50):
        x = x - alpha * network.laplacian(x)

finally:
    network.close()
```

`LiteNetwork` 不提供动态拓扑切换、交换 ID 跟踪、应用层 ACK、消息重放或 FINISH 握手机制。

外发数据使用 `copy=False`。ZeroMQ 仍可能在交换函数返回后访问底层缓冲区，因此原地修改或缓冲区重用可能是不安全的。

对于新应用，推荐使用基于 Rust 的 `Network`。`LiteNetwork` 则继续用于轻量级实验和早期研究结果复现。
