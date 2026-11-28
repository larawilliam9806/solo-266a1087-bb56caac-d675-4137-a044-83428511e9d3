# 共享推理主机（多条分拣线共用）

多条分拣线共用一台推理主机，各自使用自己的分类模型。本服务是一个 **单进程** FastAPI + NumPy 推理 API：客户端提交模型名和图像特征，服务用随附的本地权重（`.npz`）返回类别。

## 运行

### Docker Compose（推荐）

```bash
docker compose up --build
```

镜像构建时会用 `scripts/generate_weights.py` 生成三条演示分拣线的权重（`line_alpha` / `line_beta` / `line_gamma`），服务监听 `8000` 端口。挂载自己的权重目录即可替换：

```yaml
volumes:
  - ./weights:/data/weights:ro
```

### 本地开发

```bash
pip install -r requirements.txt
python -I scripts/generate_weights.py        # 生成 ./weights
MODEL_DIR=./weights uvicorn app.main:app --port 8000
```

## 配置（环境变量）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MODEL_DIR` | 容器内 `/data/weights`，本地 `./weights` | 权重文件目录（`<模型名>.npz`） |
| `MEMORY_LIMIT_BYTES` | `67108864`（镜像）/ `268435456`（代码默认） | 驻留 + 加载中模型的权重字节总限额 |

> 内存账本在单进程内维护，请勿用 `--workers >1` 扩容（每个进程会有各自独立的限额）。

## API

### `POST /infer`

```json
{"model": "line_alpha", "features": [0.12, -0.03, ...]}
```

响应：

```json
{"model": "line_alpha", "class_index": 4, "label": "paper", "scores": [...]}
```

错误码：

| 状态码 | 含义 |
|---|---|
| 400 | 特征维度与模型输入维度不符 |
| 404 | 未知模型名（无对应权重文件） |
| 500 | 权重加载失败（等待该模型的所有请求都会收到此错误） |
| 503 | 内存放不下且无可卸载的闲置模型（"忙"，带 `Retry-After: 1`） |

### 其他端点

- `GET /healthz` — 健康检查
- `GET /models` — 磁盘上的模型及其状态（`resident` / `loading` / `absent`）与字节数
- `GET /stats` — 限额、已用、预留（加载中）字节数与各模型在途请求数（含加载完成后等待挂载的请求预占的槽位）

## 内存与并发语义

- **统一记账**：驻留模型和加载中的模型都按权重文件的完整字节数计入 `MEMORY_LIMIT_BYTES`（`used + reserved ≤ limit`）。
- **只卸载闲置模型**：空间不足时按 LRU 顺序卸载没有在途请求（`inflight == 0`）的驻留模型；腾出的空间仍不够时直接返回 503"忙"，绝不抢占正在推理或仍有请求等候的模型。
- **共享加载**：同一模型尚未驻留时，并发请求共享同一次加载（一个 asyncio Task）；加载在线程中执行，其他驻留模型的推理照常进行，互不阻塞。
- **加载→推理无缝交接**：加载成功的瞬间，每个等待者的在途槽位会一次性预占到新驻留条目上（条目诞生即"忙"）。因此等待者挂载到条目之前不存在 `inflight == 0` 的窗口——刚冷加载完、仍有请求在等的权重不会被另一条线的请求淘汰，等待者必定用本次载入的权重完成推理。
- **忙时拒绝而非抢占**：某份权重仍有请求在等或在用时，若新请求必须淘汰它才能腾出足够空间，新请求直接收到 503（带 `Retry-After: 1`），等待者与在途推理不受影响。
- **取消只撤销自身**：等待中的请求被取消时，仅它自己退出并释放其预占槽位；共享加载与其余等待者继续执行。待等候与执行中的请求全部结束后，该权重回到闲置状态，重新按原 LRU 规则参与淘汰。
- **失败传播与重试**：共享加载失败时，同一批等待者全部收到加载错误（500），预留字节立即释放，后续请求可触发重新加载。

## 权重格式

每个模型一个未压缩 `.npz` 文件（文件名即模型名），包含三个数组：

- `W`：`float32`，形状 `(n_features, n_classes)`
- `b`：`float32`，形状 `(n_classes,)`
- `labels`：字符串数组，形状 `(n_classes,)`

推理即 `argmax(features @ W + b)`。`scripts/generate_weights.py` 可生成演示权重。

## 试用

```bash
# 每条线各推理一次（脚本内置各模型的特征维度）
python scripts/client_demo.py

# 8 个并发请求打向同一条线（观察共享加载）
python scripts/client_demo.py --model line_alpha --parallel 8

# 观察内存状态
curl -s localhost:8000/stats | jq
```

**演示卸载与忙**：把限额调到只放得下一个模型（如 `MEMORY_LIMIT_BYTES=300000`），先后请求两个模型，`/stats` 里可以看到闲置模型被卸载；把限额调到小于最大模型（如 `100000`），请求该模型会返回 503。

## 测试

```bash
pip install -r requirements-dev.txt
pytest
```

测试覆盖：共享加载（并发只加载一次）、加载→推理交接（刚加载完、仍有等待者的权重不可淘汰，等待者必定用本次权重推理）、加载失败全员报错并释放预留且可重试、取消单个等待者只撤销该请求并正确释放预占槽位、LRU 卸载闲置模型、在途/等候模型不可卸载时返回忙、加载中模型计入限额、驻留模型在他人加载期间照常推理，以及 API 层的状态码映射与并发端到端场景。

## 结构

```
app/
  manager.py   # 模型驻留/加载/卸载与内存账本（核心）
  main.py      # FastAPI 端点与错误码映射
scripts/
  generate_weights.py  # 生成演示权重
  client_demo.py       # 演示客户端（仅标准库）
tests/         # pytest 单元与 API 测试
Dockerfile / docker-compose.yml
```
