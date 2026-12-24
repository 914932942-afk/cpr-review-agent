# CPR Review Agent

单视角 CPR 训练错误分析与智能体辅助复盘系统。支持真实视频分析、错误提示与证据、参考视频对照、助手解释与摘要、历史恢复和下次练习关注点。

**默认分析版本为 V17（需安装 M5 交接权重），工作台默认启用 DeepSeek Flash。** 首次运行按下方步骤安装资源，在本机项目根目录的 `.env` 填入自己的 `DEEPSEEK_API_KEY`。离线可加 `-Offline`，视频识别仍在本机完成。

[V17 验证记录](profiles/v17/README.md)包含整段视频复测与第 11 类复核对照。旧模型训练中使用过官方复合错误清单，不能据此报告官方盲测成绩。训练交集详见 [V15 审核记录](profiles/v15/README.md)。历史回放用于工程回归，不能当作独立测试准确率。

| 用途 | 安装后在仓库根目录执行 | 页面 |
|---|---|---|
| V17 主线，上传新视频 | `.\scripts\start.ps1` | [工作台](http://127.0.0.1:8013/) |
| V17 Python 入口 | `.\.venv\Scripts\python.exe scripts\start_v17.py` | [工作台](http://127.0.0.1:8014/) |
| 回看 V16 记录 | `.\scripts\start.ps1 -V16 -Port 8022` | [V16 工作台](http://127.0.0.1:8022/) |
| 回看 V15 记录 | `.\scripts\start.ps1 -V15 -Port 8021` | [V15 工作台](http://127.0.0.1:8021/) |
| 回看 V14 记录 | `.\scripts\start.ps1 -V14 -Port 8020` | [V14 工作台](http://127.0.0.1:8020/) |
| [V13 轻量 M5 试用（另装组员权重）](profiles/v13/README.md) | `.\scripts\start.ps1 -Mobile -Port 8019` | [轻量工作台](http://127.0.0.1:8019/) |
| 回看 V12 记录 | `.\scripts\start.ps1 -V12 -Port 8012` | [V12 工作台](http://127.0.0.1:8012/) |
| 回看 V11 记录 | `.\scripts\start.ps1 -V11 -Port 8018` | [V11 工作台](http://127.0.0.1:8018/) |
| 回看 V10 记录 | `.\scripts\start.ps1 -V10 -Port 8017` | [V10 工作台](http://127.0.0.1:8017/) |
| 试用评测（需先启动 V17） | 观察员单独打开，默认不记录 | [观察表](http://127.0.0.1:8013/study.html) |
| 回看本机旧版 V9 记录 | `.\scripts\start.ps1 -V9 -Port 8015` | [V9 工作台](http://127.0.0.1:8015/) |
| 仓库 V9 记录 | `.\.venv\Scripts\python.exe scripts\start_v9.py --port 8016` | [仓库 V9 工作台](http://127.0.0.1:8016/) |
| 团队预置演示 D01 至 D03 | `.\scripts\start.ps1 -Previous` | [演示目录](http://127.0.0.1:8013/demo) |

首次启动 V17 时校验并安装资源到 `data/team-v17`，复用 V9 至 V16 的公共代码及资源。五路局部复核支持 3840 × 2160、1920 × 1080 和 1280 × 720 横屏录像。后两种分辨率只补证，不以局部证据删除原判。其他尺寸走基础识别。详见 [V17 实验与边界](profiles/v17/README.md)。新旧版本练习库独立，旧记录保留在原版本。没有本机旧版指针时 `-V9` 打开仓库 V9。`-Previous` 只用于预置演示。

运行 `.\scripts\start.ps1 -CheckOnly` 可验证安装而无需请求模型。Python 入口支持 `--check` 和 `--offline`。

## 组员首次运行（Windows）

### 1. 前置环境和克隆

- Python **3.11**，`py -3.11 --version` 可用；Git for Windows。
- 仓库及配套 Release 均公开，查看、克隆和下载无需登录 GitHub，也不需要邀请。
- 完整新视频分析需要 **NVIDIA CUDA GPU**；首次 CUDA PyTorch 下载为数 GB，请预留至少 15 GB 磁盘。
- 已提供冻结的前端构建。首次运行 **不需要 Node.js，请勿执行旧 bootstrap.ps1 重建前端**。

```powershell
git clone https://github.com/914932942-afk/cpr-review-agent.git
cd cpr-review-agent
```

### 2. 一次安装

V17 需要 Xiaoyu Li 的 M5 权重。原团队 Release 未包含该文件。下方命令中的路径请替换为组内交接 ZIP 或其中的 `student_m0_578_5c.pt`。已有 V13 权重时可直接启动。只有旧资源包时可先不传 `-MobileWeights`，通过 `.\scripts\start.ps1 -V12` 运行原版。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_team.ps1 -InstallGPU -MobileWeights 'D:\handover\M5_轻量模型_交接(1).zip'
```

脚本建立 Web 环境 `.venv` 和 GPU 环境 `.venv-ml`，下载本仓库 Release 冻结资源包并校验 SHA256，恢复模型、公开视频、参考目录和演示记录，生成不含真实 key 的本地 `.env`，检查主线完整性。

有兼容 GPU Python 环境时可复用，首次配置同样需传入交接文件：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_team.ps1 -MLPython 'C:\你的环境\python.exe' -MobileWeights 'D:\handover\M5_轻量模型_交接(1).zip'
```

**自动下载失败或受到 GitHub API 限流：** 打开 [Release 资源页](https://github.com/914932942-afk/cpr-review-agent/releases/tag/team-demo-v1)，直接下载 `cpr-team-assets-v1.zip`，再运行（不用手动解压）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_team.ps1 -InstallGPU -AssetsZip 'C:\Downloads\cpr-team-assets-v1.zip' -MobileWeights 'D:\handover\M5_轻量模型_交接(1).zip'
```

资源包适用于全新 clone。遇到已有且内容不同的本地数据会停止，以保护练习记录；已有 `.env` 会保留，请自行确认 `CPR_ML_PYTHON` 指向本机 ML Python。

### 3. 启动新视频复盘

在项目根目录的 `.env` 中配置 `DEEPSEEK_API_KEY` 后运行下列命令。使用离线模式时加 `-Offline`。如果从 V12 升级，先按 [V17 安装步骤](profiles/v17/README.md) 导入权重。

```powershell
.\scripts\start.ps1
```

### 4. 启动预置演示

先在仓库根目录的 `.env` 中填写 `DEEPSEEK_API_KEY`。使用离线演示时，给下面的命令加上 `-Offline`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Previous
```

保持终端运行，浏览器打开：

| 页面 | 地址 |
|---|---|
| 实际复盘工作台 | http://127.0.0.1:8013/ |
| D01 / D02 / D03 演示入口 | http://127.0.0.1:8013/demo |
| 健康检查 | http://127.0.0.1:8013/api/health |
| API 文档 | http://127.0.0.1:8013/docs |

按 `Ctrl+C` 停止。同一工作区一次只运行一个服务。端口占用时使用 `scripts/start.ps1 -Port 8014`，浏览器地址也改为 8014。

## 预置演示怎么操作

1. `/demo` → **D01 完整复盘**：加载真实已保存结果，回放视频、展开证据。首次查看无需重新跑 GPU。
2. **解释所选结果 / 查看解释** → **生成摘要**：复用已保存的视觉结果解释和整理摘要。
3. **D02 重点复核**：展示重点骨架检查与扩大范围的调用路径，新计算会显示阶段进度。
4. **D03 下一次练习**：只继承上次关注点，该视频起始没有预测；点 **开始复盘** 才会执行新分析。
5. **对照参考视频** 对照研究样片，**导出报告** 导出可打印 HTML。刷新可恢复记录。

D01/D02 的初始结果随发布包提供，来源是真实已完成分析。验证现场新分析时，新建练习并上传以下现有公开视频，再点 **开始复盘**：

```text
workspaces/m5-cascade-v1/data/public_cpr/rgb-acceptance-v1/records/SupC04--r00--ch0/video.mp4
```

首次真实视觉计算可能需要数分钟，取决于 GPU。无需自行训练或标注。

### 默认界面的使用与恢复

- 上传时显示传输和格式检查进度；只有点击 **开始复盘** 才开始视觉分析。空文件、不支持的格式和超限文件会给出明确提示。
- 结果分别显示 **已标记 / 待确认 / 已检查未标记 / 未检查**。待复核与未检查不会算作动作合格，助手计数与结果区保持同一口径。
- **我的练习** 可按视频名筛选；输入框草稿按每次练习保存，刷新后恢复，切换练习不会串用草稿。
- 分析中刷新页面会恢复原任务；断网后提示恢复连接。若提交已经到达服务端但回复丢失，点击 **恢复已提交的请求**，沿用原请求编号确认结果，避免重新创建分析。刷新不会自动重放提交。
- 视频播放、证据读取和已保存解释加载失败时各自提供重试入口；已有结果不会因此被清空。
- 对明确的临时视觉或服务失败，界面提供 **重新分析**，复用当前视频和已确认的目标，不要求重新上传；输入无效、上下文失效和超时预算不足仍显示对应处理方式。

浏览器草稿仅存于本机浏览器；服务器历史记录保存在 SQLite。浏览器禁用本地存储时会提示，此时请保持页面打开直到提交确认。新界面独立校验完整性，保留原分析、标签、模型和已存报告版本。

## DeepSeek 与离线模式

正式启动入口默认启用 DeepSeek。它可解析自由文字、辅助解释已有结果，视频和视觉推理留在本机。提问和必要的结构化上下文可能发送到 DeepSeek，并产生 API 费用。

在仓库根目录的本地 `.env` 中填入自己的 `DEEPSEEK_API_KEY`，保留安装时生成的 `CPR_ML_PYTHON`。无 key 或需要全程离线演示时，运行 `.\scripts\start.ps1 -Offline`，仍可分析视频、查看证据和使用引导式复盘。更换模式后需重启服务。`-CheckOnly` 可检查配置，无需调用模型。

## 五个模块

| 模块 | 负责人 | 改进内容 |
|---|---|---|
| M1 | Jinlai GE | 置信度与运动连续性约束的骨架稳定识别 |
| M2 | Wenbo Zhang | 类别专长、质量与分歧感知的 RGB—骨架融合 |
| M3 | Wenxin Yan | 来源与质量条件下的置信度校准与选择性复核 |
| M4 | Mingmin Guo | 目标覆盖与边际成本感知的 Agent 工具调度 |
| M5 | Xiaoyu Li | 质量门控与特征依赖驱动的轻量视觉级联 |

Agent 使用 12 节点 LangGraph 管理上下文、目标确认、工具执行、证据、报告和显式关注点记忆。支持白名单工具、取消、超时、结果复用与恢复。

## 代码与资源位置

```text
scripts/start.ps1                         统一启动入口
scripts/setup_team.ps1                    首次安装入口
scripts/team_assets.py                    资源下载、校验、安装
scripts/product_frontend.py               默认界面完整性检查与挂载
frontend/product-v2/
  src/                                   当前默认界面源码
  dist/                                  当前默认界面构建（直接可用）
  integrity.json                         界面与分析版本绑定清单
workspaces/m5-cascade-v1/
  backend/cpr_agent/                      当前 FastAPI / LangGraph / 模块接入
  frontend/src/                          原验收界面源码（保持冻结）
  frontend/dist/                         原验收界面构建（保持冻结）
  experiments/                           冻结视觉与算法代码
  data/public_cpr/weights/                模型（Release）
  data/public_cpr/rgb-acceptance-v1/records/*/video.mp4
                                         已有研究短片（Release）
  data/m5-cascade-v1/runtime/
    business.sqlite3                     业务记录
    checkpoints.sqlite3                  图状态
    media/                               上传视频
    analysis/                            工具产物与证据
data/mainline-delivery-v1/                演示目录与验收（Release）
docs/                                    工程、算法与交接说明
```

模型及演示资源约 0.9 GB，通过公开 Release 分发，避免大文件进入普通 Git 历史。源码、构建和资源由 SHA256 清单绑定，可匿名下载。

## 安装检查

```powershell
.\.venv\Scripts\python.exe scripts/team_assets.py --verify-only
.\scripts\start.ps1 -CheckOnly
# 在 8013 端口启动 -Previous 预置演示后，检查其已有验收记录：
.\.venv\Scripts\python.exe scripts/final_acceptance.py
```

资源检查覆盖冻结文件和数据库；最终验收读取服务、演示入口和已有验收记录，不触发新推理或付费调用。已有记录验收和本机新视频推理是两项独立检查。

修改默认界面时，在 `frontend/product-v2` 运行 `npm ci`、`npm run dev`（代理当前 8013 服务）进行开发；完成后运行 `npm run build`，再从仓库根目录执行 `.\.venv\Scripts\python.exe scripts/build_product_frontend.py`。重新构建后必须重新做界面验收，不能将旧验收记录当作新构建的证明；不要重建被冻结的分析工作区前端。

## CPR-Coach 外部数据验证

如果已将 CPR-Coach 解压到 `F:\CPR-Coach_Dataset`，可以先做只读数据审计：

```powershell
.\.venv\Scripts\python.exe scripts/cprcoach_dataset_audit.py F:\CPR-Coach_Dataset --lists testlist.txt
```

这会验证公开 `testlist.txt` 的帧数、标签范围和四视角配对，不会训练模型或修改数据集。当前产品只声明支持 CPR-Coach 的 11 个标签：`1,2,3,4,5,6,7,8,9,11,13`；公开数据中的 `10` 和 `12` 仍属于产品范围外。完整数据包若有未解压分片，审计会单独报告，不会把缺失样本当成模型错误。

用 `ch0` 做单视角真实链路验证：

```powershell
.\.venv\Scripts\python.exe scripts/cprcoach_real_validation.py `
  --dataset F:\CPR-Coach_Dataset `
  --path CPR_Dataset_S0/C00_S0/r11/ch0 `
  --path CPR_Dataset_S0/C01_S0/r11/ch0 `
  --output data/cprcoach-validation/real-validation.json
```

脚本使用公开测试标签，把逐帧 JPG 临时编码为视频后通过默认 HTTP 工作台验证；不训练、不人工打标、不改变模型。当前输入契约仍是整段视频，超过 1125 帧或 45 秒的公开样本会被明确拒绝，不应为了通过测试而静默裁剪。

## 常见问题

| 问题 | 处理 |
|---|---|
| `/demo` 案例缺失 | 下载并安装配套 Release，仅 clone 源码不含数据 |
| `PIPELINE_SOURCE_CHANGED` | 检查是否修改/重建冻结工作区；用干净 clone 对照，勿直接改哈希绕过 |
| 工作区锁冲突 | 关闭旧服务再启动，不删除正在使用的锁 |
| CUDA 不可用 | 检查 NVIDIA 驱动、CUDA 版 PyTorch 和 `CPR_ML_PYTHON`；本版本新视频推理需要 GPU |
| 上传失败 | 完整 MP4/MOV/WebM；小于 50 MiB、8–1125 帧、最长 45 秒、固定分辨率不超过 4K |
| DeepSeek 不可用 | 可用 -Offline 启动引导式复盘；检查自己的 key 与配置模型可用性 |

## 范围与来源

用于 CPR 训练复盘。结论覆盖整段视频，不提供精确错误时刻、按压深度或实测 BPM；未检出不代表动作正确或通过认证。

样片与标注来源：[CPR-Coach](https://github.com/Shunli-Wang/CPR-Coach)、[公开数据集](https://huggingface.co/datasets/ShunliWang/CPR-Coach)。第三方来源清单保留；资源供本小组研究复现，软件许可证不能替代数据或模型许可。

进一步阅读：[当前交付](docs/当前主线-演示与交付.html)、[模块交接](docs/模块交接与版本冻结-v1.html)、[验收指标](docs/当前主线-验收指标.html)。[历史 README](docs/history/README-before-github.md) 保留旧版本记录。
