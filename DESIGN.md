# 学习与示教素材中心（`learning_center`）控制文档（DESIGN.md）

> **状态**：`Active（Phase 1 + Phase 2 + Phase 2.5 离线语义解析已落地并通过验收）` · **最后更新**：2026-12-06 · **受控目录**：`learning_center/`

## 1. 定位与非目标（Scope & Non-Goals）

- **定位**：在**宿主机侧**无侵入录制操作无影云客户端窗口（`stream_viewer.exe`）的「纯净游戏画面 + 对齐后的键鼠操作流」，一套原始素材同时服务**近期任务线/日常流程拆解**与**后期行为学习（Behavior Cloning）**。
- **明确非目标（严禁越界）**：
  - **不进入无影云电脑内部**：不在云电脑内部安装 Agent、Hook、录屏软件或传文件，全部采集与事件监听均在宿主机完成。
  - **不放入、不修改 `biz_center/`**：与业务执行状态机、数据库（`twins.db`）、师门调度完全解耦，录制器不读写 `biz_center` 运行态。
  - **不向无影窗口注入控制输入**：本模块为纯只读旁路观察者，不调用 `PostMessage` / `SendInput` 操控游戏，也不替用户执行自动化任务。
  - **不在一期实现在线模型训练**：一期交付录制、对齐、离线步骤摘要与可视化核对；行为学习数据集导出与模型训练作为二期演进项。

## 2. 模块边界与依赖红线

| 维度 | 允许 | 禁止 |
| :--- | :--- | :--- |
| 目录归属 | 独立根目录 `learning_center/`（源码 `recorder/`、`postprocess/`、`parser/`、`tests/`；素材落盘 `sessions/` 并入 `.gitignore`） | 禁止写入 `biz_center/`，禁止把大体积原始视频/截图提交到 Git |
| 无影窗口与锚点复用 | 只读复用 `rdp_center.core.wuying` 的窗口枚举/DPI 客户区裁剪工具及 `rdp_center.core.window_calibrator.locate_anchor` 与 `mhxy_title_icon.png` 锚点 | 禁止依赖 `:8800` 服务必须启动；禁止修改 `rdp_center` 传输/输入逻辑 |
| 键鼠监听 | 宿主机原生 `ctypes` 低级 Hook（`WH_MOUSE_LL` / `WH_KEYBOARD_LL`），严格过滤仅落入目标无影窗口的事件 | 禁止在 Hook 回调内做磁盘 I/O 或图像编码；禁止记录其他宿主软件的键鼠输入 |
| 数据格式 | 统一单调时钟 `t_ms` + 统一 `1024×768` 游戏客户区坐标系，产出 `meta.json`、`video.mp4`、`frames.jsonl`、`events.jsonl`、`keyframes/` | 禁止保存未校准原始桌面绝对坐标而丢失窗口/ROI 映射关系 |

### 规划目录结构

```text
D:\project\HAF\learning_center\
├── AGENTS.md                     # AGY Layer 1：模块级强约束规则
├── DESIGN.md                     # AGY Layer 3：本控制文档（唯一契约真相源）
├── OUTPUT_SPEC.md                # 标准化录制输出契约（schema_version = 1）
├── PARSER_SPEC.md                # 离线解析模块规格与四层产物契约（parser_schema_version = 1）
├── .gitignore                    # 忽略 sessions/ 与临时导出产物
├── schema.py                     # SessionMeta / FrameRecord / InputEvent / StepRecord 模型与版本常量
├── loader.py                     # 下游统一读取/校验/JSON Schema 导出 API
├── schemas/                      # 机器可读 JSON Schema（含 parser/ 子目录，均由模型自动导出）
├── recorder/
│   ├── wuying_capture.py         # 宿主机 WGC 抓帧 + 游戏 1024x768 ROI 自动锚定与环形缓冲
│   ├── host_input_hook.py        # 宿主机非阻塞键鼠 Hook + 窗口归属过滤 + 坐标双映射
│   ├── session_writer.py         # 异步落盘（PyAV H.264 MP4 + JSONL + 动作前后 WebP/PNG 关键帧）
│   └── cli.py                    # 命令行：list-windows / record / digest / validate / parse / validate-parsed / export-schema
├── postprocess/
│   ├── action_aggregator.py      # 原始键鼠流 → 高层步骤（click/double_click/drag/hotkey/scroll）
│   ├── keyframe_backfill.py      # 离线关键帧补齐与 WebP 迁移工具
│   └── timeline_report.py        # 生成 steps.jsonl 与离线 timeline.html（带点击标点与前后帧对照）
├── parser/                       # 离线四层语义解析模块（契约见 PARSER_SPEC.md）
├── sessions/                     # 原始录制会话目录（.gitignore，解析产物归口 <session_id>/parsed/）
└── tests/                        # 离线单元测试（坐标映射、过滤、聚合、输出契约、解析流水线）
```

## 3. 接口、数据与性能契约

### 3.1 CLI 与下游调用契约

- `python -m learning_center.recorder.cli list-windows`：列出当前宿主机可见的无影客户端窗口（`title / hwnd / pid / size`）。
- `python -m learning_center.recorder.cli record --window "<标题>" --task "<任务线标签>" [--crop game|wuying] [--fps 15] [--note "..."]`：启动同步录制。
- `python -m learning_center.recorder.cli digest <session_dir>`：离线生成 `steps.jsonl` 与可视化 `timeline.html`。
- `python -m learning_center.recorder.cli validate <session_dir>`：按 [OUTPUT_SPEC.md](OUTPUT_SPEC.md) 校验会话完整性。
- `python -m learning_center.recorder.cli export-schema`：将 [schema.py](schema.py) 与 [parser/schema.py](parser/schema.py) 导出为 `schemas/` 及 `schemas/parser/` 下的 JSON Schema。
- `python -m learning_center.recorder.cli parse <session_dir>`（或 `python -m learning_center.parser <session_dir>`）与 `validate-parsed <session_dir>`：离线运行四层语义解析流水线并在 `<session_dir>/parsed/` 下产出 `frame_states.jsonl`、`enriched_steps.jsonl`、`episodes.jsonl`、`workflow.json`、`workflow.md` 与折叠式 `report.html`（完整契约见 [PARSER_SPEC.md](PARSER_SPEC.md)）。
- Python 下游标准入口：[loader.py](loader.py)（`load_session`、`validate_session`、`SessionBundle.iter_action_samples`）。
- 录制热键（默认，可配置）：`Ctrl+Shift+F9` 暂停/继续（输入敏感信息时用）、`Ctrl+Shift+F8` 插入章节书签 `bookmark`、`Ctrl+Shift+F10` 安全停止并封口视频。

### 3.2 输出标准与会话落盘契约（`schema_version = 1`）

完整字段定义、JSON 示例与机器可读 Schema 见 [OUTPUT_SPEC.md](OUTPUT_SPEC.md) 与 [schemas/](schemas/)。每次录制生成独立目录 `learning_center/sessions/<YYYYMMDD_HHMMSS>_<task_slug>/`：

| 文件 | 用途 | 关键字段 / 规格 |
| :--- | :--- | :--- |
| `meta.json` | 会话元数据 | `schema_version`、`session_id`、`task_tag`、`note`、`started_at_iso`、`window_title`、`crop_mode`（默认 `game`）、`video_size`（默认 `[1024, 768]`）、`fps`、`initial_game_roi`、`anchor_confidence`、`hotkeys`、`stats` |
| `video.mp4` | 连续画面（后期行为学习主源） | `PyAV (av)` H.264（CRF 18~20，`yuv420p`，`movflags=+faststart`），默认 `15 FPS`、`1024×768` 纯净游戏画面（`cursor_capture=False`） |
| `frames.jsonl` | 帧时间索引 | `frame_idx`、`t_ms`（相对起点单调毫秒）、`wall_ts`、`roi`（当前游戏在无影客户区内的 `[x,y,w,h]`） |
| `events.jsonl` | 原始键鼠与状态事件流 | `seq`、`t_ms`、`frame_idx`、`type`（`mouse_move\|mouse_down\|mouse_up\|mouse_wheel\|key_down\|key_up\|bookmark\|roi_update\|pause\|resume`）、`wuying_xy`、`game_xy`、`in_game`、`button/delta/vk/key/mods`、`pre_keyframe`、`post_keyframe` |
| `keyframes/` | 关键交互前后关键帧（近期拆任务线核心） | 对 `mouse_down/up`、功能键/快捷键、`bookmark` 异步写出高清 WebP（默认 `q=90`，支持 `--keyframe-format png`），按 `frame_idx` 去重复用（`f_<frame_idx:06d>.webp`），同时保留动作瞬间 `pre` 与动作后 `350ms` `post` 帧引用 |
| `steps.jsonl` & `timeline.html` | 离线拆解产物（`digest` 生成） | 聚合后的高层动作（`click` / `double_click` / `drag` / `hotkey` / `scroll` / `bookmark`），带点击点红圈叠加、前后帧对比与分页/步骤跳转，便于人和 AI 直接梳理任务线规则 |

### 3.3 坐标映射与采集性能预算

- **坐标系**：所有事件在宿主机 `SetThreadDpiAwarenessContext(-4)` 物理像素下通过 `ScreenToClient(hwnd)` 转为无影客户区坐标 `wuying_xy`，再按当前 `game_roi = [rx, ry, rw, rh]` 换算为 `1024×768` 游戏客户区坐标 `game_xy`（与 `biz_center` 坐标系 100% 一致）。
- **事件采样预算**：离散点击/按键/滚轮 **100% 保真记录**；`mouse_move` 按最小间隔 `20ms`（上限 50Hz）且位移 `>= 2px` 节流，按下/抬起前后的端点坐标不节流。
- **性能与内存预算**：环形无损帧缓冲最多保留 `30` 帧（约 2 秒 @ 15 FPS，约 70 MB），编码与关键帧落盘全部在独立后台写线程执行；锚点周期复核优先在上次锚点 `±48px` 局部小窗内完成（`< 2ms`），仅局部失锚时才回退全图重搜，保证 `15 FPS` 采样间隔稳定；队列满时仅丢弃非关键 `mouse_move` 并记录 `dropped_moves` 计数，绝不阻塞 Hook 或采集线程。

## 4. 安全与并发不变量

1. **输入零阻塞不变量**：Windows 低级 Hook 回调仅将轻量元组入队 `SimpleQueue` 并立即调用 `CallNextHookEx`，回调耗时严格 `< 1ms`，禁止任何 I/O 或锁竞争。
2. **宿主隐私隔离不变量**：
   - 仅抓取绑定 `hwnd` 的客户区（不抓全屏桌面）。
   - 键盘事件仅在 `GetForegroundWindow() == target_hwnd` 且未暂停时记录；鼠标事件仅在命中目标无影窗口且未被其他本地窗口遮挡时记录；**绝不记录其他本地软件上的任何输入**。
   - 暂停态（`Ctrl+Shift+F9`）下彻底停止抓帧与写事件，方便用户安全输入密码或处理私密操作。
3. **落盘完整性不变量**：监听 `SIGINT/SIGTERM` 与停止热键，退出时按顺序「停 Hook → 等待最后 `post` 关键帧（超时上限 1s）→ 刷盘 JSONL → 正常封口 MP4 容器 → 回写 `meta.json` 统计」，避免异常中断导致 MP4 损坏。
4. **窗口失联降级**：若录制中途无影窗口最小化、关闭或标题改变，自动写 `window_lost` 事件并暂停抓帧，不崩溃、不污染已落盘素材；窗口恢复且同 `hwnd` 后自动续录。

## 5. 验收清单 ↔ 离线测试映射

| 验收项 | 对应测试 |
| :--- | :--- |
| 宿主机物理坐标 → 无影客户区 → `1024×768` 游戏坐标映射（含缩放、偏移、越界 `in_game=False`） | `learning_center/tests/test_coordinates_and_filter.py` |
| 非目标窗口/失焦/暂停态严格丢弃键鼠事件，目标窗口事件准确入队 | `learning_center/tests/test_coordinates_and_filter.py` |
| 原始 `events.jsonl` 聚合为 `click / double_click / drag / hotkey / scroll` 及 `pre/post` 帧关联 | `learning_center/tests/test_action_aggregator.py` |
| 模拟帧流 + 事件流端到端写出完整 session（`meta.json`、`video.mp4` 可读、`frames.jsonl`、`events.jsonl`、`keyframes/*.png`）及中断封口 | `learning_center/tests/test_session_writer.py` |
| 离线 `digest` 生成 `steps.jsonl` 与可独立打开的 `timeline.html` | `learning_center/tests/test_timeline_report.py` |
| 输出标准契约：`loader.py` 读取/校验/防路径穿越、`schemas/*.schema.json` 与 `schema.py` 零漂移 | `learning_center/tests/test_output_spec_and_loader.py` |
| 离线四层语义解析（L1 帧状态与缓存、L2 动作归因/假拖拽/延时复核、L3/L4 环节折叠与多任务分章、JSON Schema 零漂移、HTML XSS 与 VLM 降级） | `learning_center/tests/test_parser_state_extractor.py`、`test_parser_action_grounder.py`、`test_parser_segmenter_and_workflow.py`、`test_parser_contract_and_report.py` |
| AGY 四层治理门禁（Rules 预算、Skill Frontmatter、Registry 登记、Hook 拦防与语法校验） | `tests/test_agy_governance.py` |

## 6. 演进状态（已落地 vs 待实施）

- **已落地（Implemented）**：
  - [x] Phase 1（核心录制闭环）：[schema.py](schema.py)、[wuying_capture.py](recorder/wuying_capture.py)、[host_input_hook.py](recorder/host_input_hook.py)、[session_writer.py](recorder/session_writer.py)、[cli.py](recorder/cli.py) + 离线测试（`test_coordinates_and_filter.py`、`test_session_writer.py`）
  - [x] Phase 2（任务线拆解工具）：[action_aggregator.py](postprocess/action_aggregator.py)、[timeline_report.py](postprocess/timeline_report.py)（`steps.jsonl` + 带点击标注的离线 `timeline.html`）+ 离线测试（`test_action_aggregator.py`、`test_timeline_report.py`）
  - [x] 输出标准与 AGY 四层治理落地：[OUTPUT_SPEC.md](OUTPUT_SPEC.md)、[loader.py](loader.py)、[schemas/](schemas/)、[AGENTS.md](AGENTS.md)、`.agents/skills/learning-center/SKILL.md`、`governance_registry.json` 与 `guard.py` 门禁接入 + 离线测试（`test_output_spec_and_loader.py`、`tests/test_agy_governance.py`）
  - [x] 实机 1 小时新号任务线首录验收 + 性能/体验优化：局部小窗锚点快检（稳态 15 FPS）、WGC 回调拷贝门控 + `captured_t_ms` 真实到达时间戳、默认高清 WebP `q=90` + 按帧号去重、`post` 关键帧严格因果防倒挂、拖拽阈值调优（`>=28px` 且 `>=120ms`）、`timeline.html` 分页与步骤跳转、`ActionSample.pre_t_ms/post_t_ms` 与离线关键帧补齐迁移（[keyframe_backfill.py](postprocess/keyframe_backfill.py)）
  - [x] Phase 2.5（离线语义解析模块 `learning_center/parser/`，规格见 [PARSER_SPEC.md](PARSER_SPEC.md)）：[schema.py](parser/schema.py)、[layout_profile.py](parser/layout_profile.py)、[state_extractor.py](parser/state_extractor.py)、[action_grounder.py](parser/action_grounder.py)、[episode_segmenter.py](parser/episode_segmenter.py)、[workflow_builder.py](parser/workflow_builder.py)、[vlm_enricher.py](parser/vlm_enricher.py)、[report_renderer.py](parser/report_renderer.py)、[pipeline.py](parser/pipeline.py)、[__main__.py](parser/__main__.py) + `schemas/parser/` + 4 组离线单元测试 + 1 小时实录端到端验收（`validate-parsed` PASS，热缓存重跑 `2.67s`）
- **待确认 / 待实施（Planned — 未落地前禁止当作现存接口调用）**：
  - [ ] Phase 3（后期行为学习导出，按需推进）：基于已录 session 与解析分段导出 `(obs_frames, action_chunk)` 标准训练数据集，支持切分训练/验证集与过滤空闲段
