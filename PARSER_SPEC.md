# `learning_center` 离线解析模块规格与数据契约（PARSER_SPEC · `parser_schema_version = 1`）

> **状态**：`Active（Phase A + Phase B + Phase C 可选插件接口已落地并通过离线与 1 小时实录验收）` · **最后更新**：2026-12-06 · **受控目录**：`learning_center/parser/`  
> **关联控制文档**：[DESIGN.md](DESIGN.md) · [AGENTS.md](AGENTS.md) · [OUTPUT_SPEC.md](OUTPUT_SPEC.md)

---

## 1. 定位与非目标（Scope & Non-Goals）

- **定位**：作为 `learning_center` 的独立离线语义解析引擎，以 [OUTPUT_SPEC.md](OUTPUT_SPEC.md)（`schema_version = 1`）录制产物为唯一只读输入，通过「**本地确定性视觉/OCR 观测 + 动作因果归因 + 流程环节折叠 + 任务线汇总**」四层流水线，将数千条底层键鼠步骤整理为结构化任务线规格与可复核资产，同时为后续行为学习（Phase 3）提供干净切片边界。
- **明确非目标（严禁越界）**：
  - **不修改原始录制产物**：绝不改写 `meta.json`、`video.mp4`、`frames.jsonl`、`events.jsonl`、`keyframes/`、`steps.jsonl` 或 `timeline.html`。
  - **不读写 `biz_center/` 运行态**：不导入/修改 `biz_center/data/`、`twins.db` 或任何在线调度状态；解析发现的新场景/NPC/UI 资产仅输出为只读清单，由人工审阅决定是否合入业务配置。
  - **一期不强依赖外部 VLM API**：一期纯本地离线（RapidOCR + OpenCV + 规则）跑通 L1~L4 全闭环；VLM 仅作为可选插件按需处理 `review_queue` 疑难片段。
  - **一期不做全量道具图鉴/属性明细识别**：背包（`inventory_op`）与属性/技能面板（`panel_op`）一期交付「操作类型 + 格位/区域 + 局部 OCR + 前后关键帧证据」，预留可选细化字段供后续扩展。

---

## 2. 模块边界与目录结构

### 2.1 源码结构（`learning_center/parser/`）

```text
learning_center/parser/
├── __init__.py             # 公共导出：parse_session / load_parsed_session / validate_parsed_session
├── schema.py               # Pydantic 模型（parser_schema_version = 1）与 JSON Schema 导出
├── layout_profile.py       # 1024×768 离线解析 ROI/颜色阈值/场景字典配置（与 biz_center 解耦）
├── state_extractor.py      # L1: 关键帧 & 空档补抽帧状态提取（含 captured_t_ms 与 ROI 像素缓存）
├── action_grounder.py      # L2: 动作落点归因（含 drag 终/起点双检、延时复核、噪音判定）
├── episode_segmenter.py    # L3: 2000+ 步 → 8 类语义环节折叠 + 被动空档归类 + 时序众数纠错
├── workflow_builder.py     # L4: 多任务主/支线分章 + discovered_entities + review_queue 汇总
├── vlm_enricher.py         # 可选插件接口（默认关闭，仅消费 needs_vlm_review 片段）
├── report_renderer.py      # 导出 workflow.md 与按章节/环节折叠的自包含 report.html
└── pipeline.py             # 统一编排、缓存复用与落盘校验
```

### 2.2 会话内解析落盘目录（可随时重跑幂等覆盖）

```text
learning_center/sessions/<session_id>/
├── ...（原始录制与 digest 产物，严格只读）
└── parsed/
    ├── parse_meta.json         # 解析版本、耗时、缓存命中率、参数配置与质量汇总
    ├── frame_states.jsonl      # [L1] 按 frame_idx 升序去重的事实观测层（可缓存复用）
    ├── enriched_steps.jsonl    # [L2] 与 steps.jsonl 1:1 对应的动作归因层
    ├── episodes.jsonl          # [L3] 折叠后的高层流程环节层（含被动空档段）
    ├── workflow.json           # [L4] 分章节任务树 + discovered_entities + review_queue
    ├── workflow.md             # [L4] 面向人/AI 写自动化脚本的完整流程剧本
    └── report.html             # [L4] 按章节/环节折叠的离线可视化审阅页
```

> 机器可读 JSON Schema 由 `learning_center/parser/schema.py` 自动导出至 `learning_center/schemas/parser/*.schema.json`，纳入零漂移测试。

---

## 3. 四层数据规格与契约（`parser_schema_version = 1`）

### 3.1 L1 事实观测层：`frame_states.jsonl`（`FrameStateRecord`）

客观记录单帧画面内容，按 `frame_idx` 唯一去重；仅读 `keyframes/` 与空档补抽帧，不掺杂业务推断：

| 字段 | 类型 | 语义说明 |
| :--- | :--- | :--- |
| `frame_idx` | `int` | 与 `frames.jsonl` / `video.mp4` 对齐的帧序号（严格递增） |
| `t_ms` | `int` | 会话单调毫秒时间戳 |
| `captured_t_ms` | `Optional[int]` | WGC 真实画面到达时间（若采集端提供，用于零成本跳过静止复用帧） |
| `source` | `"keyframe" \| "video_gap_probe" \| "video_verify"` | 帧来源：关键帧 / 长空档稀疏补采 / 延时复核帧 |
| `location` | `{scene, raw_scene, coords, confidence}` | 左上角 `coord_bar`（`2x` 放大 + 场景字典模糊纠错）；黑屏/切图时可为 `null` |
| `ui_mode` | 枚举 | 主模式：`world \| dialog \| battle \| minimap \| bag \| char_panel \| shop \| give \| modal \| loading \| unknown` |
| `active_panels` | `List[str]` | 叠加存在的界面层（如 `["dialog", "auto_battle_float"]`、`["char_panel"]`） |
| `quest_tracker` | `{visible, occluded_by, entries[]}` | 仅在标题栏可见且未被 `char_panel`/`friend_panel`/`battle_menu` 遮挡时 OCR；每条含 `title`、`badge`（如 `战斗`）、`body`、`links[]`（黄色下划线链接），并过滤纯黑底悬浮 tooltip |
| `dialog` | `Optional[{speaker, text, options[]}]` | 仅 `dialog` 态填充；`options` 含 `idx`、`text`、`bbox` |
| `char_stats` | `Optional[{level, hp_pct, mp_pct}]` | HUD 血蓝比例；当检测到 `Alt+W` 人物属性面板打开时顺带提取 `level` |
| `roi_hashes` | `Dict[str, str]` | 内部缓存指纹（`coord / quest / dialog`），支撑断点复用与加速 |

### 3.2 L2 动作归因层：`enriched_steps.jsonl`（`EnrichedStepRecord`）

与 `steps.jsonl` 严格 **1:1 对齐**（`step_idx` 保持一致），补齐动作前状态、落点语义与因果效果：

| 字段 | 类型 | 语义说明 |
| :--- | :--- | :--- |
| `step_idx` | `int` | 对应 `StepRecord.step_idx` |
| `episode_id` | `Optional[str]` | 反向关联所属 L3 环节 ID |
| `raw_type` | `StepType` | 原始聚合动作类型（`click/double_click/drag/hotkey/key_press/scroll/bookmark/state`） |
| `semantic_action` | 枚举 | `quest_link_click \| dialog_select \| dialog_advance \| npc_interact \| world_walk \| minimap_click \| bag_item_use \| panel_toggle \| panel_click \| battle_cmd \| hotkey_skill \| bookmark \| state_event \| noise_click \| unknown` |
| `pre_frame_idx` / `post_frame_idx` | `Optional[int]` | 引用 L1 `frame_states.jsonl` 中的前/后帧号（不重复拷贝整帧状态） |
| `verify_frame_idx` | `Optional[int]` | 延时复核帧号：当 `post` 帧受云电脑画面延迟影响未变化时，回看 `next_step.pre` 或 `t_end + 600ms` 视频帧 |
| `target` | `{region, match_point, label, local_ocr, grid_cell, bbox, confidence}` | 落点归因：`region`（`quest_tracker / dialog_option / minimap / bag_grid / char_panel / battle_menu / bottom_bar / playfield / unknown`）；对 `drag` 同步检查 `start` 与 `end` 坐标，若 `end` 命中对话选项或按钮则 `match_point="end"` 并重标为点击类语义 |
| `effect` | `{effective, changes[], scene_changed, quest_changed, ui_changed, moved_dist}` | 基于 `pre → (post / verify)` 判定的客观状态转移列表（如 `dialog_opened / dialog_closed / entered_battle / scene_switched / panel_opened / coord_moved`） |
| `noise_reason` | `Optional[str]` | 若判为无效动作，记录原因（如 `duplicate_rapid_click`、`no_visual_change`、`out_of_game`） |

### 3.3 L3 流程环节层：`episodes.jsonl`（`EpisodeRecord`）

将连续同类微操作及 `>= 5s` 无操作长空档折叠为业务积木，并做**片段级时序众数纠错**（消除单帧 OCR 错字）：

- **8 类标准环节 `kind`**：
  1. `navigate`：连续跑图、小地图点击、任务栏寻路链接及随后的自动寻路空档（记录 `method`、`start_location`、`end_location`、`scenes_crossed[]`）。
  2. `npc_dialog`：同一次 NPC 对话序列（记录 `npc`、每轮 `turns: [{step_idx, speaker, text, chosen_option}]`）。
  3. `battle`：战斗操作及零操作自动战斗空档（记录 `trigger_step_idx`、`auto_battle`、`duration_ms`、`manual_steps[]`、`outcome`）。
  4. `inventory_op`：背包开关、穿装备/使用道具/合成旗等连续操作（一期记录 `hotkey/grid_cells/local_ocr/evidence_frames`，预留 `items[]` 扩展位）。
  5. `panel_op`：人物加点、学技能、任务面板、好友/系统界面等连续面板操作（一期记录 `panel/actions/level_before/level_after/evidence_frames`，预留 `details` 扩展位）。
  6. `shop_or_give`：购买或给予界面交互。
  7. `wait_or_cutscene`：非战斗、非寻路的长空档（剧情动画/加载/纯挂机）。
  8. `unknown_modal`：低置信度或未识别弹窗交互（自动置 `needs_vlm_review = true`）。
- **公共字段**：`episode_id`、`chapter_id`、`kind`、`title`、`t_start_ms`、`t_end_ms`、`duration_ms`、`step_range`（被动空档段可为 `null`）、`start_location`、`end_location`、`active_quest`、`side_quests[]`、`payload`、`evidence_frames[]`、`confidence`、`needs_vlm_review`、`vlm_note`（可选，供 VLM 插件回填）。

### 3.4 L4 任务线汇总层：`workflow.json` / `workflow.md` / `report.html`

- **多任务章节切分规则（已确认口径）**：
  - 每次状态更新或操作落点判定当前活跃主章 `active_quest` 的优先级为：
    1. 刚被点击的任务追踪栏条目（`quest_link_click` 命中的任务）；
    2. 刚发生标题或正文进度变化的任务条目；
    3. 兜底取任务追踪栏第 1 条（经时序众数纠错后的规范任务名）；
    4. 无可见任务栏时沿用上一有效主章（不因 `Alt+W`/战斗遮挡而误切章）。
  - 其余同时挂载的任务全部记入 `side_quests[]`，保证并行支线不丢失。
- **`workflow.json`（`WorkflowReport`）核心块**：
  - `parser_schema_version: 1`、`session_id`、`task_tag`、`duration_ms`、`stats`
  - `chapters[]`：`chapter_id`、`quest_title`、`side_quests[]`、`t_start_ms`、`t_end_ms`、`level_range`、`scenes[]`、`episode_ids[]`、`summary`
  - `discovered_entities`（只读资产汇总）：
    - `scenes_visited[]`（场景名、停留时长、首次/末次坐标）与 `scene_transitions[]`（`from_scene -> to_scene` 切图边）
    - `npcs_interacted[]`（NPC 名、出现场景与坐标、选过的选项集合）
    - `level_milestones[]`（`t_ms`、`level`、`scene`）
  - `review_queue[]`：所有 `needs_vlm_review == true` 的片段索引（含 `episode_id`、`reason`、`evidence_frames`），供人工快速抽检或可选 VLM 插件精标。
- **`workflow.md`**：结构化 Markdown 剧本（按章 → 环节输出时间、地点、对话选项、动作摘要与关键帧相对路径），可直接供人审阅或作为 AI 编写 `biz_center` 任务的上下文。
- **`report.html`**：自包含离线 HTML（不依赖外网 CDN），按「总览统计 → 章节目录 → 可折叠环节卡片 → 展开查看关键帧与点击红圈」分层渲染。

---

## 4. 接口、可选 VLM 插件与性能预算

### 4.1 CLI 与 Python API 契约

- **CLI 入口**（接入 `learning_center.recorder.cli` 并支持独立模块运行 `python -m learning_center.parser`）：
  - `python -m learning_center.recorder.cli parse <session_dir> [--no-cache] [--no-probe-gaps] [--gap-sec 5.0] [--gap-step-sec 4.0] [--workers 0] [--local-ocr] [--with-vlm] [--no-html]`
  - `python -m learning_center.recorder.cli validate-parsed <session_dir>`
  - `python -m learning_center.recorder.cli export-schema`（同步刷新 `learning_center/schemas/parser/*.schema.json`）
- **Python 标准入口**：
  - `parse_session(session_dir, *, reuse_cache=True, probe_gaps=True, vlm_enricher=None) -> WorkflowReport`
  - `load_parsed_session(session_dir) -> ParsedSessionBundle`
  - `validate_parsed_session(session_dir) -> ValidationReport`

### 4.2 可选 VLM 精标插件契约（默认关闭）

- 定义抽象协议 `VLMEnricher.enrich(episode: EpisodeRecord, images: List[Path]) -> Optional[VLMEnrichment]`。
- **调用红线**：仅消费 `review_queue` 中 `needs_vlm_review == true` 的片段，单次会话默认硬上限 `max_vlm_items = 50`（可配置）；API 不可用、超时或未配置密钥时自动降级跳过并保留原始本地解析结果，**绝不阻塞主流程**。

### 4.3 性能与缓存预算（面向 1 小时 / 4,190 帧级实录）

1. **三级去重跳过**：
   - 级 1：同 `captured_t_ms`（采集侧已标记画面未变）直接复用前帧 `FrameStateRecord`；
   - 级 2：按 ROI（`coord_bar`、`quest_tracker`、`dialog_panel`）计算轻量像素哈希/均值差分，未变化 ROI 跳过 OCR 直接复用；
   - 级 3：`--reuse-cache` 开启且输入会话未变更时直接复用已有 `frame_states.jsonl`，改 L2/L3/L4 规则可在 **< 3 秒** 内重跑。
2. **长空档稀疏补采预算**：仅对步间间隔 `>= 5s` 的空档按每 `4s` 步长从 `video.mp4` 抽帧（1 小时录屏 45 段空档预计仅新增 ~200~350 帧），使用 PyAV 按 keyframe seek 读取，避免全量解码 39,789 帧。
3. **端到端耗时实测与预算**：1 小时实录（3,528 关键帧 + 397 补采帧）启用 4 进程时间分段并行 + 前景文字掩膜缓存 + 对话框黄色选项紧裁剪，首次冷跑实测约 `~260s`（受本机 CPU RapidOCR 吞吐限制，已通过 `workers` 可配扩展）；热缓存重跑 L2~L4 实测 **`2.67s`**（`<= 5s` 预算达标，`OCR调用 = 0`）。

---

## 5. 安全、路径与离线测试不变量

1. **只读隔离不变量**：通过 [loader.py](loader.py) 加载原始会话，绝不修改 `parsed/` 以外任何文件；绝不访问 `biz_center/data/` 或实时进程。
2. **路径与 HTML 安全**：所有关键帧引用统一走 `resolve()` + `is_relative_to(session_dir)` 防穿越；`report.html` 所有动态文本（OCR 结果、对话、任务名、文件路径）必须经 `html.escape()` 转义；中文路径读写图像统一走 `np.fromfile` + `cv2.imdecode` / `cv2.imencode` + `Path.write_bytes`。
3. **契约零漂移**：凡修改 `learning_center/parser/schema.py`，必须运行 `export-schema` 刷新 `learning_center/schemas/parser/*.schema.json` 并通过自动化漂移检测。
4. **验收清单 ↔ 离线测试映射**：

| 验收项 | 对应离线测试（已落地） |
| :--- | :--- |
| L1 帧状态提取：遮挡判定（`Alt+W`/`Alt+F`/战斗不误切任务）、`captured_t_ms` 与 ROI 缓存命中、坐标纠错 | `learning_center/tests/test_parser_state_extractor.py` |
| L2 动作归因：`drag` 终/起点双检（滑手点选项重标 `dialog_select`）、云延迟回看 `verify_frame_idx`、噪音过滤 | `learning_center/tests/test_parser_action_grounder.py` |
| L3/L4 分段与汇总：连续对话/寻路/自动战斗空档折叠、多任务主/支线分章、时序众数纠错、`discovered_entities` 与 `review_queue` | `learning_center/tests/test_parser_segmenter_and_workflow.py` |
| 契约与报告安全：Pydantic 模型 ↔ `schemas/parser/*.schema.json` 零漂移、`report.html` XSS 转义、路径穿越拦防、VLM 插件降级兜底 | `learning_center/tests/test_parser_contract_and_report.py` |
| 实机 1 小时回归基准：`20261206_104545_新号升级路线` 端到端 `parse` + `validate-parsed`（PASS：13 章 / 687 环节 / 3,925 帧状态含 397 补采 / Lv.12→35 完整等级轨迹 / 146.7s 自动战斗等全部命中 / 待复核 5 项 / 热重跑 2.67s） | 实机离线验收已通过 |

---

## 6. 演进状态（已落地）

- [x] **Phase A（L1 + L2 核心解析与多级缓存闭环）**：[schema.py](parser/schema.py)、[layout_profile.py](parser/layout_profile.py)、[state_extractor.py](parser/state_extractor.py)、[action_grounder.py](parser/action_grounder.py) + `schemas/parser/*.schema.json` + 单元测试
- [x] **Phase B（L3 + L4 流程折叠、报告渲染与 CLI 接入）**：[episode_segmenter.py](parser/episode_segmenter.py)、[workflow_builder.py](parser/workflow_builder.py)、[report_renderer.py](parser/report_renderer.py)、[pipeline.py](parser/pipeline.py)、[__main__.py](parser/__main__.py) 与 CLI `parse` / `validate-parsed` + 单元测试 + 1 小时实录验收
- [x] **Phase C（可选 VLM 插件契约）**：[vlm_enricher.py](parser/vlm_enricher.py)（默认关闭，仅消费 `review_queue`，含预算上限与降级兜底单测）
