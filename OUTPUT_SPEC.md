# `learning_center` 素材输出标准（OUTPUT_SPEC · `schema_version = 1`）

> **用途**：定义每次示教录制会话的唯一数据契约，供后续**任务线/日常规则拆解**、**VLM/AI 自动分析**、**`biz_center` 标定数据生成**及**后期行为学习（Behavior Cloning）数据集构建**直接调用。  
> **机器可读 Schema**：见 [schemas/](schemas/)（由 [schema.py](schema.py) 生成，严禁手改）。  
> **标准读取/校验入口**：优先调用 [loader.py](loader.py)（`load_session` / `validate_session` / `iter_action_samples`），避免业务侧散落手写 JSONL 解析。

---

## 1. 会话目录结构规范

每次录制生成独立目录：`learning_center/sessions/<YYYYMMDD_HHMMSS>_<task_slug>/`

```text
<session_id>/
├── meta.json               # [必需] 会话全局元数据、坐标系参数、热键与统计汇总
├── video.mp4               # [必需] 连续视频流（H.264 yuv420p, +faststart, 默认 15 FPS）
├── frames.jsonl            # [必需] 逐帧单调时间索引（与 video.mp4 第 frame_idx 帧 1:1 对齐）
├── events.jsonl            # [必需] 原始键鼠与状态事件流（供行为学习与离线重聚合）
├── keyframes/              # [必需] 关键交互前后关键帧（默认高清 WebP q=90 按帧号去重 `f_<frame_idx:06d>.webp`，兼容 `.png`）
├── steps.jsonl             # [衍生] 离线聚合后的高层语义步骤流（cli digest 生成）
└── timeline.html           # [衍生] 自包含分页可视化审阅页（点击红圈 + Pre/Post 对照 + 步骤跳转）
```

---

## 2. 坐标系与时间轴不变量

1. **统一单调时钟 `t_ms`**：
   - `frames.jsonl`、`events.jsonl`、`steps.jsonl` 共用同一会话启动单调时钟 `start_mono_ns`，全部以非负整数毫秒 `t_ms` 表示。
   - `frames.jsonl` 的 `frame_idx` 严格从 `0` 开始连续递增（`0, 1, 2, ...`），与 `video.mp4` 解码序号一一对应。
2. **双坐标系映射**：
   - `wuying_xy: [wx, wy]`：宿主机物理像素下（Per-Monitor DPI Aware v2）相对无影客户端窗口客户区左上角 `(0, 0)` 的坐标。
   - `game_xy: [gx, gy]`：按当前 `roi = [rx, ry, rw, rh]` 换算至标准 **`1024×768` 游戏客户区坐标系**（左上角 `(0, 0)`，右下角 `(1023, 767)`），**与 `biz_center` 坐标系 100% 一致**。
   - `in_game: bool`：仅当 `0 <= gx < 1024` 且 `0 <= gy < 768` 时为 `true`；点在无影桌面或游戏边框外时为 `false`（坐标仍保留）。
3. **图像与路径规范**：
   - `keyframes/` 内所有相对路径均使用 POSIX 正斜杠（默认按帧号去重命名 `keyframes/f_<frame_idx:06d>.webp`，也兼容历史 `keyframes/<seq:06d>_pre.png` / `_post.png`），严禁绝对路径或 `..` 穿越。
   - 默认采用 `keyframe_format = "webp"`、`keyframe_quality = 90`（单小时会话关键帧约 `350~500 MB`），需无损图时可通过 `--keyframe-format png` 切换。
   - `video.mp4` 在 `crop_mode == "game"` 时固定为 `1024×768` 纯净游戏画面（`cursor_capture=False`，无本机双光标遮挡）；在 `crop_mode == "wuying"` 且客户区宽高为奇数时，右侧/底部自动补 1px 黑边满足 H.264 偶数尺寸要求（不影响 `wuying_xy` 原点）。

---

## 3. 各文件字段契约

### 3.1 `meta.json`（Schema: [session_meta.schema.json](schemas/session_meta.schema.json)）

```json
{
  "schema_version": 1,
  "session_id": "20261206_103000_zhua_gui",
  "task_tag": "zhua_gui",
  "note": "长安领任务到抓完第1只鬼",
  "started_at_iso": "2026-12-06T10:30:00+08:00",
  "ended_at_iso": "2026-12-06T10:35:12+08:00",
  "window_title": "黄金款Plus",
  "window_hwnd": 197432,
  "window_client_size": [1920, 1009],
  "crop_mode": "game",
  "video_size": [1024, 768],
  "fps": 15,
  "video_codec": "h264",
  "keyframe_format": "webp",
  "keyframe_quality": 90,
  "post_keyframe_delay_ms": 350,
  "initial_game_roi": [348, 116, 1024, 768],
  "anchor_confidence": 0.9612,
  "hotkeys": {
    "pause": "ctrl+shift+f9",
    "bookmark": "ctrl+shift+f8",
    "stop": "ctrl+shift+f10"
  },
  "stats": {
    "duration_ms": 312000,
    "frame_count": 4680,
    "event_count": 1824,
    "keyframe_count": 310,
    "dropped_moves": 4120,
    "dropped_frames": 0,
    "bookmark_count": 3
  }
}
```

### 3.2 `frames.jsonl`（Schema: [frame_record.schema.json](schemas/frame_record.schema.json)）

每行 1 帧，与 `video.mp4` 逐帧对应（`captured_t_ms` 为 WGC 画面实际到达宿主机的单调毫秒时刻，便于区分静止复用帧与真实画面变化时刻）：

```json
{"frame_idx": 0, "t_ms": 0, "wall_ts": 1796524200.123, "captured_t_ms": 0, "roi": [348, 116, 1024, 768]}
```

### 3.3 `events.jsonl`（Schema: [input_event.schema.json](schemas/input_event.schema.json)）

每行 1 条原子事件，`seq` 从 `0` 严格递增；`null` 字段省略（`exclude_none=True`）：

| `type` | 触发时机与语义 | 关键帧规则 |
| :--- | :--- | :--- |
| `mouse_move` | 鼠标移动（最小间隔 `20ms` 且位移 `>= 2px`） | 不截关键帧 |
| `mouse_down` | 鼠标按下（`button: left\|right\|middle`） | 异步保存 `<seq>_pre.png`（事件瞬间帧） |
| `mouse_up` | 鼠标抬起 | 异步保存 `<seq>_post.png`（动作后 `post_keyframe_delay_ms`） |
| `mouse_wheel` | 滚轮滚动（`delta`: 正=向上，负=向下） | 不截关键帧 |
| `key_down` | 非重复按键按下（`vk`、`key`、`mods`） | 非修饰键同时保存 `_pre.png` 与 `_post.png` |
| `key_up` | 按键抬起 | 不截关键帧 |
| `bookmark` | 用户按 `Ctrl+Shift+F8` 打章节书签 | 保存 `<seq>_pre.png` |
| `roi_update` | 游戏窗口在无影内被拖动后自动重锚定 | 不截关键帧，记录新 `roi` 与 `confidence` |
| `pause` / `resume` / `window_lost` / `window_restored` | 录制状态切换标记 | 不截关键帧 |

示例：
```json
{"seq": 12, "t_ms": 4520, "frame_idx": 67, "type": "mouse_down", "wuying_xy": [842, 456], "game_xy": [494, 340], "in_game": true, "button": "left", "mods": [], "pre_keyframe": "keyframes/000012_pre.png"}
{"seq": 13, "t_ms": 4585, "frame_idx": 68, "type": "mouse_up", "wuying_xy": [842, 456], "game_xy": [494, 340], "in_game": true, "button": "left", "mods": [], "post_keyframe": "keyframes/000013_post.png"}
```

### 3.4 `steps.jsonl`（Schema: [step_record.schema.json](schemas/step_record.schema.json)）

由 `action_aggregator.py` 离线聚合生成，供任务线梳理、LLM/VLM 规则提取与标注复用：

| `type` | 聚合规则 | 关键字段 |
| :--- | :--- | :--- |
| `click` | `mouse_down` + `mouse_up`（位移 `< 28px` 或按住 `< 120ms`） | `button`, `game_xy`, `in_game`, `pre_keyframe`, `post_keyframe` |
| `double_click` | 两次同键 `click` 间隔 `<= 380ms` 且距离 `<= 10px` | `count=2`, 首击 `pre_keyframe` + 末击 `post_keyframe` |
| `drag` | `mouse_down` + `mouse_up` 位移 `>= 28px` 且按住 `>= 120ms` | `game_xy`（起点）, `end_game_xy`（终点） |
| `scroll` | 同方向滚轮间隔 `<= 400ms` 合并 | `delta`（累加值）, `count` |
| `hotkey` | 带修饰键的按键（如 `alt+e`） | `key`, `keys: ["alt", "e"]`, `pre_keyframe`, `post_keyframe` |
| `key_press` | 单键（如 `tab`、`f9`） | `key`, `keys`, `pre_keyframe`, `post_keyframe` |
| `bookmark` / `state` | 书签或暂停/断窗/ROI 变更节点 | `label` |

---

## 4. 下游调用与校验示例

### 4.1 校验录制产物是否符合标准
```powershell
python -m learning_center.recorder.cli validate learning_center/sessions/<session_id>
```

### 4.2 Python 下游读取（任务线提取 / 行为学习导出）
```python
from learning_center import load_session, validate_session

report = validate_session("learning_center/sessions/20261206_103000_zhua_gui")
assert report.ok, report.errors

bundle = load_session("learning_center/sessions/20261206_103000_zhua_gui")

# 1) 近期：提取 (动作前图, 动作, 动作后图) 及精确关键帧时间戳，供 AI / 人工拆解任务线
for sample in bundle.iter_action_samples(include_types=("click", "double_click", "drag", "hotkey", "key_press")):
    print(sample.step.step_idx, sample.step.summary, sample.pre_t_ms, sample.post_t_ms, sample.pre_image, sample.post_image)

# 2) 后期：按 15 FPS -> 5 FPS (1:3) 对齐 biz_center 决策频率切行为学习序列
sampled_frames = bundle.frames[::3]  # 5 FPS
```

---

## 5. 版本演进与兼容性约定

- **兼容变更（保持 `schema_version = 1`）**：仅允许向现有模型追加带默认值的可选字段，不得修改已有字段名、类型或坐标系语义；改动 [schema.py](schema.py) 后必须同步运行 `python -m learning_center.recorder.cli export-schema` 并通过 `test_output_spec_and_loader.py` 漂移检测。
- **破坏性变更**：必须递增 `SCHEMA_VERSION`（`1 -> 2`），同步更新本文档与 [DESIGN.md](DESIGN.md)（属 L2 演进，须先人工确认）。
