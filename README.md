# HAF `learning_center` — 无影云宿主机示教素材中心

在**宿主机侧**无侵入录制操作无影云客户端窗口（`stream_viewer.exe`）的「纯净 `1024×768` 游戏画面 + 对齐键鼠操作流」，一套原始素材同时服务**近期任务线/日常规则拆解**与**后期行为学习（Behavior Cloning）**。

## 核心文档（AGY 四层治理入口）

- 局部强约束规则：[AGENTS.md](AGENTS.md)
- 架构与契约控制文档：[DESIGN.md](DESIGN.md)
- 标准化输出契约（`schema_version = 1`）：[OUTPUT_SPEC.md](OUTPUT_SPEC.md)
- 离线四层语义解析契约（`parser_schema_version = 1`）：[PARSER_SPEC.md](PARSER_SPEC.md)
- 机器可读 JSON Schema：[schemas/](schemas/)

## 快速使用（在 HAF 工作区根目录执行）

- **一键启动（推荐）**：直接双击 [start_record.bat](start_record.bat)，按提示输入任务标签即可开录（界面自带热键、产物目录与合标校验命令提示）。

```powershell
# 1. 列出宿主机当前可见的无影云客户端窗口
python -m learning_center.recorder.cli list-windows

# 2. 开始录制（默认自动锚定 1024x768 纯游戏区，15 FPS，H.264）
python -m learning_center.recorder.cli record --task 抓鬼测试 --note "首条示教"

# 3. 校验已录制会话是否严格符合 OUTPUT_SPEC.md
python -m learning_center.recorder.cli validate learning_center/sessions/<session_id>

# 4. 离线重新生成 steps.jsonl 与可视化 timeline.html
python -m learning_center.recorder.cli digest learning_center/sessions/<session_id>

# 5. 离线运行四层语义解析（生成 <session_id>/parsed/ 下的 workflow.md、report.html 等）并校验
python -m learning_center.recorder.cli parse learning_center/sessions/<session_id>
python -m learning_center.recorder.cli validate-parsed learning_center/sessions/<session_id>
```

默认热键：`Ctrl+Shift+F9` 暂停/继续 · `Ctrl+Shift+F8` 书签打点 · `Ctrl+Shift+F10` 安全停止并封口视频。

## 下游 Python 调用

```python
from learning_center import load_session, validate_session

report = validate_session("learning_center/sessions/<session_id>")
assert report.ok, report.errors

bundle = load_session("learning_center/sessions/<session_id>")
for sample in bundle.iter_action_samples():
    print(sample.step.summary, sample.pre_image, sample.post_image)
```

## 离线测试

```powershell
python -m pytest -q learning_center/tests
```
