# 学习与示教素材中心规则（`learning_center/`）

修改采集、事件监听、落盘格式或后处理前，先读 [控制文档](DESIGN.md) 与 [输出标准](OUTPUT_SPEC.md)，并遵循根目录 [治理纲领](../AGENTS.md)。

## 强约束红线

1. **宿主机只读边界**：仅在宿主机抓无影客户端窗口（`stream_viewer.exe`）与监听落在该窗口内的键鼠事件；严禁进入无影云电脑内部部署程序，严禁向无影窗口发送任何输入控制指令。
2. **与 `biz_center` 完全隔离**：严禁读写 `biz_center/data/`、`twins.db` 或修改 `biz_center/` 运行态；坐标系保持对齐 `1024×768` 游戏客户区即可。
3. **非阻塞与隐私安全**：
   - `WH_MOUSE_LL` / `WH_KEYBOARD_LL` 回调内禁止磁盘 I/O 或图像编码（仅入内存队列并立即 `CallNextHookEx`）。
   - 非目标窗口、被遮挡窗口与暂停态下的键鼠输入必须严格丢弃。
   - 原始大素材 `learning_center/sessions/` 保持在 `.gitignore` 内，严禁提交到 Git。
4. **输出契约同步不变量**：改动 [schema.py](schema.py) 必须同步执行 `python -m learning_center.recorder.cli export-schema` 更新 [schemas/](schemas/) 并同步 [OUTPUT_SPEC.md](OUTPUT_SPEC.md)；破坏性字段变更（L2）须递增 `SCHEMA_VERSION` 并先经人工确认。
5. **交付前必跑**：
   - `python -m pytest -q learning_center/tests tests/test_agy_governance.py`
