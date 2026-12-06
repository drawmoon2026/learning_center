@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title HAF learning_center - 无影云示教素材录制工具

:: 切换到 HAF 根目录（learning_center 的上一级）
pushd "%~dp0.."

cls
echo ============================================================================
echo   HAF learning_center - 无影云宿主机示教素材录制工具
echo ============================================================================
echo.
echo   [录制中热键]
echo     * Ctrl+Shift+F9  : 暂停 / 继续（输账号密码前按一下）
echo     * Ctrl+Shift+F8  : 插入章节书签
echo     * Ctrl+Shift+F10 : 安全停止并封口视频（或在终端按 Ctrl+C）
echo.
echo   [录完自动产出]（位于 learning_center\sessions\^<时间戳^>_^<任务名^>\）
echo     * video.mp4 + frames.jsonl + events.jsonl + keyframes\*.png
echo     * 自动生成 steps.jsonl 与 timeline.html（双击查看点击红圈与前后帧对照）
echo.
echo   [如需校验输出是否合标]
echo     python -m learning_center.recorder.cli validate learning_center\sessions\^<会话目录名^>
echo ============================================================================
echo.

echo [1/2] 正在检测宿主机可见的无影云客户端窗口...
python -X utf8 -m learning_center.recorder.cli list-windows
echo.

echo [2/2] 请输入本次录制参数（直接回车使用默认值）：
set "TASK="
set /p "TASK=  任务标签（例如 抓鬼 / 山河画境，默认 日常录制）: "
if "!TASK!"=="" set "TASK=日常录制"

set "NOTE="
set /p "NOTE=  会话备注（可选，直接回车跳过）: "

set "CROP="
set /p "CROP=  裁剪模式（回车默认 game=1024x768纯游戏区，输入 wuying=整无影窗）: "
if "!CROP!"=="" set "CROP=game"

set "WIN_TITLE="
set /p "WIN_TITLE=  无影窗口标题（仅开1个无影窗直接回车自动选中）: "

echo.
echo 即将启动录制... 请切回无影云窗口开始正常操作。
echo （停止请按 Ctrl+Shift+F10 或在本窗口按 Ctrl+C）
echo.

if "!WIN_TITLE!"=="" (
    if "!NOTE!"=="" (
        python -X utf8 -m learning_center.recorder.cli record --task "!TASK!" --crop "!CROP!"
    ) else (
        python -X utf8 -m learning_center.recorder.cli record --task "!TASK!" --crop "!CROP!" --note "!NOTE!"
    )
) else (
    if "!NOTE!"=="" (
        python -X utf8 -m learning_center.recorder.cli record --window "!WIN_TITLE!" --task "!TASK!" --crop "!CROP!"
    ) else (
        python -X utf8 -m learning_center.recorder.cli record --window "!WIN_TITLE!" --task "!TASK!" --crop "!CROP!" --note "!NOTE!"
    )
)

echo.
echo ============================================================================
echo   如需校验本次或任意会话输出是否合标，可运行：
echo     python -m learning_center.recorder.cli validate learning_center\sessions\^<会话目录名^>
echo ============================================================================
echo.
popd
pause
endlocal
