@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

rem =============================================================================
rem 钻井领域大模型 LoRA/QLoRA 训练批处理脚本（Windows + CUDA）
rem =============================================================================
rem 用法：
rem   train\run_training.bat [config_yaml]
rem 示例：
rem   train\run_training.bat train\qwen_lora_sft.yaml
rem =============================================================================

set "SCRIPT_DIR=%~dp0"
set "PROJECT_DIR=%SCRIPT_DIR%.."
set "CONFIG_FILE=%~1"

if "%CONFIG_FILE%"=="" set "CONFIG_FILE=%SCRIPT_DIR%qwen_lora_sft.yaml"

echo [train] 项目目录: %PROJECT_DIR%
echo [train] 训练配置: %CONFIG_FILE%

rem 1. 部署 LLaMA-Factory 并注册数据集
python "%PROJECT_DIR%\train\setup_llamafactory.py" --install
if errorlevel 1 (
    echo [train] 部署失败，请检查网络与 pip 环境。
    exit /b 1
)

rem 2. 启动训练
set "LLF_DIR=%PROJECT_DIR%\LLaMA-Factory"
cd /d "%LLF_DIR%"

where llamafactory-cli >nul 2>nul
if %errorlevel%==0 (
    llamafactory-cli train "%CONFIG_FILE%"
) else (
    echo [train] 未找到 llamafactory-cli，使用 python -m llamafactory.cli 启动 ...
    python -m llamafactory.cli train "%CONFIG_FILE%"
)

echo [train] 训练完成，输出目录见配置中的 output_dir。
pause
