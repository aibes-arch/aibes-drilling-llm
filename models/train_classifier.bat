@echo off
chcp 65001 >nul
rem =============================================================================
rem 钻井工况结构化数据分类模型训练脚本（Windows）
rem =============================================================================

set "SCRIPT_DIR=%~dp0"
set "PROJECT_DIR=%SCRIPT_DIR%.."
set "MODEL_TYPE=%~1"
if "%MODEL_TYPE%"=="" set "MODEL_TYPE=random_forest"

cd /d "%PROJECT_DIR%"
python models\operation_classifier.py --model-type %MODEL_TYPE% --n-samples 10000

echo [train_classifier] 模型训练完成，保存在 models\saved\
pause
