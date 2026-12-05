#!/usr/bin/env bash
# V3: cyankiwi/Qwen3.5-4B-AWQ-4bit  (имя для клиента: qwen3.5-4b-awq)
# Использование: bash serve_v3_qwen35_4b.sh [--print] [--gpu-memory-utilization 0.50]
#   --print  только показать команду и кэши, ничего не запускать.
# Перед запуском: bash check_gpu.sh. Одна модель за раз. Веса AWQ 4-bit: 3.83 GiB по логу vLLM.
# Значения по умолчанию = финальная конфигурация этапа 3 (docs/stage3_vlm_results.md, разделы 2, 3 и 8; проверено на сервере 25.11.2026).
# Любое значение можно переопределить переменной окружения: VLM_REPO, VLM_SERVED, MAX_LEN, GPU_UTIL, MAX_NUM_SEQS, MAX_BATCHED, MM_KWARGS, LIMIT_IMAGES.
# Финал: max-model-len 4096, max-num-batched-tokens 2048, max-num-seqs 4, gpu-memory-utilization 0.50, image=1,
# картинка до 2.36 млн пикселей (mm-processor-kwargs). Не обновляй общий venv.
# Thinking выключаем в клиенте: run_predictions.py ... --disable-thinking (так шли все прогоны этапа 3).
# значения по умолчанию этой модели: задаются ДО source, чтобы _serve_common.sh их не перезаписал
GPU_UTIL="${GPU_UTIL:-0.50}"; MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"; MAX_BATCHED="${MAX_BATCHED:-2048}"
MM_KWARGS="${MM_KWARGS:-{\"size\": {\"shortest_edge\": 65536, \"longest_edge\": 2359296}}}"
source "$(dirname "$0")/_serve_common.sh"
serve_main cyankiwi/Qwen3.5-4B-AWQ-4bit qwen3.5-4b-awq 4096 "$@"
