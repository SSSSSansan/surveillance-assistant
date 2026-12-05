#!/usr/bin/env bash
# V2: cpatonn/Qwen3-VL-8B-Instruct-AWQ-4bit  (имя для клиента: qwen3-vl-8b-awq)
# Использование: bash serve_v2_qwen3vl8b_awq.sh [--print] [--gpu-memory-utilization 0.50]
#   --print  только показать команду и кэши, ничего не запускать.
# Перед запуском: bash check_gpu.sh. Одна модель за раз. Веса AWQ 4-bit: 7.2 GiB по логу vLLM.
# Значения по умолчанию = финальная конфигурация этапа 3 (docs/stage3_vlm_results.md, разделы 2, 3 и 8; проверено на сервере 25.11.2026).
# Любое значение можно переопределить переменной окружения: VLM_REPO, VLM_SERVED, MAX_LEN, GPU_UTIL, MAX_NUM_SEQS, MAX_BATCHED, MM_KWARGS, LIMIT_IMAGES.
# Финал: max-model-len 4096, max-num-batched-tokens 2048, max-num-seqs 4, gpu-memory-utilization 0.50, image=1,
# картинка до 2.36 млн пикселей (mm-processor-kwargs).
# Прогон C (few-shot, 4 картинки на запрос) шёл с другим запуском: LIMIT_IMAGES=4 MAX_BATCHED=4096 bash serve_v2_qwen3vl8b_awq.sh
# значения по умолчанию этой модели: задаются ДО source, чтобы _serve_common.sh их не перезаписал
GPU_UTIL="${GPU_UTIL:-0.50}"; MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"; MAX_BATCHED="${MAX_BATCHED:-2048}"
MM_KWARGS="${MM_KWARGS:-{\"size\": {\"shortest_edge\": 65536, \"longest_edge\": 2359296}}}"
source "$(dirname "$0")/_serve_common.sh"
serve_main cpatonn/Qwen3-VL-8B-Instruct-AWQ-4bit qwen3-vl-8b-awq 4096 "$@"
