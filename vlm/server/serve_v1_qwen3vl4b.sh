#!/usr/bin/env bash
# V1: cpatonn/Qwen3-VL-4B-Instruct-AWQ-4bit  (имя для клиента: qwen3-vl-4b-awq)
# Использование: bash serve_v1_qwen3vl4b.sh [--print] [--gpu-memory-utilization 0.48]
#   --print  только показать команду и кэши, ничего не запускать.
# Перед запуском: bash check_gpu.sh. Одна модель за раз. Веса AWQ 4-bit: 4.26 GiB по логу vLLM.
# Значения по умолчанию = финальная конфигурация этапа 3 (docs/stage3_vlm_results.md, разделы 2, 3 и 8; проверено на сервере 25.11.2026).
# Любое значение можно переопределить переменной окружения: VLM_REPO, VLM_SERVED, MAX_LEN, GPU_UTIL, MAX_NUM_SEQS, MAX_BATCHED, MM_KWARGS, LIMIT_IMAGES.
# V1: baseline этапа 2. ИЗМЕРЕНО на сервере: Qwen3-VL-4B в bf16 (Qwen/Qwen3-VL-4B-Instruct) требует ~11,5 ГиБ на старт,
# а на общей карте свободно 11,38 ГиБ: в bf16 НЕ ВЛЕЗАЕТ, поэтому по умолчанию 4-битные AWQ-веса.
# Финал: max-model-len 8192, max-num-batched-tokens 8192, max-num-seqs 8, gpu-memory-utilization 0.48, image=1.
source "$(dirname "$0")/_serve_common.sh"
serve_main cpatonn/Qwen3-VL-4B-Instruct-AWQ-4bit qwen3-vl-4b-awq 8192 "$@"
