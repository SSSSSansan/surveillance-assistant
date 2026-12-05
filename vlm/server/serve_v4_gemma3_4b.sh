#!/usr/bin/env bash
# V4: RedHatAI/gemma-3-4b-it-quantized.w4a16  (имя для клиента: gemma3-4b-w4a16)
# Использование: bash serve_v4_gemma3_4b.sh [--print] [--gpu-memory-utilization 0.48]
#   --print  только показать команду и кэши, ничего не запускать.
# Перед запуском: bash check_gpu.sh. Одна модель за раз. Веса GPTQ W4A16: 4.18 GiB по логу vLLM.
# Значения по умолчанию = финальная конфигурация этапа 3 (docs/stage3_vlm_results.md, разделы 2, 3 и 8; проверено на сервере 25.11.2026).
# Любое значение можно переопределить переменной окружения: VLM_REPO, VLM_SERVED, MAX_LEN, GPU_UTIL, MAX_NUM_SEQS, MAX_BATCHED, MM_KWARGS, LIMIT_IMAGES.
# Финал: max-model-len 4096, max-num-batched-tokens 4096, max-num-seqs 4, gpu-memory-utilization 0.48, image=1,
# без mm-processor-kwargs (Gemma сама сжимает кадр до 896×896).
# Gemma закрыта лицензией (gated): прими лицензию на сайте Hugging Face и войди САМА: huggingface-cli login
# (токен вводишь только ты, никому его не передавай; он сохранится в HF_HOME=~/work/hf_cache).
# значения по умолчанию этой модели: задаются ДО source, чтобы _serve_common.sh их не перезаписал
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
source "$(dirname "$0")/_serve_common.sh"
serve_main RedHatAI/gemma-3-4b-it-quantized.w4a16 gemma3-4b-w4a16 4096 "$@"
