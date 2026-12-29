"""Настройки агента из переменных окружения (см. configs/agent.example.env)."""
import contextlib
import contextvars
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "http://localhost:11434/v1"


def llm_base_url():
    return os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)


def llm_model():
    return os.environ.get("LLM_MODEL", "")


def llm_max_tokens():
    """Лимит токенов ответа модели. Модели с «размышлением» тратят часть на рассуждения, 512 им мало."""
    try:
        return max(64, int(os.environ.get("LLM_MAX_TOKENS", "1536")))
    except ValueError:
        return 1536


def llm_timeout():
    """Сколько секунд ждать ответ модели (LLM_TIMEOUT). Локальной модели на CPU с длинным промптом 120 с бывает мало."""
    try:
        return max(10.0, float(os.environ.get("LLM_TIMEOUT", "120")))
    except ValueError:
        return 120.0


def default_video_id():
    """Видео по умолчанию, когда в архиве несколько видео, а в вопросе видео не названо (env DEFAULT_VIDEO_ID)."""
    return os.environ.get("DEFAULT_VIDEO_ID", "").strip() or None


def clothing_source():
    """Откуда агент берёт одежду людей (env CLOTHING_SOURCE): auto (классификатор, если для видео есть его ответы в
    person_predictions, иначе VLM-описания срезов), classifier (только классификатор) или vlm (как раньше)."""
    v = os.environ.get("CLOTHING_SOURCE", "auto").strip().lower()
    return v if v in ("auto", "classifier", "vlm") else "auto"


QUICK, DEEP = "quick", "deep"
_ANSWER_MODE = contextvars.ContextVar("answer_mode", default=None)


def answer_mode():
    """Режим, выбранный в интерфейсе: quick, deep или None (тогда источник одежды задаёт CLOTHING_SOURCE)."""
    return _ANSWER_MODE.get()


@contextlib.contextmanager
def use_answer_mode(mode):
    """Режим на время одного вопроса. Не переменная окружения: она общая для всех открытых вкладок интерфейса."""
    token = _ANSWER_MODE.set(mode if mode in (QUICK, DEEP) else None)
    try:
        yield
    finally:
        _ANSWER_MODE.reset(token)


def default_answer_mode():
    """С чего начинает переключатель: CLOTHING_SOURCE=vlm это Deep, остальное Quick."""
    return DEEP if clothing_source() == "vlm" else QUICK


def deep_method():
    """Метод из person_predictions для режима Deep (env DEEP_METHOD). По умолчанию Qwen3.5-9B, вариант E: он же в
    results/final_table.md. Это готовые ответы VLM по всем кропам, а не каскад."""
    return os.environ.get("DEEP_METHOD", "").strip() or "vlm:qwen3.5-9b-e"


def classifier_method():
    """Какой метод из person_predictions считается ответом классификатора (env CLS_METHOD). По умолчанию SigLIP
    separate (cls:siglip_ft), как решила Сания; baseline ResNet18 это cls:vanilla. Окончательный выбор после каскада."""
    return os.environ.get("CLS_METHOD", "").strip() or "cls:siglip_ft"


def classifier_min_conf():
    """Порог уверенности (env CLS_MIN_CONF, 0..1, по умолчанию 0.5): ниже него классификатору не верим и отвечаем
    «не уверен». Предварительный, уточним по таблице «точность выше и ниже порога» от Сании."""
    try:
        return min(1.0, max(0.0, float(os.environ.get("CLS_MIN_CONF", "0.5"))))
    except ValueError:
        return 0.5


def llm_api_key():
    return os.environ.get("LLM_API_KEY", "EMPTY")


def clips_root():
    """Папка, относительно которой читаются clip_path из базы."""
    return Path(os.environ.get("CLIPS_ROOT", str(ROOT))).resolve()


def embedder_from_env():
    """EMBEDDER=hashing включает тестовый эмбеддер (только демо). Иначе None:
    search_descriptions сам загрузит BGE-M3."""
    if os.environ.get("EMBEDDER", "").strip().lower() == "hashing":
        from database.embeddings import HashingEmbedder
        return HashingEmbedder()
    return None