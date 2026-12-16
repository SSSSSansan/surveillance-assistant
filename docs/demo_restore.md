# Восстановление демо (T78)

Одна страница: как поднять демо этапа 5 на другой машине из дампа, без GPU и без запуска моделей зрения.
Ответы агента берутся из базы. Нужна только локальная LLM для чата (Ollama).

## Что нужно иметь

| Что | Где лежит | В git? |
|---|---|---|
| Дамп базы `surveillance_demo` | `kbtu_local/demo_dump_16dec.sql` | нет (данные КБТУ), передаётся лично |
| Кадры срезов MEVA | `frames/sn_*.jpg` | да |
| Клипы событий MEVA (23 шт.) | `clips/cv_*.mp4` | нет, у команды (архив `clips.zip`) |
| Кадры срезов КБТУ (лица закрыты) | `kbtu_local/handoff/snapshots_anon/`, `kbtu_local/handoff/snapshots_anon_2/` | нет, только лично |
| Клипы кандидатов КБТУ (22 шт.) | `kbtu_local/stage5_scene_a_run01/clips/` | нет, только лично |

Пути к кадрам и клипам записаны в базе относительно корня репозитория. Папки кладём ровно по этим путям,
иначе UI покажет ответ без картинки. Данные КБТУ не публикуем и не пересылаем в общие чаты.

## 1. Окружение

PostgreSQL 16, Python 3.12, Ollama. Из корня репозитория:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. База из дампа

```powershell
createdb -U postgres surveillance_demo
psql -U postgres -d surveillance_demo -q -f kbtu_local/demo_dump_16dec.sql
```

Если `createdb` не находится, добавить в PATH `C:\Program Files\PostgreSQL\16\bin`.

Проверка (числа на 16.12.2026):

```powershell
psql -U postgres -d surveillance_demo -c "select dataset, method, count(*) from person_predictions group by 1,2 order by 1,2" -c "select video_id, count(*) from events group by 1" -c "select video_id, count(*) from snapshots group by 1"
```

Ожидается: предсказания `cls:*` и `vlm:qwen3.5-9b-e` — по 303 строки на метод для MEVA и по 129 для КБТУ; события — 169 (MEVA) и 171
(`D01_20261119140519_s0_e600`); срезы — 11 (MEVA), 17 и 26 (два видео КБТУ).

## 3. Модель для чата

```powershell
ollama pull qwen2.5:7b
ollama create qwen2.5-7b-32k -f kbtu_local/Modelfile
```

`kbtu_local/Modelfile` — две строки: `FROM qwen2.5:7b` и `PARAMETER num_ctx 32768`.

## 4. Переменные и запуск

```powershell
$env:DATABASE_URL = "postgresql://postgres:<пароль>@localhost:5432/surveillance_demo"
$env:LLM_BASE_URL = "http://localhost:11434/v1"; $env:LLM_MODEL = "qwen2.5-7b-32k"; $env:LLM_TIMEOUT = "300"
$env:CLOTHING_SOURCE = "vlm"
py -m streamlit run agent/app.py
```

В Connection settings выбрать **PostgreSQL (DATABASE_URL)**. Пароль в файлы и в чат не пишем.
`CLOTHING_SOURCE=vlm` — основной режим для одежды на демо; `auto` показывает классификатор с ответами «не уверен».

## 5. Проверочные вопросы (сценарий демо)

| Вопрос | Ожидаемый ответ |
|---|---|
| Был ли кто-то в красной одежде на видео 2018-03-15.15-00-00.15-05-00.school.G421.r13? | Да, срезы 60–300 с, кадры |
| Был ли кто-то в коричневом свитере на видео D01_20261119140519_s0_e600? | Да, 90 и 210 с, кадры с закрытыми лицами |
| Сколько людей было на 90 секунде на видео 2018-03-15.15-00-00.15-05-00.school.G421.r13? | 13, кадр |
| Сколько раз люди входили на видео D01_20261119140519_s0_e600? | 6 (по gold 4 — пример ошибки CV) |
| Были ли моменты взятия или оставления предмета у стола table_2 на видео D01_20261119140519_s0_e600? | Подтверждённых не найдено, 8 кандидатов не проверены VLM |
| Какая сегодня погода? | Ответить нельзя: в базе нет этих данных |

Полный набор с ожидаемыми ответами из gold: `eval/t47_questions.csv`.

## Если что-то не работает

| Симптом | Причина и что делать |
|---|---|
| Ответ без кадра или клипа | нет папки по пути из таблицы выше; `CLIPS_ROOT` должен указывать на корень репозитория (по умолчанию так) |
| «Не удалось получить данные из архива» | база не подключена или нет `DATABASE_URL` в этом окне терминала |
| Долгий ответ или таймаут | 7B-модель на CPU; увеличить `LLM_TIMEOUT`; запасной вариант — запись удачного прогона |
| Ответ по другому видео | в вопросе не указан `video_id`; в базе несколько видео, называть видео явно |

Запасной вариант на встрече: запись экрана удачного прогона (только MEVA, без кадров КБТУ).
