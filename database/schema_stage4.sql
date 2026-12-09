-- Этап 4 (T45, T60): новые таблицы и вью. Применяется ПОСЛЕ schema.sql, schema_snapshots.sql и schema_gold.sql.
-- Новые КОЛОНКИ в старых таблицах (dataset, gender, route, ...) этот файл не добавляет: их добавляет
-- database/stage4_loader.py (apply_stage4), потому что ALTER TABLE ... ADD COLUMN IF NOT EXISTS есть
-- в PostgreSQL, но нет в SQLite, а схема проверяется на обоих.
-- Всё безопасно запускать повторно. Одной командой на чистой базе: py -m database.init_db
--
-- Внешних ключей нет специально (как в schema_gold.sql): файлы приходят от разных людей в разном порядке.

-- Происхождение обученных моделей: чем посчитаны цифры в отчёте.
CREATE TABLE IF NOT EXISTS models (
    model_id      TEXT PRIMARY KEY,
    kind          TEXT NOT NULL CHECK (kind IN ('vanilla', 'siglip_ft', 'multihead')),
    heads         TEXT NOT NULL,                 -- 'color,type,gender'
    train_clips   TEXT,                          -- JSON-список video_id, на которых учили
    n_train       INTEGER CHECK (n_train >= 0),
    weights_path  TEXT,
    trained_at    TEXT,
    metrics       TEXT,                          -- JSON: {"color": {"accuracy": ..., "macro_f1": ...}, "ms_per_crop": ...}
    split_note    TEXT
);

-- Ответы РАЗНЫХ методов по одному человеку лежат рядом: ключ включает method, mode и prompt_variant.
-- snapshot_people остаётся «текущим ответом для чата» (его читают агент и страницы этапа 2).
-- prompt_variant у классификатора пустая строка (в ключе не может быть NULL).
CREATE TABLE IF NOT EXISTS person_predictions (
    video_id        TEXT NOT NULL,
    snapshot_id     TEXT NOT NULL,
    person_idx      INTEGER NOT NULL CHECK (person_idx >= 0),
    method          TEXT NOT NULL,               -- vlm:qwen3-vl-8b-awq, classifier:siglip_ft, ...
    mode            TEXT NOT NULL DEFAULT 'crop',
    prompt_variant  TEXT NOT NULL DEFAULT '',
    dataset         TEXT NOT NULL DEFAULT 'meva' CHECK (dataset IN ('meva', 'kbtu')),
    color           TEXT,
    color_2         TEXT,
    type            TEXT,
    gender          TEXT CHECK (gender IN ('male', 'female', 'unknown')),
    confidence      DOUBLE PRECISION CHECK (confidence BETWEEN 0 AND 1),
    route           TEXT CHECK (route IN ('classifier', 'vlm')),   -- каскад: какой путь выбран
    cls_confidence  DOUBLE PRECISION CHECK (cls_confidence BETWEEN 0 AND 1),
    conf_color      DOUBLE PRECISION CHECK (conf_color BETWEEN 0 AND 1),   -- уверенность по полям (классификатор)
    conf_type       DOUBLE PRECISION CHECK (conf_type BETWEEN 0 AND 1),
    conf_gender     DOUBLE PRECISION CHECK (conf_gender BETWEEN 0 AND 1),
    crop_path       TEXT,
    box             TEXT,                        -- JSON [x1, y1, x2, y2]
    run_id          TEXT,                        -- runs.run_id, если прогон из журнала
    model_id        TEXT,                        -- models.model_id, если отвечал обученный классификатор
    created_at      TEXT,
    PRIMARY KEY (video_id, snapshot_id, person_idx, method, mode, prompt_variant)
);

-- Итоговое решение по кропу там, где разметчики не пришли к большинству (экран «разрешение расхождений», T59).
-- Исходные метки в labels_gold_people НЕ затираются.
CREATE TABLE IF NOT EXISTS gold_people_resolved (
    video_id     TEXT NOT NULL,
    snapshot_id  TEXT NOT NULL,
    person_idx   INTEGER NOT NULL CHECK (person_idx >= 0),
    color        TEXT NOT NULL,
    color_2      TEXT,
    type         TEXT NOT NULL,
    gender       TEXT CHECK (gender IN ('male', 'female', 'unknown')),
    visible      TEXT NOT NULL CHECK (visible IN ('да', 'спиной', 'частично', 'не видно')),
    resolved_by  TEXT NOT NULL,
    resolved_at  TEXT,
    note         TEXT,
    PRIMARY KEY (video_id, snapshot_id, person_idx)
);

-- Gold-лог разыгранного отрезка (T33): что реально происходило, по памяти участников и/или по видео.
-- Формат файла: см. database/stage4_loader.py (load_gold_events). ВРЕМЕННЫЙ: уточнить с Санией до заполнения.
CREATE TABLE IF NOT EXISTS labels_gold_events (
    video_id          TEXT NOT NULL,
    event_id          TEXT NOT NULL,
    dataset           TEXT NOT NULL DEFAULT 'kbtu' CHECK (dataset IN ('meva', 'kbtu')),
    event_type        TEXT NOT NULL,             -- свободный текст: enter, exit, pick_up, sleep, took_foreign_item, ...
    t_start           DOUBLE PRECISION NOT NULL CHECK (t_start >= 0),
    t_end             DOUBLE PRECISION,
    actor_desc        TEXT,                      -- описание человека: роль и одежда, БЕЗ имён
    clothing_color    TEXT,
    clothing_type     TEXT,
    object_desc       TEXT,
    zone_id           TEXT,
    note              TEXT,
    source_of_truth   TEXT NOT NULL DEFAULT 'memory' CHECK (source_of_truth IN ('memory', 'video', 'both')),
    clock_offset_sec  DOUBLE PRECISION,          -- сдвиг часов камеры относительно наших, секунды
    track_id          INTEGER CHECK (track_id >= 0),  -- необязательный, заполним на неделе 2
    PRIMARY KEY (video_id, event_id)
);

-- Заготовки для недели 2-3 (треки и занятость зон). Колонки ПРЕДВАРИТЕЛЬНЫЕ, пока пустые.
CREATE TABLE IF NOT EXISTS tracklets (
    video_id  TEXT NOT NULL,
    track_id  INTEGER NOT NULL,
    dataset   TEXT NOT NULL DEFAULT 'meva' CHECK (dataset IN ('meva', 'kbtu')),
    t_first   DOUBLE PRECISION,
    t_last    DOUBLE PRECISION,
    n_boxes   INTEGER CHECK (n_boxes >= 0),
    PRIMARY KEY (video_id, track_id)
);

CREATE TABLE IF NOT EXISTS occupancy (
    video_id      TEXT NOT NULL,
    zone_id       TEXT NOT NULL,
    t             DOUBLE PRECISION NOT NULL,
    people_count  INTEGER NOT NULL CHECK (people_count >= 0),
    dataset       TEXT NOT NULL DEFAULT 'meva' CHECK (dataset IN ('meva', 'kbtu')),
    PRIMARY KEY (video_id, zone_id, t)
);

CREATE INDEX IF NOT EXISTS idx_pred_method ON person_predictions (method, mode, prompt_variant);
CREATE INDEX IF NOT EXISTS idx_pred_dataset ON person_predictions (dataset, video_id);
CREATE INDEX IF NOT EXISTS idx_gold_events_video ON labels_gold_events (video_id, t_start);

-- Эталон = большинство разметчиков (строго больше половины ответов), решение из gold_people_resolved главнее.
-- Нет большинства и нет решения -> поле NULL (кроп нужно разобрать вручную). n_labelers показывает, сколько людей
-- размечало кроп: при n_labelers = 1 это не «согласие», а один ответ. Вью пересоздаётся при каждом запуске.
DROP VIEW IF EXISTS gold_people_consensus;
CREATE VIEW gold_people_consensus AS
SELECT b.video_id, b.snapshot_id, b.person_idx, b.dataset, b.n_labelers,
       COALESCE(r.color, (SELECT x.color FROM labels_gold_people x
                          WHERE x.video_id = b.video_id AND x.snapshot_id = b.snapshot_id AND x.person_idx = b.person_idx
                          GROUP BY x.color HAVING COUNT(*) * 2 > b.n_labelers
                          ORDER BY COUNT(*) DESC LIMIT 1)) AS color,
       COALESCE(r.type, (SELECT x.type FROM labels_gold_people x
                         WHERE x.video_id = b.video_id AND x.snapshot_id = b.snapshot_id AND x.person_idx = b.person_idx
                         GROUP BY x.type HAVING COUNT(*) * 2 > b.n_labelers
                         ORDER BY COUNT(*) DESC LIMIT 1)) AS type,
       COALESCE(r.visible, (SELECT x.visible FROM labels_gold_people x
                            WHERE x.video_id = b.video_id AND x.snapshot_id = b.snapshot_id AND x.person_idx = b.person_idx
                            GROUP BY x.visible HAVING COUNT(*) * 2 > b.n_labelers
                            ORDER BY COUNT(*) DESC LIMIT 1)) AS visible,
       COALESCE(r.gender, (SELECT x.gender FROM labels_gold_people x
                           WHERE x.video_id = b.video_id AND x.snapshot_id = b.snapshot_id AND x.person_idx = b.person_idx
                             AND x.gender IS NOT NULL
                           GROUP BY x.gender
                           HAVING COUNT(*) * 2 > (SELECT COUNT(*) FROM labels_gold_people y
                                                  WHERE y.video_id = b.video_id AND y.snapshot_id = b.snapshot_id
                                                    AND y.person_idx = b.person_idx AND y.gender IS NOT NULL)
                           ORDER BY COUNT(*) DESC LIMIT 1)) AS gender,
       CASE WHEN r.video_id IS NULL THEN 'majority' ELSE 'resolved' END AS source
FROM (SELECT video_id, snapshot_id, person_idx, MIN(dataset) AS dataset, COUNT(*) AS n_labelers
      FROM labels_gold_people GROUP BY video_id, snapshot_id, person_idx) b
LEFT JOIN gold_people_resolved r
       ON r.video_id = b.video_id AND r.snapshot_id = b.snapshot_id AND r.person_idx = b.person_idx;