# Эталон (gold standard)

Поля совпадают с будущими таблицами `labels_gold_people` / `labels_gold_frames` (их делает Айгерим).

## gold_people.csv — одежда по кропам (по одной строке на человека и разметчика)
| поле | значение |
|---|---|
| video_id, snapshot_id, person_idx | ключ кропа; person_idx = индекс рамки в `boxes` среза |
| color, color_2 | цвет верха из словаря: 13 цветов + unknown (red, orange, yellow, green, blue, purple, pink, brown, black, white, gray, beige, multicolor); color_2 пустой или другой цвет, не равный color |
| type | тип верха из словаря: 11 типов + unknown (sweater, hoodie, t-shirt, shirt, jacket, coat, dress, pants_only, vest, uniform, other) |
| visible | `да` / `спиной` / `частично` / `не видно` |
| box_h | высота рамки в пикселях |
| labeler | имя разметчика |

Словарь задан в `vlm/describe_snapshot.py` (`COLORS`, `TYPES`). В реальной разметке этапа 3 не встретились `yellow` и `dress`.

Все 303 кропа этапа 3 размечены всеми тремя разметчиками независимо (Aigerim, Aray, Saniya). Несколько строк с одним ключом = разные разметчики.
Итог для бенчмарка = большинство голосов по полю; ничья = поле не оценивается (идёт в отчёт как «спорные»).

## gold_frames.csv — счёт людей на кадре
`video_id, snapshot_id, true_people_count, labeler`. Правило: человек считается, если видны голова и часть торса
(даже перекрытого); люди в дверях и на краю кадра считаются; отражения и фото на стенах нет.

## Файлы
- `gold_people.csv`, `gold_frames.csv` — шаблоны формата (строка заголовков), их читают по умолчанию `eval.agreement`,
  `eval.bench_clothing`, `eval.bench_count`.
- Настоящий эталон этапа 3: одежда — `eval/gold_real/gold_people_{aigerim,aray,saniya}.csv` (по 303 кропа),
  счёт людей — `eval/gold/gold_frames_{Aigerim,aray,saniya}.csv` (22 кадра; у Aray пока без чисел).
- `synthetic/` — ТЕСТОВЫЕ фикстуры (`video_id = synthetic_video`, разметчики `synth_*`), сгенерированы
  `make_synthetic.py` случайно. Они нужны только для проверки кода. Цифры по ним НЕ имеют отношения к реальным данным.
