# Воспроизведение результатов статьи

Установите зависимости в отдельном окружении Python 3.12. Для сверки готовых таблиц достаточно зависимостей из корневого файла. Для запуска сетей дополнительно нужны PyTorch и einops из файла в этом каталоге.

## Проверка без обучения

Команды выполняются из корня репозитория.

```bash
python -m pip install -r requirements.txt
python tests/verify.py --data
python tests/review.py
python steelpairs/audit.py
cd steelbreak
python src/verify.py
python src/check_axis.py
python src/field_stats.py
python src/cascade.py
python src/levels_stats.py
```

Последние три команды пересчитывают сводные таблицы. Для повторного обучения и построения рисунков лучше использовать отдельную копию проекта, поскольку команды перезаписывают результаты.

| Раздел статьи | Файлы |
|---|---|
| Таблицы I и II. Две серии по 480 пар | [Первая серия](testsummary.csv), [повторная серия](holdsummary.csv), [план](plan.md) |
| Соединение фрагментов способа В | [Алгоритм](src/link.py), [разорванные линии](results/broken_83.csv), [все решения](../experiments/results/links.csv) |
| Рисунок 4. Покрытие оси одним фрагментом | [Результаты по изображениям](trace_axis.csv), [проверка](src/check_axis.py) |
| Таблица III. Проверка до и после дообучения | [Результаты](real/summary.csv), [разделение фотографий](real/split.csv), [протокол](real/protocol.md) |
| Таблицы IV и V. Выбор порога | [Сводка](real/levels_summary.csv), [сравнение порогов](real/fixed_ceiling.csv), [разности](real/levels_diff.csv) |

В именах файлов `base` обозначает базовый вариант сети, `extreme` соответствует функции потерь L1 из статьи, `pair` соответствует L2. Числа 41, 42 и 43 обозначают три запуска обучения. Веса до дообучения находятся в этом каталоге, после дообучения в [real](real/).

## Фотографии NEU

Из корня репозитория выполните

```bash
python -m pip install -r steelbreak/requirements.txt
python steelpairs/download.py neu
cd steelbreak
python src/inspect_pair.py scratches_113 62 6 61 25 --out case33
python src/point_demo.py
python src/check_points.py
```

Загрузчик сверяет фотографии и маски [NEU_DET_Seg](https://github.com/715215778/Surface-defect-segmentation-of-steel/tree/ad6dcef0a960f7386138c5cb2de3112f15078049/NEU_DET_Seg) с [контрольными суммами](../steelpairs/sources.csv). Из 200 кадров царапин 116 использованы для проверки, 64 для дообучения и 20 для выбора порогов. В примере заданы координаты двух точек в порядке x1, y1, x2, y2 с отсчетом от нуля. Для каждого нового примера укажите свободный каталог вывода.

В файле `SteelBreak_NEU.html` можно просмотреть 231 задание первого запуска. Скрипт проверки заново определяет связность по маскам демонстрации и сверяет ответы с сохраненной таблицей.

Для повторения опыта с дообучением выполните из каталога `steelbreak` после загрузки NEU

```bash
python src/field.py
python src/field_eval.py
python src/field_control.py
python src/field_extra.py
python src/field_stats.py
python src/cascade.py
python src/levels_stats.py
python src/point_demo.py
python src/point_plot.py
```

## Снимки «Северстали»

Источник снимков [Severstal Steel Defect Detection](https://www.kaggle.com/competitions/severstal-steel-defect-detection). Для точного повторения нужны семь исходных копий WebP с именами из столбца `image` [таблицы](../experiments/results/severstal_pixels.csv). Расширение файла добавляется к идентификатору, например `02ba931ee.webp`. Поместите копии в каталог `frames` в корне репозитория. При повторном сжатии исходных JPEG значения яркости и маски могут отличаться.

Из каталога `steelbreak` выполните `python src/review_check.py` и `python src/review_figure.py`. Первая команда повторяет обработку способами А, Б и В и проверяет восстановление связей. Вторая строит рисунок 1. Без локальных фотографий доступны [готовые маски](../experiments/results/masks/) и [рисунок](../figures/severstal.pdf).

## Модельные изображения

Для повторного расчета покрытия оси с сохраненными весами выполните из каталога `steelbreak` команды `python src/trace_axis.py`, `python src/check_axis.py` и `python src/trace_figure.py`.

Для обучения с начала и сравнения методов выполните из этого же каталога

```bash
python src/twin.py 41 42 43
python src/eval_gap.py 41 42 43
python src/confirm.py
python src/control.py
python src/classic.py
python src/short_rf.py
python src/eval_gap.py bg forest
python src/final_stats.py
```

Веса BGCrack загружаются из [experiments/weights](../experiments/weights/). Модель случайного леса создается локально скриптом `short_rf.py`.
