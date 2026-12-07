# Исследование повышения устойчивости оценки движений человека по видео с использованием нескольких моделей оценки позы

Курсовая работа по машинному обучению в робототехнике. Автор — Максим Юрьевич Нарубин.

## Цель

Проверить, помогает ли совместное использование нескольких моделей точнее определять положение суставов человека на видео при смене ракурса, частичном перекрытии тела и изменении расстояния до камеры.

Базовые модели и предложенный метод сравниваются на одних и тех же кадрах собственных видеозаписей. Критерии сравнения — ошибка положения размеченных точек, доля пропусков и время обработки кадра.

## Разработка

Для каждого этапа создаём ветку `feature/...` от `develop`. Завершённый этап вливаем обратно в `develop`. Первую рабочую версию выпускаем слиянием `develop` в `main`.

## Окружение

Для установки на Linux x86-64 с Miniconda выполни команды из корня репозитория.

```bash
conda create --prefix ./.conda-env python=3.11 pip
conda activate ./.conda-env
python -I -m pip install -r requirements.txt
python -I -m pip check
```

Исходные видеозаписи хранятся локально в `data/raw/`, скачанные веса — в `weights/`.


## Базовая модель

MediaPipe Pose Landmarker Full возвращает 33 ориентира тела. Для сравнения с ручной разметкой используем координаты в плоскости изображения. [Описание модели и схема точек](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)

Скачать проверенную версию весов из корня проекта:

```bash
mkdir -p weights
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o weights/pose_landmarker_full.task
echo "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1  weights/pose_landmarker_full.task" | sha256sum -c -
```

Проверить модель можно на открытом тестовом кадре. Это техническая проверка перед сбором собственных видео.

```bash
curl -fL https://storage.googleapis.com/mediapipe-assets/pose.jpg -o /tmp/mediapipe-pose.jpg
python -I - <<'PYTHON'
from mediapipe import Image, tasks

options = tasks.vision.PoseLandmarkerOptions(
    base_options=tasks.BaseOptions(model_asset_path="weights/pose_landmarker_full.task")
)
with tasks.vision.PoseLandmarker.create_from_options(options) as model:
    image = Image.create_from_file("/tmp/mediapipe-pose.jpg")
    result = model.detect(image)
    print([len(pose) for pose in result.pose_landmarks])
PYTHON
```

В проверенном окружении модель вывела `[33]` на CPU. Флаг `-I` позволяет повторить проверку и в терминале, где ROS добавляет свои пакеты через `PYTHONPATH`.
