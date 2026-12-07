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

## Модели для сравнения

| Модель | Выход | Запуск в проекте |
|---|---|---|
| MediaPipe Pose Landmarker Full | 33 ориентира тела, координаты на изображении и оценка видимости | MediaPipe Tasks, CPU |
| Ultralytics YOLO11n-pose | 17 точек COCO, двумерные координаты и уверенность каждой точки | ONNX через OpenCV DNN, CPU |

Для первого сравнения выбран один человек в кадре и 12 общих точек тела — левое и правое плечо, локоть, запястье, тазобедренный сустав, колено и голеностоп. Для каждого метода сравниваем координаты на исходном кадре с ручной разметкой. Показатель видимости MediaPipe и уверенность YOLO имеют разный смысл. Если модуль будет выбирать между моделями по этим значениям, пороги нужно проверить для каждой модели отдельно.

MediaPipe сначала находит человека, затем уточняет положение ориентиров. YOLO выдаёт рамку человека и его суставы за один проход сети. Это позволяет проверить гипотезу, что модели теряют разные точки при перекрытиях. [Описание MediaPipe и схема точек](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) · [Модели YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Точки COCO и формат результата YOLO](https://docs.ultralytics.com/tasks/pose/)

### Веса

У MediaPipe используется официальный файл Google. Для YOLO взят готовый ONNX-экспорт весов Ultralytics с входом 640 × 480. В ссылке закреплена ревизия экспорта. [Исходные веса YOLO11](https://huggingface.co/Ultralytics/YOLO11) · [Экспорт и параметры преобразования](https://huggingface.co/unileon-robotics/YOLO11-ONNX/tree/0e2a3f195ae62a25bc038ee9665b8e4ac5b98793)

Выполни команды из корня проекта.

```bash
mkdir -p weights
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o weights/pose_landmarker_full.task
curl -fL https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/0e2a3f195ae62a25bc038ee9665b8e4ac5b98793/yolo11n-pose.onnx -o weights/yolo11n-pose.onnx

echo "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1  weights/pose_landmarker_full.task" | sha256sum -c -
echo "84159992482a6011cea95f352180cdef6088808c11872a823e2f2a868a31d0b9  weights/yolo11n-pose.onnx" | sha256sum -c -
```

### Проверка установки на одном кадре

Пример загружает открытый тестовый кадр MediaPipe с одним человеком и проверяет выход обеих моделей. Результат служит проверкой установки. Качество и скорость на собственных видео предстоит измерить отдельно.

```bash
curl -fL https://storage.googleapis.com/mediapipe-assets/pose.jpg -o /tmp/mediapipe-pose.jpg
python -I - <<'PYTHON'
import cv2
import numpy as np
from mediapipe import Image, tasks

image_path = "/tmp/mediapipe-pose.jpg"
options = tasks.vision.PoseLandmarkerOptions(
    base_options=tasks.BaseOptions(model_asset_path="weights/pose_landmarker_full.task")
)
with tasks.vision.PoseLandmarker.create_from_options(options) as model:
    result = model.detect(Image.create_from_file(image_path))
    assert len(result.pose_landmarks) == 1 and len(result.pose_landmarks[0]) == 33
    print("MediaPipe, точек:", len(result.pose_landmarks[0]))

image = cv2.imread(image_path)
params = cv2.dnn.Image2BlobParams()
params.size = (640, 480)
params.scalefactor = (1 / 255,) * 4
params.swapRB = True
params.paddingmode = cv2.dnn.DNN_PMODE_LETTERBOX
params.borderValue = (114,) * 4

net = cv2.dnn.readNetFromONNX("weights/yolo11n-pose.onnx")
net.setInput(cv2.dnn.blobFromImageWithParams(image, params))
candidates = net.forward()[0].T
person = candidates[candidates[:, 4].argmax()]
assert person[4] > 0.5
points = person[5:].reshape(17, 3)
assert np.isfinite(points).all()
print("YOLO11n-pose, точек:", len(points))
PYTHON
```

При проверке на Linux x86-64 с Python 3.11.16 получено 33 точки MediaPipe и 17 точек YOLO. Флаг `-I` позволяет повторить проверку и в терминале, где ROS добавляет свои пакеты через `PYTHONPATH`.
