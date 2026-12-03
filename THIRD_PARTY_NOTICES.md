# Стороннее открытое ПО и модели (Open Source Notices)

В проекте используются перечисленные ниже открытые библиотеки, модели и инструменты сборки. Полные тексты соответствующих лицензий распространяются вместе с их пакетами или доступны по официальным ссылкам.

## Python и десктопная версия

| Компонент | Назначение в проекте | Лицензия | Источник |
| --- | --- | --- | --- |
| **Ultralytics (YOLOv8n + ByteTrack)** | Детекция фигур класса `person` (COCO) и межкадровый трекинг объектов | `AGPL-3.0` | https://github.com/ultralytics/ultralytics |
| **OpenCV (`opencv-python`)** | Даунскейлинг и пикселизация в ОЗУ, `phaseCorrelate`, фильтрация света и морфология фона | `Apache-2.0` | https://github.com/opencv/opencv-python |
| **PyAV (`av`) / FFmpeg** | Потоковое декодирование видеофайлов из памяти (`BytesIO`) без сохранения на диск | `BSD-3-Clause` (PyAV) / `LGPL-2.1+` или `GPL` (FFmpeg) | https://github.com/PyAV-Org/PyAV |
| **Streamlit** | Локальный веб-интерфейс и панель настройки параметров | `Apache-2.0` | https://github.com/streamlit/streamlit |
| **NumPy** | Векторная обработка матриц кадров и гистограмм | `BSD-3-Clause` | https://github.com/numpy/numpy |
| **Pandas** | Табличное представление журнала аномалий и статистика актов | `BSD-3-Clause` | https://github.com/pandas-dev/pandas |
| **lap** | Линейное назначение треков (Linear Assignment Problem) для ByteTrack | `BSD-2-Clause` | https://github.com/gatagat/lap |
| **PyInstaller** | Упаковка автономных сборок под Windows (`.exe`) и macOS (`.app`) | `GPLv2-or-later` (с bootloader-исключением) | https://github.com/pyinstaller/pyinstaller |

## Мобильная версия (`mobile/`)

| Компонент | Назначение в проекте | Лицензия | Источник |
| --- | --- | --- | --- |
| **ONNX Runtime Web (`onnxruntime-web`)** | Офлайн-инференс экспортированной модели `yolov8n.onnx` в WebView | `MIT` | https://github.com/microsoft/onnxruntime |
| **Capacitor (`@capacitor/core`, `cli`, `android`, `ios`)** | Нативный контейнер Android APK и iOS IPA с доступом к камере | `MIT` | https://github.com/ionic-team/capacitor |

## Замечания по моделям и данным

- Веса `yolov8n.pt` (и конвертируемый локально `yolov8n.onnx`) относятся к проекту Ultralytics YOLOv8 (предобучены на открытом датасете **COCO**, лицензия аннотаций `CC BY 4.0`).
- Все видеокадры, буферы фоновой калибровки и гистограммы внешнего вида существуют только в оперативной памяти процесса и уничтожаются при остановке мониторинга или закрытии вкладки/приложения.
