# VectorBest

Прототип системы контроля качества этикеток: детекция этикетки, проверка штрих-кода,
OCR надписи и выявление дефектов печати через PaDiM.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .\.venv\Scripts\Activate.ps1  # Windows PowerShell

pip install -r requirements.txt --extra-index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
```

Дополнительно нужен установленный Tesseract OCR (для `pytesseract`).
`requirements_notorch.txt` — тот же список без `torch`, `torchvision` и `torchaudio`
(если PyTorch ставится отдельно под другую версию CUDA или CPU).

## Структура

- `datasets/` — изображения и разметка.
- `models/` — веса YOLO и PaDiM (в Git не хранятся, см. ниже).
- `src/` — этапы пайплайна.
- `app/` — FastAPI и веб-интерфейс.
- `tools/` — обучение, подготовка данных и тесты.
- `config.yaml` — пути к весам и порогам PaDiM (`models/...`).

## Модели

Веса (`*.pt`, `*.ckpt`) исключены через `.gitignore`; в репозитории хранится только
`models/MANIFEST.txt` (SHA-256, первые 16 символов, размер и путь каждого файла).
Файлы нужно положить в `models/` с сохранением структуры (`models/padim/`, `models/*.pt`),
затем проверить целостность:

```powershell
powershell -File tools\verify_models.ps1
```

Ожидаемый результат: `Problems: 0`. Значения по умолчанию в `src/` и `config.yaml`
указывают на `models/`, папки `runs/` и `results/` для запуска не нужны
(они нужны только для обучения и оценки).

## Ограничения

- Порог PaDiM для `tmb_35` не проверен на реальном браке: оценка ниже порога даёт
  `ОК`, выше порога — `Проверить`, но не `Брак`.
- Для `tmb_15` кадр без значка IVD (`37_1_png`) остаётся ниже порога при всех трёх seed,
  так как PaDiM слабо реагирует на мелкие элементы, а оценки хороших кадров с плохой
  съёмкой выше оценки этого кадра.