# Проєкт: Очищення EMG сигналів від шуму

Порівняльне дослідження кількох методів деноізингу: класичні DSP, wavelet-based, та LLM-based.

## 📋 Структура проекту

```
.
├── data/
│   ├── raw/                  # Вхідні файли датасету (*.txt)
│   └── processed/            # Оброблені пари (reference.npy, noisy.npy, meta.json)
├── results/
│   ├── tables/               # CSV таблиці метаданих
│   ├── plots/                # Графіки для аналізу
│   └── llm_io/               # Структура input/output для LLM методів
├── notebooks/                # Jupyter notebooks для експериментів
├── src/                       # Модулі Python
│   ├── config.py             # Конфіг: шляхи, константи
│   ├── data_loader.py        # 0.1-0.3: імпорт та аналіз
│   ├── data_processor.py      # 0.4-0.5: таблиці та спарювання
│   └── utils.py              # 0.6-0.9: візуалізація, нормалізація
└── step_0_data_preparation.py # Головний скрипт для Кроку 0
```

## ⚡ Швидкий старт (5 хвилин)

### 1️⃣ Встановлення (2 хв)

```bash
cd e:\курсач\python
python check_and_install_requirements.py
```

Якщо виникнуть проблеми → див. розділ "Встановлення" нижче.

### 2️⃣ Перевірка модулів (1 хв)

```bash
python test_modules.py
```

Повинні побачити: "✓ ВСІ ТЕСТИ ПРОЙШЛИ УСПІШНО!"

### 3️⃣ Завантажити датасет (за межами скрипту)

**Де взяти:**
- Mendeley Data: https://data.mendeley.com/datasets/qhszs4qfbs/1
- Розпакуйте в папку: `data/raw/`

**Файли мають бути названі:** `patientNumber_sessionNumber_electrodeName.txt` або `.mat`
- Приклад: `001_01_F2.txt`, `001_01_REF.mat`

**Підтримувані формати:**
- `.txt` — текстовий формат з числами
- `.mat` — MATLAB бінарний формат (потрібна SciPy)

### 4️⃣ Запустити Крок 0 (2 хв)

```bash
python step_0_data_preparation.py
```

**Що зробиться automatically:**
- ✓ Прочитає всі .txt файли
- ✓ Побудує таблиці `records.csv` та `pairs.csv`
- ✓ Спарює noisy↔reference
- ✓ Розділить на pilot/dev/test
- ✓ Створить графіки для перевірки

**Очікуваний результат:**
```
results/
├── tables/
│   ├── records.csv      (всі записи)
│   ├── pairs.csv        (спарені пари)
│   ├── pilot_pairs.csv  (5 пар для тестування)
│   ├── dev_pairs.csv    (10 пар для розробки)
│   └── test_pairs.csv   (20 пар для фінального тестування)
├── plots/
│   ├── pair_id_001_visualization.png
│   └── ... (5 графіків)
└── llm_io/
    └── pair_id_001/
        └── ... (структура для LLM)
```

## 📥 Встановлення

### Передумови

- **Python** ≥ 3.9 встановлено
- **pip** встановлено

Перевірте:
```bash
python --version
pip --version
```

### Варіант 1: Автоматична інсталяція (РЕКОМЕНДУЄТЬСЯ)

```bash
cd e:\курсач\python
python check_and_install_requirements.py
```

Скрипт сам:
1. Перевірить наявність пакетів
2. Встановить відсутні
3. Дасть звіт про стан

### Варіант 2: Ручна інсталяція через pip

```bash
cd e:\курсач\python
pip install -r requirements.txt
```

### Варіант 3: Крок за кроком

#### Обов'язкові пакети:
```bash
pip install numpy pandas matplotlib scipy scikit-learn pywavelets
```

#### Опціональні (для LLM методів):
```bash
pip install openai python-dotenv requests
```

#### Для Jupyter notebooks:
```bash
pip install jupyter jupyterlab ipykernel
```

### Списки пакетів

Обов'язкові:
- numpy
- pandas
- matplotlib
- scipy
- scikit-learn
- pywavelets

Опціональні:
- openai
- python-dotenv
- requests
- jupyter
- jupyterlab
- ipykernel

## 🗺️ Дорожна карта проєкту

### Структура роботи

```
┌─────────────────────────────────────────────────────────────────┐
│                    EMG SIGNAL DENOISING PROJECT                 │
│                    (Очищення EMG від шуму)                       │
└─────────────────────────────────────────────────────────────────┘

КРОК 0: ПІДГОТОВКА ДАНИХ [✓ ГОТОВО]
│
├─ 0.1: Завантажити датасет SimEMG
├─ 0.2: Аналізувати формат файлів
├─ 0.3: Написати скрипт імпорту
├─ 0.4: Побудувати таблицю records.csv
├─ 0.5: Побудувати спарювання noisy↔reference
├─ 0.6: Візуалізувати 5 пар
├─ 0.7: Вибрати підмножини (pilot/dev/test)
├─ 0.8: Стандартизовано зберегти
└─ 0.9: Нормалізува́ти сигнали

          ↓

МЕТОДИ ОЧИЩЕННЯ [ЧЕ РОЗРОБЛЯЮТЬСЯ]

├─ МЕТОД 1: Класичний лінійний DSP
│   ├─ Wiener filter
│   ├─ LMS adaptive filter
│   ├─ Bandpass filter
│   └─ Evaluation
│
├─ МЕТОД 2: Wavelet-based DSP
│   ├─ Discrete Wavelet Transform (DWT)
│   ├─ Wavelet denoising (shrinkage)
│   ├─ PCA on wavelet coeffs
│   └─ Evaluation
│
├─ МЕТОД 3a: LLM Direct Denoising
│   ├─ Prompt engineering
│   ├─ Direct inference
│   └─ Evaluation
│
├─ МЕТОД 3b: LLM Two-Step Reasoning
│   ├─ Step 1: Analyze noise characteristics
│   ├─ Step 2: Apply denoising strategy
│   └─ Evaluation
│
└─ МЕТОД 3c: LLM-Guided DSP
    ├─ LLM proposes strategy
    ├─ DSP executes
    └─ Evaluation
```

## 📋 РЕЗЮМЕ: ЩО БУЛО РЕАЛІЗОВАНО

### ✅ ЗАВЕРШЕНО: КРОК 0 (Підготовка даних)

Повністю розроблена та задокументована система для підготовки EMG датасету.

#### 📁 Структура проєкту

ПАПКИ:
  ✓ data/raw/                  — вхідні .txt файли датасету
  ✓ data/processed/            — оброблені пари (reference.npy, noisy.npy)
  ✓ results/tables/            — CSV таблиці метаданих
  ✓ results/plots/             — графіки для перевірки
  ✓ results/llm_io/            — структура для LLM методів
  ✓ notebooks/                 — місце для Jupyter експериментів
  ✓ src/                       — модулі Python

МОДУЛІ (в src/):
  ✓ config.py                  — конфіг: шляхи, параметри, константи
  ✓ data_loader.py             — функції 0.1-0.3 (імпорт, аналіз)
  ✓ data_processor.py           — функції 0.4-0.5 (таблиці, спарювання)
  ✓ utils.py                    — функції 0.6-0.9 (візуал., нормалізація)

СКРИПТИ:
  ✓ step_0_data_preparation.py — ГОЛОВНИЙ скрипт Кроку 0
  ✓ check_and_install_requirements.py — автоматична інсталяція
  ✓ test_modules.py             — тестування модулів

ДОКУМЕНТАЦІЯ:
  ✓ README.md                   — детальна глава про КРОК 0
  ✓ INSTALL.md                  — встановлення залежностей
  ✓ QUICKSTART.md               — швидкий старт (5 хв)
  ✓ ROADMAP.md                  — дорожна карта проєкту
  ✓ requirements.txt            — список pip залежностей

#### 🎯 ФУНКЦІОНАЛЬНІСТЬ

##### Крок 0.1-0.3: Імпорт та аналіз

✓ load_signal_from_txt()      — завантажити .npy масив з .txt
✓ load_signal_from_mat()      — завантажити .npy масив з .mat (НОВЕ)
✓ analyze_txt_file()          — перевірити формат .txt файлу
✓ analyze_mat_file()          — перевірити формат .mat файлу (НОВЕ)
✓ parse_filename()            — витягти метаданих з імена (.txt/.mat)
✓ import_all_signals()        — завантажити всі файли папки (.txt + .mat)
✓ validate_signal()           — перевірити сигнал на помилки

##### Крок 0.4-0.5: Таблиці та спарювання

✓ build_records_table()       — таблиця records.csv
✓ build_pairs_table()         — таблиця pairs.csv
✓ classify_record()           — класифікувати reference/noisy
✓ pair_records()              — спарювати записи

##### Крок 0.6-0.7: Візуалізація та підмножини

✓ plot_signal_comparison()    — графіки порівняння
✓ select_subsets()            — вибрати pilot/dev/test підмножини
✓ save_subsets_to_csv()       — зберегти підмножини у CSV

##### Крок 0.8-0.9: Збереження та нормалізація

✓ save_processed_pairs()      — зберегти у стандартизованому форматі
✓ normalize_signal()          — нормалізувати сигнали
✓ denormalize_signal()        — денормалізувати сигнали

## 📊 КРОК 0: Детально

### 0.1 — Завантаження датасету
**Що робить:** Читає .txt та .mat файли, завантажує сигнали у NumPy массивы.
```python
from src.data_loader import import_all_signals

all_signals = import_all_signals()
# Результат: {filename: {signal, metadata, format_info}, ...}
```

**Підтримувані формати:**
- **.txt файли:** Текстовий формат з числами (як оригінально)
- **.mat файли:** MATLAB бінарний формат (нове) — потребує SciPy

**Структура імен файлів:**
- Старий формат: `001_01_F2.txt`
- Новий формат: `P1_1_Ag-AgCl.mat`

Для .mat файлів потрібна бібліотека SciPy.

### 0.2 — Аналіз формату
**Що робить:** Перевіряє: кількість колонок, наявність заголовка, тип даних, довжину.
```python
from src.data_loader import analyze_txt_file

info = analyze_txt_file(Path("data/raw/001_01_F2.txt"))
# {n_columns, dtype, n_lines_data, issues, ...}
```

### 0.3 — Парсинг метаданих
**Що робить:** Розбирає ім'я файлу → (subject_id, recording_id, electrode_position).

### 0.4 — Таблиця records.csv
**Результат:**
| file_name | subject_id | recording_id | electrode_position | n_samples | duration_sec | mean | std | min | max | amplitude |
|-----------|-----------|--------------|-------------------|-----------|-----------|------|-----|-----|-----|-----------|
| 001_01_F2.txt | 001 | 01 | F2 | 15000 | 30 | -2.3 | 45.2 | -150 | 200 | 200.1 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

### 0.5 — Таблиця pairs.csv
**Результат:** Спарені пари (reference, noisy)
| pair_id | subject_id | recording_id | reference_file | noisy_file | electrode_position | n_samples_reference | n_samples_noisy |
|---------|----------|------------|----------------|-----------|-------------------|--------|--------|
| 001_01_0 | 001 | 01 | 001_01_REF.txt | 001_01_F1.txt | F1 | 15000 | 15000 |

**Важливо!** Критерій спарювання базується на електродах. За замовчуванням:
- "reference" → файли з "ref" у імені
- Решта → "noisy"

Якщо у вашому датасеті інша схема, відредагуйте функцію `classify_record()` у [src/data_processor.py](src/data_processor.py#L30).

### 0.6 — Візуалізація
**Результат:** 5 випадкових графіків у `results/plots/`:
- Верхній субграфік: Reference сигнал
- Середній: Noisy сигнал
- Нижній: Оцінка шуму = Noisy − Reference

### 0.7 — Підмножини для роботи
**Результат:** Три CSV файли:
- `pilot_pairs.csv` — 5 пар для debug коду
- `dev_pairs.csv` — 10 пар для розробки методів
- `test_pairs.csv` — 20 пар для фінального оцінювання

### 0.8 — Стандартизоване збереження
**Формат для DSP методів:**
```
data/processed/
├── pair_id_001/
│   ├── reference.npy    # shape=(N,)
│   ├── noisy.npy        # shape=(N,)
│   └── meta.json        # {subject_id, recording_id, ...}
├── pair_id_002/
│   └── ...
```

**Формат для LLM методів:**
```
results/llm_io/
├── pair_id_001/
│   ├── chunk_001_input.json      # {noisy_signal, reference_signal}
│   ├── chunk_001_prompt.txt      # Завдання для LLM
│   ├── chunk_001_output.json     # Шаблон результату
│   ├── chunk_002_input.json
│   └── ...
├── pair_id_002/
│   └── ...
```

### 0.9 — Нормалізація
**Два методи:**
1. **max_abs** (за замовчуванням): `signal / max(|signal|)` → [-1, 1]
2. **z_score**: `(signal - mean) / std` → приблизно [-3, 3]

Для LLM рекомендується **max_abs**.

```python
from src.utils import normalize_signal, denormalize_signal

signal_norm = normalize_signal(signal, method="max_abs")
signal_restored = denormalize_signal(signal_norm, signal, method="max_abs")
```

## 🔧 Налаштування

### Редагування конфігу
Відкрийте [src/config.py](src/config.py):

```python
# Параметри датасету
SAMPLING_RATE = 500        # Hz
DURATION_SEC = 30
EXPECTED_SAMPLES = 15000

# Кількість пар у підмножинах
N_PILOT = 5
N_DEV = 10
N_TEST = 20

# Метод нормалізації
NORMALIZATION_METHOD = "max_abs"  # або "z_score"
```

### Зміна критерію спарювання (0.5)
Якщо у вашому датасеті система кодування електродів інша:

Відкрийте [src/data_processor.py](src/data_processor.py#L30) та змініть функцію `classify_record()`:

```python
def classify_record(electrode_pos: str) -> str:
    # Приклад: якщо "REF" означає reference
    if "REF" in str(electrode_pos).upper():
        return "reference"
    
    # Або: якщо перший символ означає тип
    if str(electrode_pos).startswith("R"):
        return "reference"
    
    return "noisy"
```

Потім повторно запустіть скрипт.

## ✅ Перевірка результатів

Після запуску `step_0_data_preparation.py` мають виникнути:

```bash
results/tables/
├── records.csv         # > 0 записів?
├── pairs.csv          # > 0 пар?
├── pilot_pairs.csv    # 5 пар
├── dev_pairs.csv      # 10 пар
└── test_pairs.csv     # 20 пар

results/plots/
├── pair_id_001_visualization.png
├── pair_id_002_visualization.png
└── ... (5 файлів)

data/processed/
└── pair_id_001/
    ├── reference.npy
    ├── noisy.npy
    └── meta.json
```

⚠️ **Якщо файлів мало:**
1. Перевірте кількість .txt файлів у `data/raw/`
2. Перевірте формат імен файлів (повинно містити `_`)
3. Перевірте критерій спарювання в функції `classify_record()`

## 📝 Наступні кроки

Після завершення Кроку 0 ви готові до вибору методу очищення:

- **Метод 1:** Класичний лінійний DSP (bandpass + Savitzky–Golay smoothing) — реалізовано у `src/method1_linear_dsp.py`
- **Метод 2:** Wavelet-based (дискретне вейвлет-перетворення)
- **Метод 3a:** LLM direct denoising (`src/method3a_llm_direct.py`)
- **Метод 3b:** LLM two-step reasoning
- **Метод 3c:** LLM-guided DSP

Для кожного методу є відповідний скрипт (або notebook). Наприклад, щоб запустити
Метод 3a на pilot-підмножині у режимі dry-run (без виклику OpenAI API):

```bash
python src/method3a_llm_direct.py --subset pilot --out-dir results/method3a_pilot \
  --dry-run --save-llm-io --max-chunks 5
```

А щоб зробити порівняння за метриками між Методом 1 та Методом 3a:

1) Запустіть Метод 1 у режимі evaluation (fixed параметри) та збережіть per-pair метрики:

```bash
python src/method1_linear_dsp.py --subset dev --out-dir results/method1_dev \
  --highcuts 45 --sg-windows 5 --lowcut 0.5 --eval
```

Це згенерує файл `results/method1_dev/metrics_per_pair.csv`.

2) Виконайте Метод 3a (dry-run або з реальним LLM) на тому ж підмножині:

```bash
python src/method3a_llm_direct.py --subset dev --out-dir results/method3a_dev \
  --dry-run --save-llm-io --max-chunks 5
```

3) Запустіть порівняння (Method 3a має прапорець `--compare-with`):

```bash
python src/method3a_llm_direct.py --subset dev --out-dir results/method3a_dev \
  --compare-with results/method1_dev/metrics_per_pair.csv
```

Після цього у `results/method3a_dev/` будуть:
- `comparison.csv` із метриками двох методів на тих же парах
- `comparison_rmse.png` — scatter plot порівняння RMSE

Щоб виконати порівняння на інших підмножинах, просто змініть `--subset` і шляхи.

## 🔍 Трублшутинг

| Проблема | Рішення |
|----------|---------|
| Немає файлів у `data/raw/` | Завантажте датасет з Mendeley та розпакуйте |
| `No pairs found` | Перевірте критерій спарювання у `classify_record()` |
| Занадто мало записів | Перевірте, чи всі файли мають правильну назву |
| Деякі файли помилкові | Див. `records.csv`: амплітуда дуже мала або велика |
| LLM папки порожні | За замовчуванням заповнюються лише для pilot+dev (5+10) |

## 📚 Посилання

- **SimEMG Dataset:** https://data.mendeley.com/datasets/qhszs4qfbs/1
- **NumPy Docs:** https://numpy.org/doc/stable/
- **Pandas Docs:** https://pandas.pydata.org/docs/
- **Matplotlib Docs:** https://matplotlib.org/stable/

---

**Автор:** [Ваше ім'я]  
**Дата:** 2026  
**Версія:** 0.1-beta
