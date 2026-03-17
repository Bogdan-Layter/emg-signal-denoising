"""
Конфігурація проєкту — параметри датасету та шляхи до папок.
"""

from pathlib import Path

# Базові шляхи
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_PLOTS = PROJECT_ROOT / "results" / "plots"
RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"
RESULTS_LLM_IO = PROJECT_ROOT / "results" / "llm_io"
NOTEBOOKS = PROJECT_ROOT / "notebooks"

# Параметри датасету (SimEMG)
SAMPLING_RATE = 500  # Hz
DURATION_SEC = 30  # очікуваний час запису в секундах
EXPECTED_SAMPLES = SAMPLING_RATE * DURATION_SEC  # ~15000
AMPLITUDE_RESOLUTION = 200  # samples per mV

# Ключові файли метаданих
RECORDS_CSV = RESULTS_TABLES / "records.csv"
PAIRS_CSV = RESULTS_TABLES / "pairs.csv"
PILOT_PAIRS_CSV = RESULTS_TABLES / "pilot_pairs.csv"
DEV_PAIRS_CSV = RESULTS_TABLES / "dev_pairs.csv"
TEST_PAIRS_CSV = RESULTS_TABLES / "test_pairs.csv"

# Підмножини для роботи
N_PILOT = 5
N_DEV = 10
N_TEST = 20

# Нормалізація
NORMALIZATION_METHOD = "max_abs"  # "max_abs" або "z_score"
EXPECTED_NORM_RANGE = (-1.0, 1.0)

print(f"✓ Конфіг завантажено. Root: {PROJECT_ROOT}")
