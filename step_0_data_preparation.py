"""
КРОК 0: Підготовка даних — повна конвеєр.

Запуск: python step_0_data_preparation.py

Експортує:
- data/processed/*/reference.npy, noisy.npy, meta.json
- results/tables/records.csv, pairs.csv, pilot_pairs.csv, dev_pairs.csv, test_pairs.csv
- results/plots/*.png (випадкові 5 пар)
- results/llm_io/*/*.json (структура для LLM)
"""

import sys
from pathlib import Path

# Додати src/ до PATH
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

import numpy as np
from config import (
    DATA_RAW, DATA_PROCESSED, RESULTS_PLOTS, RESULTS_TABLES, RESULTS_LLM_IO,
    N_PILOT, N_DEV, N_TEST
)
from data_loader import import_all_signals, validate_signal
from data_processor import save_records_and_pairs
from utils import (
    visualize_pair, save_pair_processed, save_pair_for_llm,
    normalize_signal, denormalize_signal, select_subsets
)


def step_0_full_pipeline():
    """
    Запустити всі 9 підкроків Кроку 0.
    """
    
    print("=" * 80)
    print("КРОК 0: ПІДГОТОВКА ДАНИХ — повна конвеєр")
    print("=" * 80)
    
    # ========== 0.1-0.3: Імпорт ==========
    print("\n[0.1-0.3] Завантаження та аналіз файлів...")
    all_signals = import_all_signals(DATA_RAW)
    
    if not all_signals:
        print("\n⚠ Немає файлів для обробки! Перевірте папку data/raw/")
        print(f"Очікуємо файли тут: {DATA_RAW}")
        print("\nПроцес можна продовжити, коли датасет буде готовий.")
        return
    
    # Валідація
    print("\n[Валідація сигналів]")
    for fname, sig_data in list(all_signals.items())[:5]:  # перших 5
        issues = validate_signal(sig_data["signal"], fname)
        if issues:
            print(f"  ⚠ {fname}: {', '.join(issues)}")
    
    # ========== 0.4-0.5: Таблиці та спарювання ==========
    print("\n[0.4-0.5] Побудова таблиць та спарювання...")
    
    RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    records_df, pairs_df = save_records_and_pairs(all_signals, RESULTS_TABLES)
    
    if len(pairs_df) == 0:
        print("\n⚠ Не вдалось знайти пари (reference, noisy)")
        print("Перевірте: чи правильні електроди закодовані в іменах файлів?")
        print("Див. КРОК 0.5 та електроди у вихідних файлах.")
        return
    
    # ========== 0.6: Візуалізація ==========
    print("\n[0.6] Візуалізація перших 5 пар...")
    
    RESULTS_PLOTS.mkdir(parents=True, exist_ok=True)
    
    sample_pairs = pairs_df.sample(min(5, len(pairs_df)), random_state=42)
    viz_count = 0
    
    for _, pair_row in sample_pairs.iterrows():
        try:
            ref_file = pair_row["reference_file"]
            noi_file = pair_row["noisy_file"]
            pair_id = pair_row["pair_id"]
            
            ref_signal = all_signals[ref_file]["signal"]
            noi_signal = all_signals[noi_file]["signal"]
            
            plot_path = visualize_pair(ref_signal, noi_signal, pair_id, RESULTS_PLOTS)
            print(f"  ✓ {pair_id} -> {plot_path.name}")
            viz_count += 1
            
        except Exception as e:
            print(f"  ✗ {pair_id}: {e}")
    
    print(f"\nВізуалізовано: {viz_count} пар")
    
    # ========== 0.7: Вибір підмножин ==========
    print("\n[0.7] Вибір підмножин для роботи...")
    
    subset_paths = select_subsets(
        pairs_df,
        n_pilot=N_PILOT,
        n_dev=N_DEV,
        n_test=N_TEST,
        tables_dir=RESULTS_TABLES
    )
    
    # ========== 0.8-0.9: Збереження в стандартному форматі ==========
    print("\n[0.8-0.9] Збереження пар у стандартизованому форматі...")
    
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS_LLM_IO.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    for idx, (_, pair_row) in enumerate(pairs_df.iterrows()):
        try:
            ref_file = pair_row["reference_file"]
            noi_file = pair_row["noisy_file"]
            pair_id = pair_row["pair_id"]
            
            ref_signal = all_signals[ref_file]["signal"]
            noi_signal = all_signals[noi_file]["signal"]
            
            metadata = {
                "subject_id": pair_row["subject_id"],
                "recording_id": pair_row["recording_id"],
                "electrode_position": pair_row["electrode_position"],
                "reference_file": ref_file,
                "noisy_file": noi_file
            }
            
            # Зберегти у форматі для DSP методів
            save_pair_processed(pair_id, ref_signal, noi_signal, metadata, DATA_PROCESSED)
            
            # Зберегти у форматі для LLM методів (лише для pilot+dev)
            if idx < N_PILOT + N_DEV:
                save_pair_for_llm(pair_id, ref_signal, noi_signal, 
                                 chunk_size=1000, llm_io_dir=RESULTS_LLM_IO)
            
            if (idx + 1) % 10 == 0 or idx + 1 == len(pairs_df):
                print(f"  Збережено пар: {idx + 1} / {len(pairs_df)}")
            
            saved_count += 1
        except Exception as e:
            print(f"  ✗ {pair_id}: {e}")
    
    print(f"\nВсього збережено: {saved_count} пар")
    
    # ========== Підсумок ==========
    print("\n" + "=" * 80)
    print("КРОК 0: ЗАВЕРШЕНО")
    print("=" * 80)
    
    print(f"\n✓ Структура папок створена:")
    print(f"  - data/raw/              [сирові файли датасету]")
    print(f"  - data/processed/        [{saved_count} пар у форматі .npy + .json]")
    print(f"  - results/tables/        [records.csv, pairs.csv, subset_pairs.csv]")
    print(f"  - results/plots/         [{viz_count} графіків]")
    print(f"  - results/llm_io/        [структура для LLM методів]")
    print(f"  - src/                   [модулі для подальшої роботи]")
    
    print(f"\n✓ Метаданих таблиці:")
    print(f"  - records.csv:           {len(records_df)} записів")
    print(f"  - pairs.csv:             {len(pairs_df)} пар")
    print(f"  - pilot_pairs.csv:       {N_PILOT} пар для debug")
    print(f"  - dev_pairs.csv:         {N_DEV} пар для розробки")
    print(f"  - test_pairs.csv:        {N_TEST} пар для тестування")
    
    print(f"\n✓ Наступний крок: виберіть метод очищення (Метод 1, 2, 3a/b/c)")
    print(f"  та запустіть відповідний скрипт із notebooks/ або scripts/")
    
    return {
        "all_signals": all_signals,
        "records_df": records_df,
        "pairs_df": pairs_df,
        "subset_paths": subset_paths
    }


if __name__ == "__main__":
    result = step_0_full_pipeline()
