"""
КРОК 0.4-0.5: Побудова таблиць records.csv та pairs.csv.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import json

from config import RECORDS_CSV, PAIRS_CSV, DATA_PROCESSED


def create_records_table(all_signals: Dict) -> pd.DataFrame:
    """
    0.4: Побудувати таблицю records.csv з усіма записами.
    
    Колонки:
    - file_name
    - subject_id
    - recording_id
    - electrode_position
    - n_samples
    - duration_sec
    - mean, std, min, max
    """
    
    rows = []
    for signal_data in all_signals.values():
        meta = signal_data["metadata"]
        rows.append({
            "file_name": meta["file_name"],
            "subject_id": meta["subject_id"],
            "recording_id": meta["recording_id"],
            "electrode_position": meta["electrode_position"],
            "n_samples": meta["n_samples"],
            "duration_sec": meta["duration_sec"],
            "mean": meta["mean"],
            "std": meta["std"],
            "min": meta["min"],
            "max": meta["max"],
            "amplitude": meta["amplitude"]
        })
    
    df = pd.DataFrame(rows)
    print(f"\nТабліця records.csv: {len(df)} записів")
    print(f"  Статистика по n_samples:\n{df['n_samples'].describe()}")
    
    # Найти підозрілі записи
    very_small = df[df["amplitude"] < 0.1]
    very_large = df[df["amplitude"] > 1000]
    if len(very_small) > 0:
        print(f"  ⚠ {len(very_small)} записів з малою амплітудою (<0.1)")
    if len(very_large) > 0:
        print(f"  ⚠ {len(very_large)} записів з великою амплітудою (>1000)")
    
    return df


def identify_reference_noisy_pairs(records_df: pd.DataFrame) -> pd.DataFrame:
    """
    0.5: На основі electrode_position визначити, які записи — reference, які — noisy.
    
    За умовою Mendeley, різні электроди кодують різні типи вимірів.
    Зазвичай:
    - деякий електрод — reference (очищений),
    - інші — noisy (з шумом).
    
    Спосіб: групуємо по (subject_id, recording_id) і визначаємо пари.
    """
    
    # Добавити тип запису (адаптовано для датасету з .mat файлами)
    def classify_record(electrode_pos: str) -> str:
        if electrode_pos is None:
            return "unknown"
        
        electrode_lower = str(electrode_pos).lower()
        
        # Для датасету SimEMG з .mat файлами:
        # Ag-AgCl — зазвичай reference (чистий сигнал)
        # lead I, ORB — зазвичай noisy (з шумом)
        if "ag-agcl" in electrode_lower:
            return "reference"
        elif "lead" in electrode_lower or "orb" in electrode_lower:
            return "noisy"
        else:
            # Fallback: якщо "ref" у назві — reference
            if "ref" in electrode_lower:
                return "reference"
            return "noisy"
    
    records_df["record_type"] = records_df["electrode_position"].apply(classify_record)
    print(f"\nТипи записів:\n{records_df['record_type'].value_counts()}")
    
    # Групуємо по (subject_id, recording_id)
    pairs = []
    for (subj, rec), group in records_df.groupby(["subject_id", "recording_id"]):
        refs = group[group["record_type"] == "reference"]
        noisys = group[group["record_type"] == "noisy"]
        
        # Спариєм перший reference з кожним noisy
        if len(refs) > 0 and len(noisys) > 0:
            ref_file = refs.iloc[0]["file_name"]
            for _, noisy_row in noisys.iterrows():
                pairs.append({
                    "pair_id": f"{subj}_{rec}_{len(pairs)}",
                    "subject_id": subj,
                    "recording_id": rec,
                    "reference_file": ref_file,
                    "noisy_file": noisy_row["file_name"],
                    "electrode_position": noisy_row["electrode_position"],
                    "n_samples_reference": refs.iloc[0]["n_samples"],
                    "n_samples_noisy": noisy_row["n_samples"]
                })
    
    pairs_df = pd.DataFrame(pairs)
    print(f"\nЗнайдено {len(pairs_df)} пар (reference, noisy)")
    
    # Перевірити довжини
    pairs_df["length_match"] = pairs_df["n_samples_reference"] == pairs_df["n_samples_noisy"]
    mismatches = ~pairs_df["length_match"]
    if mismatches.any():
        print(f"  ⚠ {mismatches.sum()} пар з різними довжинами")
        print(pairs_df[mismatches][["reference_file", "noisy_file", "n_samples_reference", "n_samples_noisy"]])
    
    return pairs_df


def save_records_and_pairs(all_signals: Dict, tables_dir: Path = None):
    """
    Зберегти records.csv та pairs.csv
    """
    if tables_dir is None:
        tables_dir = RECORDS_CSV.parent
    
    # Побудувати таблиці
    records_df = create_records_table(all_signals)
    pairs_df = identify_reference_noisy_pairs(records_df)
    
    # Зберегти
    records_path = tables_dir / "records.csv"
    pairs_path = tables_dir / "pairs.csv"
    
    records_df.to_csv(records_path, index=False)
    pairs_df.to_csv(pairs_path, index=False)
    
    print(f"\n✓ Збережено: {records_path}")
    print(f"✓ Збережено: {pairs_path}")
    
    return records_df, pairs_df


if __name__ == "__main__":
    # Тест: завантажити сигнали і побудувати таблиці
    from data_loader import import_all_signals
    
    signals = import_all_signals()
    if signals:
        records_df, pairs_df = save_records_and_pairs(signals)
