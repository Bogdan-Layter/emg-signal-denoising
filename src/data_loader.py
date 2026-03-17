"""
КРОК 0.1-0.3: Імпорт та аналіз формату файлів датасету SimEMG.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
import warnings

try:
    from scipy.io import loadmat
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    warnings.warn("SciPy не встановлено. Підтримка .mat файлів буде недоступна.")

from config import DATA_RAW, SAMPLING_RATE, EXPECTED_SAMPLES, AMPLITUDE_RESOLUTION


def analyze_mat_file(file_path: Path) -> Dict:
    """
    0.2: З'ясувати формат одного .mat-файлу:
    - структура даних
    - розміри масивів
    - типи даних
    - ключі у словнику
    
    Повертає: словник з ознаками формату
    """
    if not SCIPY_AVAILABLE:
        return {
            "file": file_path.name,
            "format": "mat",
            "issues": ["SciPy не встановлено — неможливо читати .mat файли"]
        }
    
    info = {
        "file": file_path.name,
        "format": "mat",
        "keys": [],
        "data_shapes": {},
        "data_dtypes": {},
        "issues": []
    }
    
    try:
        mat_data = loadmat(file_path)
        
        # Отримати всі ключі (крім метаданих MATLAB)
        info["keys"] = [k for k in mat_data.keys() if not k.startswith('__')]
        
        # Аналізувати кожен масив
        for key in info["keys"]:
            data = mat_data[key]
            if hasattr(data, 'shape'):
                info["data_shapes"][key] = data.shape
                info["data_dtypes"][key] = str(data.dtype)
            else:
                info["data_shapes"][key] = "scalar"
                info["data_dtypes"][key] = type(data).__name__
                
    except Exception as e:
        info["issues"].append(f"Помилка читання .mat файлу: {e}")
    
    return info


def analyze_txt_file(file_path: Path) -> Dict:
    """
    0.2: З'ясувати формат одного .txt-файлу:
    - кількість колонок
    - наявність заголовка
    - тип даних (int/float)
    - кількість рядків
    
    Повертає: словник з ознаками формату
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    info = {
        "file": file_path.name,
        "n_lines_total": len(lines),
        "n_lines_data": len([l for l in lines if l.strip()]),  # без порожніх
        "has_header": False,
        "n_columns": None,
        "dtype": None,
        "issues": []
    }
    
    # Пропустити порожні рядки на початку
    data_lines = [l.strip() for l in lines if l.strip()]
    
    if not data_lines:
        info["issues"].append("Файл порожній або містить лише пробіли")
        return info
    
    # Перевірити перший рядок — чи заголовок?
    first_line = data_lines[0]
    try:
        values = [float(x) for x in first_line.split()]
        n_cols = len(values)
        info["n_columns"] = n_cols
        info["dtype"] = "float"
    except ValueError:
        # Можливо, заголовок
        info["has_header"] = True
        info["issues"].append(f"Перший рядок не число: {first_line[:50]}")
        if len(data_lines) > 1:
            try:
                values = [float(x) for x in data_lines[1].split()]
                n_cols = len(values)
                info["n_columns"] = n_cols
                info["dtype"] = "float"
            except ValueError:
                info["issues"].append("Другий рядок теж не число, формат невідомий")
                return info
    
    # Перевірити кількість стовпців у всіх рядках
    start_idx = 1 if info["has_header"] else 0
    for i, line in enumerate(data_lines[start_idx:], start=start_idx):
        try:
            vals = [float(x) for x in line.split()]
            if len(vals) != n_cols:
                info["issues"].append(
                    f"Рядок {i}: {len(vals)} колонок, очікується {n_cols}"
                )
        except ValueError:
            info["issues"].append(f"Рядок {i}: не вдалось спарсити число")
    
    return info


def load_signal_from_mat(file_path: Path, signal_key: str = None) -> Tuple[np.ndarray, bool]:
    """
    0.1: Завантажити сигнал із .mat-файлу.
    
    Параметри:
    - file_path: шлях до .mat файлу
    - signal_key: ключ у словнику .mat файлу (якщо None — спробувати знайти автоматично)
    
    Повертає:
    - signal: np.ndarray shape=(N,)
    - success: чи вдалося завантажити
    """
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy не встановлено. Неможливо читати .mat файли.")
    
    try:
        mat_data = loadmat(file_path)
        
        # Якщо ключ не вказаний — спробувати знайти сигнал
        if signal_key is None:
            # Шукати ключі, які можуть містити сигнал
            possible_keys = [k for k in mat_data.keys() 
                           if not k.startswith('__') and 
                           hasattr(mat_data[k], 'shape') and 
                           len(mat_data[k].shape) >= 1]
            
            if not possible_keys:
                raise ValueError(f"Не знайдено придатних ключів у {file_path.name}")
            
            # Взяти перший придатний ключ (для SimEMG це зазвичай 'rec_wet')
            signal_key = possible_keys[0]
            if len(possible_keys) > 1:
                warnings.warn(f"{file_path.name}: знайдено кілька ключів {possible_keys}, беру '{signal_key}'")
        
        signal = mat_data[signal_key]
        
        # Переконатися, що це 1D масив
        if signal.ndim == 2 and signal.shape[1] == 1:
            signal = signal.ravel()
        elif signal.ndim == 2:
            # Якщо кілька колонок, взяти першу
            warnings.warn(f"{file_path.name}: {signal.shape[1]} колонок, беру першу")
            signal = signal[:, 0]
        elif signal.ndim > 2:
            raise ValueError(f"Непідтримуваний розмір масиву: {signal.shape}")
        
        return signal.astype(float), True
        
    except Exception as e:
        warnings.warn(f"Помилка читання {file_path.name}: {e}")
        return np.array([]), False
    """
    0.2: З'ясувати формат одного .txt-файлу:
    - кількість колонок
    - наявність заголовка
    - тип даних (int/float)
    - кількість рядків
    
    Повертає: словник з ознаками формату
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    info = {
        "file": file_path.name,
        "n_lines_total": len(lines),
        "n_lines_data": len([l for l in lines if l.strip()]),  # без порожніх
        "has_header": False,
        "n_columns": None,
        "dtype": None,
        "issues": []
    }
    
    # Пропустити порожні рядки на початку
    data_lines = [l.strip() for l in lines if l.strip()]
    
    if not data_lines:
        info["issues"].append("Файл порожній або містить лише пробіли")
        return info
    
    # Перевірити перший рядок — чи заголовок?
    first_line = data_lines[0]
    try:
        values = [float(x) for x in first_line.split()]
        n_cols = len(values)
        info["n_columns"] = n_cols
        info["dtype"] = "float"
    except ValueError:
        # Можливо, заголовок
        info["has_header"] = True
        info["issues"].append(f"Перший рядок не число: {first_line[:50]}")
        if len(data_lines) > 1:
            try:
                values = [float(x) for x in data_lines[1].split()]
                n_cols = len(values)
                info["n_columns"] = n_cols
                info["dtype"] = "float"
            except ValueError:
                info["issues"].append("Другий рядок теж не число, формат невідомий")
                return info
    
    # Перевірити кількість стовпців у всіх рядках
    start_idx = 1 if info["has_header"] else 0
    for i, line in enumerate(data_lines[start_idx:], start=start_idx):
        try:
            vals = [float(x) for x in line.split()]
            if len(vals) != n_cols:
                info["issues"].append(
                    f"Рядок {i}: {len(vals)} колонок, очікується {n_cols}"
                )
        except ValueError:
            info["issues"].append(f"Рядок {i}: не вдалось спарсити число")
    
    return info


def load_signal_from_txt(file_path: Path) -> Tuple[np.ndarray, bool]:
    """
    0.1: Завантажити сигнал із .txt-файлу.
    
    Повертає:
    - signal: np.ndarray shape=(N,)
    - has_header: чи було пропущено заголовок
    """
    data = np.loadtxt(file_path, dtype=float)
    
    # Якщо завантажився 2D масив з однією колонкою, розплющити
    if data.ndim == 2 and data.shape[1] == 1:
        data = data.ravel()
    elif data.ndim == 2:
        # Якщо кілька колонок, взяти першу
        warnings.warn(f"{file_path.name}: {data.shape[1]} колонок, беру першу")
        data = data[:, 0]
    
    return data.astype(float), data


def parse_filename(filename: str) -> Dict:
    """
    Розібрати ім'я файлу формату: 
    - patientNumber_patientRecordingNumber_ElectrodePosition.txt/.mat (старий формат)
    - P{patient}_{session}_{electrode}.mat (новий формат з датасету)
    
    Приклад: 
    - 001_01_F2.txt -> {subject_id: "001", recording_id: "01", electrode_position: "F2"}
    - P1_1_Ag-AgCl.mat -> {subject_id: "P1", recording_id: "1", electrode_position: "Ag-AgCl"}
    """
    # Підтримка обох розширень
    name = filename.replace(".txt", "").replace(".mat", "")
    parts = name.split("_")
    
    result = {
        "subject_id": None,
        "recording_id": None,
        "electrode_position": None,
        "file_extension": filename.split('.')[-1] if '.' in filename else None
    }
    
    # Спробувати старий формат: 001_01_F2
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        result["subject_id"] = parts[0]
        result["recording_id"] = parts[1]
        result["electrode_position"] = parts[2]
    # Спробувати новий формат: P1_1_Ag-AgCl
    elif len(parts) >= 3 and parts[0].startswith('P') and parts[0][1:].isdigit():
        result["subject_id"] = parts[0]  # P1
        result["recording_id"] = parts[1]  # 1
        # Об'єднати всі наступні частини як electrode_position
        result["electrode_position"] = "_".join(parts[2:])  # Ag-AgCl
    else:
        # Не вдалось спарсити
        result["error"] = f"Некоректне ім'я файлу: {filename}"
    
    return result


def import_all_signals(raw_dir: Path = DATA_RAW) -> Dict[str, Dict]:
    """
    0.3: Завантажити всі .txt та .mat файли із папки.
    
    Повертає словник:
    {
        "file_name.txt": {
            "signal": np.ndarray,
            "metadata": { subject_id, recording_id, electrode_position, ... },
            "format_info": { ... }
        }
    }
    """
    
    if not raw_dir.exists():
        print(f"⚠ Папка {raw_dir} не існує")
        return {}
    
    # Знайти файли обох типів
    txt_files = sorted(raw_dir.glob("*.txt"))
    mat_files = sorted(raw_dir.glob("*.mat"))
    
    print(f"Знайдено {len(txt_files)} файлів .txt та {len(mat_files)} файлів .mat")
    
    if not txt_files and not mat_files:
        print("⚠ Не знайдено файлів .txt або .mat")
        return {}
    
    all_signals = {}
    
    # Обробити .txt файли
    for file_path in txt_files:
        try:
            # Проаналізувати формат
            fmt_info = analyze_txt_file(file_path)
            
            # Завантажити сигнал
            signal, _ = load_signal_from_txt(file_path)
            
            # Спарсити метаметаданих
            name_info = parse_filename(file_path.name)
            
            # Зібрати метаданих
            meta = {
                "file_name": file_path.name,
                "file_format": "txt",
                "subject_id": name_info.get("subject_id"),
                "recording_id": name_info.get("recording_id"),
                "electrode_position": name_info.get("electrode_position"),
                "sampling_rate": SAMPLING_RATE,
                "n_samples": len(signal),
                "duration_sec": len(signal) / SAMPLING_RATE,
                **fmt_info
            }
            
            # Базові статистики
            meta.update({
                "mean": float(np.mean(signal)),
                "std": float(np.std(signal)),
                "min": float(np.min(signal)),
                "max": float(np.max(signal)),
                "amplitude": float(np.max(np.abs(signal)))
            })
            
            all_signals[file_path.name] = {
                "signal": signal,
                "metadata": meta,
                "format_info": fmt_info
            }
            
            print(f"  ✓ {file_path.name}: {len(signal)} семплів, σ={meta['std']:.2f}")
            
        except Exception as e:
            print(f"  ✗ {file_path.name}: {e}")
    
    # Обробити .mat файли
    for file_path in mat_files:
        try:
            # Проаналізувати формат
            fmt_info = analyze_mat_file(file_path)
            
            # Завантажити сигнал
            signal, success = load_signal_from_mat(file_path)
            if not success:
                print(f"  ✗ {file_path.name}: не вдалося завантажити сигнал")
                continue
            
            # Спарсити метаметаданих
            name_info = parse_filename(file_path.name)
            
            # Зібрати метаданих
            meta = {
                "file_name": file_path.name,
                "file_format": "mat",
                "subject_id": name_info.get("subject_id"),
                "recording_id": name_info.get("recording_id"),
                "electrode_position": name_info.get("electrode_position"),
                "sampling_rate": SAMPLING_RATE,
                "n_samples": len(signal),
                "duration_sec": len(signal) / SAMPLING_RATE,
                **fmt_info
            }
            
            # Базові статистики
            meta.update({
                "mean": float(np.mean(signal)),
                "std": float(np.std(signal)),
                "min": float(np.min(signal)),
                "max": float(np.max(signal)),
                "amplitude": float(np.max(np.abs(signal)))
            })
            
            all_signals[file_path.name] = {
                "signal": signal,
                "metadata": meta,
                "format_info": fmt_info
            }
            
            print(f"  ✓ {file_path.name}: {len(signal)} семплів, σ={meta['std']:.2f}")
            
        except Exception as e:
            print(f"  ✗ {file_path.name}: {e}")
    
    return all_signals


def validate_signal(signal: np.ndarray, name: str = "") -> List[str]:
    """
    Перевірити сигнал на типові проблеми.
    """
    issues = []
    
    if signal.ndim != 1:
        issues.append(f"signal.ndim = {signal.ndim}, очікується 1")
    
    if np.isnan(signal).any():
        n_nan = np.isnan(signal).sum()
        issues.append(f"{n_nan} NaN значень")
    
    if np.isinf(signal).any():
        n_inf = np.isinf(signal).sum()
        issues.append(f"{n_inf} Inf значень")
    
    expected = 15000
    if abs(len(signal) - expected) > 100:
        issues.append(
            f"Довжина {len(signal)}, очікується близько {expected} (±100)"
        )
    
    return issues


if __name__ == "__main__":
    print("\n=== Тест: import_all_signals ===")
    signals = import_all_signals()
    print(f"Завантажено: {len(signals)} файлів")
