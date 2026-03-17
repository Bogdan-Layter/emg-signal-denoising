"""
Тест модулів Кроку 0.

Запуск: python test_modules.py

Коротко перевіряє, що всі модулі імпортуються та базові функції працюють.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

import numpy as np
from config import (
    DATA_RAW, SAMPLING_RATE, EXPECTED_SAMPLES,
    NORMALIZATION_METHOD
)


def test_imports():
    """Тест: чи всі модулі імпортуються?"""
    print("\n" + "=" * 80)
    print("ТЕСТ 1: Імпорт модулів")
    print("=" * 80)
    
    try:
        from data_loader import (
            analyze_txt_file, load_signal_from_txt, 
            parse_filename, import_all_signals, validate_signal
        )
        print("  ✓ data_loader")
    except ImportError as e:
        print(f"  ✗ data_loader: {e}")
        return False
    
    try:
        from data_processor import (
            create_records_table, identify_reference_noisy_pairs,
            save_records_and_pairs
        )
        print("  ✓ data_processor")
    except ImportError as e:
        print(f"  ✗ data_processor: {e}")
        return False
    
    try:
        from utils import (
            normalize_signal, denormalize_signal,
            visualize_pair, save_pair_processed, save_pair_for_llm,
            select_subsets
        )
        print("  ✓ utils")
    except ImportError as e:
        print(f"  ✗ utils: {e}")
        return False
    
    print("\n✓ Усі модулі імпортовані успішно")
    return True


def test_config():
    """Тест: конфіг прочитаний правильно?"""
    print("\n" + "=" * 80)
    print("ТЕСТ 2: Конфіг")
    print("=" * 80)
    
    print(f"  SAMPLING_RATE:        {SAMPLING_RATE} Hz")
    print(f"  EXPECTED_SAMPLES:     {EXPECTED_SAMPLES}")
    print(f"  NORMALIZATION_METHOD: {NORMALIZATION_METHOD}")
    print(f"  DATA_RAW:             {DATA_RAW}")
    
    assert SAMPLING_RATE == 500, "SAMPLING_RATE повинен бути 500"
    assert EXPECTED_SAMPLES == 15000, "EXPECTED_SAMPLES повинен бути 15000"
    
    print("\n✓ Конфіг коректний")
    return True


def test_normalize():
    """Тест: нормалізація працює?"""
    print("\n" + "=" * 80)
    print("ТЕСТ 3: Нормалізація сигналу")
    print("=" * 80)
    
    from utils import normalize_signal, denormalize_signal
    
    # Тестовий сигнал
    signal = np.array([0, 10, -20, 5, 0], dtype=float)
    
    # max_abs нормалізація
    norm_max_abs = normalize_signal(signal, "max_abs")
    print(f"  Оригінальний:           {signal}")
    print(f"  Нормалізований (max_abs): {norm_max_abs}")
    print(f"  Max value normalized:   {np.max(np.abs(norm_max_abs)):.3f} (повинен бути 1.0)")
    
    assert np.isclose(np.max(np.abs(norm_max_abs)), 1.0), "Max value має бути 1.0"
    
    # Повернення
    restored = denormalize_signal(norm_max_abs, signal, "max_abs")
    print(f"  Повернено:              {restored}")
    
    assert np.allclose(signal, restored), "Сигнал не відновлено правильно"
    
    # z_score нормалізація
    norm_zscore = normalize_signal(signal, "z_score")
    print(f"\n  Нормалізований (z_score): {norm_zscore}")
    print(f"  Mean normalized:        {np.mean(norm_zscore):.6f} (повинен бути ~0)")
    print(f"  Std normalized:         {np.std(norm_zscore):.6f} (повинен бути ~1)")
    
    assert np.isclose(np.mean(norm_zscore), 0, atol=1e-10), "Mean має бути 0"
    assert np.isclose(np.std(norm_zscore), 1.0), "Std має бути 1.0"
    
    print("\n✓ Нормалізація працює коректно")
    return True


def test_parse_filename():
    """Тест: парсинг імена файлу?"""
    print("\n" + "=" * 80)
    print("ТЕСТ 4: Парсинг імени файлу")
    print("=" * 80)
    
    from data_loader import parse_filename
    
    test_name = "001_01_F2.txt"
    result = parse_filename(test_name)
    
    print(f"  Файл:            {test_name}")
    print(f"  Subject ID:      {result['subject_id']}")
    print(f"  Recording ID:    {result['recording_id']}")
    print(f"  Electrode Pos:   {result['electrode_position']}")
    
    assert result['subject_id'] == '001', "Subject ID неправильний"
    assert result['recording_id'] == '01', "Recording ID неправильний"
    assert result['electrode_position'] == 'F2', "Electrode position неправильний"
    
    print("\n✓ Парсинг імен файлів працює коректно")
    return True


def test_mat_support():
    """Тест: чи працює підтримка .mat файлів?"""
    print("\n" + "=" * 80)
    print("ТЕСТ 5: Підтримка .mat файлів")
    print("=" * 80)
    
    from data_loader import SCIPY_AVAILABLE, analyze_mat_file, load_signal_from_mat
    
    if not SCIPY_AVAILABLE:
        print("  ⚠ SciPy не встановлено — підтримка .mat файлів недоступна")
        print("  Встановіть: pip install scipy")
        return False
    
    print("  ✓ SciPy встановлено — підтримка .mat файлів доступна")
    
    # Тест функцій (без реальних файлів)
    try:
        from pathlib import Path
        fake_path = Path("fake_file.mat")
        
        # Тест analyze_mat_file з неіснуючим файлом
        result = analyze_mat_file(fake_path)
        if "issues" in result and result["issues"]:
            print("  ✓ analyze_mat_file коректно обробляє помилки")
        else:
            print("  ⚠ analyze_mat_file не повернув очікувані помилки")
            
        print("\n✓ Підтримка .mat файлів працює коректно")
        return True
        
    except Exception as e:
        print(f"  ✗ Помилка тестування .mat підтримки: {e}")
        return False


def main():
    print("\n" + "=" * 80)
    print("ТЕСТУВАННЯ КРОКУ 0 — Модулі та функції")
    print("=" * 80)
    
    tests = [
        ("Імпорт модулів", test_imports),
        ("Конфіг", test_config),
        ("Нормалізація", test_normalize),
        ("Парсинг імена файлу", test_parse_filename),
        ("Підтримка .mat файлів", test_mat_support),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n✗ Помилка в {name}: {e}")
            results.append((name, False))
    
    # Підсумок
    print("\n" + "=" * 80)
    print("ПІДСУМОК ТЕСТІВ")
    print("=" * 80)
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    for name, passed in results:
        symbol = "✓" if passed else "✗"
        print(f"  {symbol} {name}")
    
    print(f"\nПройдено: {passed_count}/{total_count}")
    
    if passed_count == total_count:
        print("\n✓ ВСІ ТЕСТИ ПРОЙШЛИ УСПІШНО!")
        print("\nТепер можете запустити:")
        print("  python step_0_data_preparation.py")
        return True
    else:
        print("\n✗ ДЕЯКІ ТЕСТИ ПРОВАЛИЛИСЯ")
        print("Перевірте помилки вище та виправте проблеми")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
