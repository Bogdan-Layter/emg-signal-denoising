"""
Перевірка залежностей та інсталяція необхідних пакетів.

Запуск: python check_and_install_requirements.py
"""

import subprocess
import sys


REQUIRED_PACKAGES = {
    "numpy": "NumPy",
    "pandas": "Pandas",
    "matplotlib": "Matplotlib",
    "scipy": "SciPy",
    "sklearn": "scikit-learn",
}

OPTIONAL_PACKAGES = {
    "jupyter": "Jupyter Notebook",
    "pywt": "PyWavelets",
    "scikit-learn": "scikit-learn",
}


def check_package(package_name: str) -> bool:
    """
    Перевірити, чи встановлен пакет.
    """
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False


def install_package(package_name: str) -> bool:
    """
    Встановити пакет через pip.
    """
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--upgrade", package_name
        ])
        return True
    except subprocess.CalledProcessError:
        return False


def main():
    print("=" * 80)
    print("ПЕРЕВІРКА ЗАЛЕЖНОСТЕЙ")
    print("=" * 80)
    
    # Обов'язкові пакети
    print("\n[ОБОВ'ЯЗКОВІ ПАКЕТИ]")
    missing_required = []
    
    for package, name in REQUIRED_PACKAGES.items():
        if check_package(package):
            print(f"  ✓ {name:20} встановлено")
        else:
            print(f"  ✗ {name:20} відсутній")
            missing_required.append(package)
    
    # Опціональні пакети
    print("\n[ОПЦІОНАЛЬНІ ПАКЕТИ]")
    for package, name in OPTIONAL_PACKAGES.items():
        if check_package(package):
            print(f"  ✓ {name:20} встановлено")
        else:
            print(f"  ○ {name:20} не встановлено (для LLM методів)")
    
    # Інсталяція
    if missing_required:
        print("\n" + "=" * 80)
        print("ІНСТАЛЯЦІЯ ВІДСУТНІХ ПАКЕТІВ")
        print("=" * 80)
        
        for package in missing_required:
            print(f"\nУстановлення {package}...")
            if install_package(package):
                print(f"  ✓ {package} успішно встановлено")
            else:
                print(f"  ✗ Помилка при інсталяції {package}")
                return False
    
    # Перевірка після інсталяції
    print("\n" + "=" * 80)
    print("ПЕРЕВІРКА ПІСЛЯ ІНСТАЛЯЦІЇ")
    print("=" * 80)
    
    all_ok = True
    for package in REQUIRED_PACKAGES.keys():
        if check_package(package):
            print(f"  ✓ {REQUIRED_PACKAGES[package]} готово до роботи")
        else:
            print(f"  ✗ {REQUIRED_PACKAGES[package]} все ще не встановлено")
            all_ok = False
    
    if all_ok:
        print("\n✓ ВСІ ЗАЛЕЖНОСТІ ЗАДОВІЛЬНІ!")
        print("\nТепер можете запустити:")
        print("  python step_0_data_preparation.py")
        return True
    else:
        print("\n✗ ДЕЯКІ ЗАЛЕЖНОСТІ ВСЕ ЩЕ ВІДСУТНІ")
        print("Спробуйте вручну:")
        print(f"  pip install {' '.join(missing_required)}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
