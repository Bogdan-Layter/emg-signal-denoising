"""
КРОК 0.6-0.9: Утиліти для візуалізації, нормалізації та збереження.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Dict
import json
import os

from config import (
    RESULTS_PLOTS, DATA_PROCESSED, RESULTS_LLM_IO,
    NORMALIZATION_METHOD, EXPECTED_NORM_RANGE
)


def normalize_signal(signal: np.ndarray, method: str = None) -> np.ndarray:
    """
    0.9: Нормалізувати сигнал.
    
    Методи:
    - "max_abs": сигнал / max(|signal|)  -> [-1, 1]
    - "z_score": (signal - mean) / std   -> приблизно [-3, 3]
    """
    if method is None:
        method = NORMALIZATION_METHOD
    
    if method == "max_abs":
        max_val = np.max(np.abs(signal))
        if max_val == 0:
            return signal
        return signal / max_val
    
    elif method == "z_score":
        mean = np.mean(signal)
        std = np.std(signal)
        if std == 0:
            return signal
        return (signal - mean) / std
    
    else:
        raise ValueError(f"Невідомий метод: {method}")


def denormalize_signal(signal_norm: np.ndarray, original_signal: np.ndarray,
                       method: str = None) -> np.ndarray:
    """
    Повернути нормалізований сигнал до оригінальної шкали.
    """
    if method is None:
        method = NORMALIZATION_METHOD
    
    if method == "max_abs":
        # Було: signal_norm = signal / max_val
        # Назад: signal = signal_norm * max_val
        max_val = np.max(np.abs(original_signal))
        if max_val == 0:
            return signal_norm
        return signal_norm * max_val
    
    elif method == "z_score":
        # Було: signal_norm = (signal - mean) / std
        # Назад: signal = signal_norm * std + mean
        mean = np.mean(original_signal)
        std = np.std(original_signal)
        if std == 0:
            return signal_norm
        return signal_norm * std + mean
    
    else:
        raise ValueError(f"Невідомий метод: {method}")


def visualize_pair(reference: np.ndarray, noisy: np.ndarray,
                   pair_id: str, plots_dir: Path = None) -> Path:
    """
    0.6: Візуалізувати одну пару (reference, noisy, різниця).
    
    Повертає шлях до збереженого .png
    """
    if plots_dir is None:
        plots_dir = RESULTS_PLOTS
    
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Обрізати до однакової довжини
    min_len = min(len(reference), len(noisy))
    ref = reference[:min_len]
    noi = noisy[:min_len]
    
    # Оцінити шум як різницю
    noise_est = noi - ref
    
    # Вісь часу в секундах
    time = np.arange(min_len) / 500
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    axes[0].plot(time, ref, linewidth=0.5, alpha=0.8)
    axes[0].set_ylabel("Reference (μV)")
    axes[0].set_title(f"Pair {pair_id} - Reference Signal")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(time, noi, linewidth=0.5, alpha=0.8, color="orange")
    axes[1].set_ylabel("Noisy (μV)")
    axes[1].set_title(f"Pair {pair_id} - Noisy Signal")
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(time, noise_est, linewidth=0.5, alpha=0.8, color="red")
    axes[2].set_ylabel("Noise Est. (μV)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title(f"Pair {pair_id} - Estimated Noise (noisy - reference)")
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    out_path = plots_dir / f"{pair_id}_visualization.png"
    plt.savefig(out_path, dpi=100)
    plt.close()
    
    return out_path


def save_pair_processed(pair_id: str, reference: np.ndarray, noisy: np.ndarray,
                       metadata: Dict = None, data_proc_dir: Path = None):
    """
    0.8: Зберегти пару в стандартизованому форматі:
    - reference.npy
    - noisy.npy
    - meta.json
    """
    if data_proc_dir is None:
        data_proc_dir = DATA_PROCESSED
    
    pair_dir = data_proc_dir / pair_id
    pair_dir.mkdir(parents=True, exist_ok=True)
    
    # Обрізати до однакової довжини
    min_len = min(len(reference), len(noisy))
    ref = reference[:min_len]
    noi = noisy[:min_len]
    
    # Зберегти .npy файли
    np.save(pair_dir / "reference.npy", ref)
    np.save(pair_dir / "noisy.npy", noi)
    
    # Зберегти метаданих
    if metadata is None:
        metadata = {}
    
    metadata.update({
        "pair_id": pair_id,
        "n_samples": min_len,
        "duration_sec": min_len / 500,
        "sampling_rate": 500
    })
    
    with open(pair_dir / "meta.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    
    return pair_dir


def save_pair_for_llm(pair_id: str, reference: np.ndarray, noisy: np.ndarray,
                      chunk_size: int = None, llm_io_dir: Path = None):
    """
    0.8: Зберегти пару спеціально для LLM:
    - chunk_001_input.json
    - chunk_001_prompt.txt
    - chunk_001_output.json
    
    Формат: нормалізований сигнал, поділений на chunks.
    """
    if llm_io_dir is None:
        llm_io_dir = RESULTS_LLM_IO
    
    if chunk_size is None:
        chunk_size = 1000  # семплів на chunk
    
    pair_dir = llm_io_dir / pair_id
    pair_dir.mkdir(parents=True, exist_ok=True)
    
    # Обрізати + нормалізувати
    min_len = min(len(reference), len(noisy))
    ref = reference[:min_len]
    noi = noisy[:min_len]
    
    ref_norm = normalize_signal(ref)
    noi_norm = normalize_signal(noi)
    
    # Поділити на chunks
    n_chunks = (min_len + chunk_size - 1) // chunk_size
    
    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, min_len)
        
        chunk_id = f"{i+1:03d}"
        
        # Input: noisy chunk
        input_data = {
            "chunk_id": chunk_id,
            "pair_id": pair_id,
            "start_sample": start,
            "end_sample": end,
            "n_samples": end - start,
            "noisy_signal": noi_norm[start:end].tolist(),
            "reference_signal": ref_norm[start:end].tolist()  # може бути приховано
        }
        
        with open(pair_dir / f"chunk_{chunk_id}_input.json", "w") as f:
            json.dump(input_data, f, indent=2)
        
        # Prompt: описання завдання
        prompt_text = f"""Ваше завдання — очистити EMG сигнал від шуму.

Дані:
- Pair ID: {pair_id}
- Chunk: {chunk_id} / {n_chunks}
- Sampling rate: 500 Hz
- Samples in chunk: {end - start}
- Signal range (normalized): [-1, 1]

Вхідний сигнал (noisy) розташований у input.json як "noisy_signal".
Для порівняння доступна еталонна версія (reference_signal) — використовуйте її для оцінки якості.

Очистіть сигнал і повертніте у форматі JSON з ключем "denoised_signal".
"""
        
        with open(pair_dir / f"chunk_{chunk_id}_prompt.txt", "w") as f:
            f.write(prompt_text)
        
        # Output: шаблон для результату
        output_template = {
            "chunk_id": chunk_id,
            "pair_id": pair_id,
            "denoised_signal": None,  # має бути заповнено
            "confidence": None,
            "notes": ""
        }
        
        with open(pair_dir / f"chunk_{chunk_id}_output.json", "w") as f:
            json.dump(output_template, f, indent=2)
    
    return pair_dir


def select_subsets(pairs_df, n_pilot: int = 5, n_dev: int = 10, n_test: int = 20,
                   tables_dir: Path = None):
    """
    0.7: Вибрати підмножини для роботи.
    
    Повертає: дикт з назвами файлів CSV для кожної підмножини.
    """
    if tables_dir is None:
        tables_dir = RECORDS_CSV.parent
    
    # Випадково вибрати
    np.random.seed(42)  # для відтворюваності
    indices = np.arange(len(pairs_df))
    np.random.shuffle(indices)
    
    pilot_idx = indices[:n_pilot]
    dev_idx = indices[n_pilot:n_pilot+n_dev]
    test_idx = indices[n_pilot+n_dev:n_pilot+n_dev+n_test]
    
    pilot_df = pairs_df.iloc[pilot_idx]
    dev_df = pairs_df.iloc[dev_idx]
    test_df = pairs_df.iloc[test_idx]
    
    # Зберегти
    pilot_path = tables_dir / "pilot_pairs.csv"
    dev_path = tables_dir / "dev_pairs.csv"
    test_path = tables_dir / "test_pairs.csv"
    
    pilot_df.to_csv(pilot_path, index=False)
    dev_df.to_csv(dev_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\n✓ Підмножини вибрані:")
    print(f"  Pilot: {len(pilot_df)} пар -> {pilot_path}")
    print(f"  Dev:   {len(dev_df)} пар -> {dev_path}")
    print(f"  Test:  {len(test_df)} пар -> {test_path}")
    
    return {
        "pilot": pilot_path,
        "dev": dev_path,
        "test": test_path
    }


def load_pair(pair_id: str, data_proc_dir: Path = None) -> Dict[str, np.ndarray]:
    """Завантажити збережену пару сигналів з data/processed."""
    if data_proc_dir is None:
        data_proc_dir = DATA_PROCESSED

    pair_dir = data_proc_dir / pair_id
    if not pair_dir.exists():
        raise FileNotFoundError(f"Пара {pair_id} не знайдена у {pair_dir}")

    return {
        "reference": np.load(pair_dir / "reference.npy"),
        "noisy": np.load(pair_dir / "noisy.npy"),
        "meta": json.load(open(pair_dir / "meta.json", "r"))
    }


def compute_rmse(x: np.ndarray, y: np.ndarray) -> float:
    """Root Mean Square Error"""
    return float(np.sqrt(np.mean((x - y) ** 2)))


def compute_snr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute SNR (dB) between reference and estimate: 10*log10(Var(ref)/Var(error))."""
    error = reference - estimate
    var_ref = np.var(reference)
    var_err = np.var(error)
    if var_err == 0:
        return float('inf')
    return 10.0 * np.log10(var_ref / var_err)


def bandpass_filter(signal: np.ndarray, fs: float, lowcut: float, highcut: float,
                    order: int = 4) -> np.ndarray:
    """Apply a Butterworth bandpass filter."""
    from scipy.signal import butter, filtfilt

    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def savgol_smooth(signal: np.ndarray, window_length: int = 7, polyorder: int = 2) -> np.ndarray:
    """Savitzky–Golay smoothing."""
    from scipy.signal import savgol_filter

    # Для рядка довжина вікна має бути непарною і <= len(signal)
    if window_length >= len(signal):
        window_length = len(signal) - 1 if len(signal) % 2 == 0 else len(signal)
    if window_length % 2 == 0:
        window_length -= 1
    if window_length < 3:
        window_length = 3

    return savgol_filter(signal, window_length, polyorder)


def plot_filters(reference: np.ndarray, noisy: np.ndarray, filtered: np.ndarray,
                 pair_id: str, plots_dir: Path, fs: float = 500.0) -> Tuple[Path, Path]:
    """Створити два графіки: часовий та спектральний."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    min_len = min(len(reference), len(noisy), len(filtered))
    t = np.arange(min_len) / fs

    fig, ax = plt.subplots(2, 1, figsize=(12, 8))
    ax[0].plot(t, reference[:min_len], label='reference', linewidth=0.8)
    ax[0].plot(t, noisy[:min_len], label='noisy', linewidth=0.6, alpha=0.7)
    ax[0].plot(t, filtered[:min_len], label='filtered', linewidth=0.8)
    ax[0].set_title(f"Pair {pair_id}: Time Domain")
    ax[0].set_xlabel('Time (s)')
    ax[0].set_ylabel('Amplitude')
    ax[0].legend(fontsize=9)
    ax[0].grid(True, alpha=0.3)

    # Спектр
    from scipy.signal import welch
    f_ref, p_ref = welch(reference[:min_len], fs=fs, nperseg=1024)
    f_noi, p_noi = welch(noisy[:min_len], fs=fs, nperseg=1024)
    f_fil, p_fil = welch(filtered[:min_len], fs=fs, nperseg=1024)

    ax[1].semilogy(f_ref, p_ref, label='reference')
    ax[1].semilogy(f_noi, p_noi, label='noisy')
    ax[1].semilogy(f_fil, p_fil, label='filtered')
    ax[1].set_title(f"Pair {pair_id}: Power Spectrum")
    ax[1].set_xlabel('Frequency (Hz)')
    ax[1].set_ylabel('PSD')
    ax[1].set_xlim(0, fs / 2)
    ax[1].legend(fontsize=9)
    ax[1].grid(True, alpha=0.3)

    plt.tight_layout()

    time_path = plots_dir / f"{pair_id}_time.png"
    spec_path = plots_dir / f"{pair_id}_spectrum.png"
    fig.savefig(time_path, dpi=100)
    plt.close(fig)

    return time_path, spec_path


# Нові функції для Method 3A: LLM Direct Denoising

def chunk_signal(signal: np.ndarray, chunk_length: int = 500, overlap: int = 50) -> list:
    """
    Розбити сигнал на chunks з overlap.
    
    Повертає список: [(chunk_id, start, end, chunk_data)]
    """
    chunks = []
    step = chunk_length - overlap
    start = 0
    chunk_id = 1
    
    while start < len(signal):
        end = min(start + chunk_length, len(signal))
        chunk = signal[start:end]
        chunks.append((f"{chunk_id:03d}", start, end, chunk))
        start += step
        chunk_id += 1
    
    return chunks


def normalize_chunk(chunk: np.ndarray, method: str = "max_abs") -> Tuple[np.ndarray, float]:
    """
    Нормалізувати chunk і повернути scale factor.
    """
    if method == "max_abs":
        scale = np.max(np.abs(chunk))
        if scale == 0:
            return chunk, 1.0
        return chunk / scale, scale
    else:
        raise ValueError(f"Невідомий метод нормалізації: {method}")


def denormalize_chunk(chunk_norm: np.ndarray, scale: float) -> np.ndarray:
    """
    Повернути нормалізований chunk до оригінальної шкали.
    """
    return chunk_norm * scale


def signal_to_text(signal: np.ndarray, decimals: int = 4) -> str:
    """Перетворити сигнал у текстовий формат (JSON list).

    Форматуємо числа з фіксованою кількістю знаків після коми, щоб уникнути
    scientific notation (1.23e-05).
    """
    formatted = [f"{x:.{decimals}f}" for x in signal]
    return "[" + ", ".join(formatted) + "]"


def text_to_signal(text: str) -> np.ndarray:
    """
    Перетворити текст назад у numpy array.
    """
    data = json.loads(text)
    return np.array(data)


def create_prompt(signal_text: str, metadata: dict) -> str:
    """
    Сформувати prompt для LLM.
    """
    prompt = f"""Ви — експерт з обробки біомедичних сигналів. Ваше завдання — очистити ЕКГ сигнал від EMG шуму.

Метадані:
- Sampling rate: {metadata.get('fs', 500)} Hz
- Signal type: ECG
- Noise type: EMG (м'язовий шум)
- Signal length: {metadata.get('n_samples', 'unknown')} samples
- Normalized range: [-1, 1]

Вхідний сигнал (нормалізований, зашумлений): {signal_text}

Інструкції:
1. Зберігайте морфологію ЕКГ: P-хвиля, QRS-комплекс, T-хвиля.
2. Видаліть EMG шум, але не змінюйте форму сигналу.
3. Поверніть сигнал тієї ж довжини.
4. Формат відповіді: лише JSON масив чисел, наприклад: [0.1234, -0.5678, ...]
5. Не додавайте пояснення, коментарі або додатковий текст.

Очищений сигнал:"""
    return prompt


def validate_llm_output(output: str, expected_length: int) -> Tuple[bool, np.ndarray or None]:
    """
    Перевірити вихід LLM.
    Повертає: (is_valid, parsed_signal or None)
    """
    try:
        # Спробувати парсити як JSON
        data = json.loads(output.strip())
        if not isinstance(data, list):
            return False, None
        if len(data) != expected_length:
            return False, None
        # Перевірити, що всі елементи числові
        signal = np.array(data)
        if not np.issubdtype(signal.dtype, np.number):
            return False, None
        if np.any(np.isnan(signal)) or np.any(np.isinf(signal)):
            return False, None
        return True, signal
    except (json.JSONDecodeError, ValueError):
        return False, None


def reconstruct_signal(chunks: list, overlap: int, original_length: int) -> np.ndarray:
    """
    Склеїти chunks назад у повний сигнал з усередненням в зоні overlap.
    
    chunks: список (chunk_id, start, end, chunk_data)
    """
    reconstructed = np.zeros(original_length)
    weights = np.zeros(original_length)
    
    for _, start, end, chunk in chunks:
        reconstructed[start:end] += chunk
        weights[start:end] += 1
    
    # У зоні overlap усереднити
    reconstructed /= np.maximum(weights, 1)
    
    return reconstructed


def call_llm(prompt: str,
             model: str = "gpt-4",
             api_key: str = None,
             dry_run: bool = False) -> str:
    """Викликати LLM через OpenAI API.

    Якщо dry_run=True або немає ключа OPENAI_API_KEY, повертає "LLM" output,
    що імітує основу на вхідному масиві (тобто просто повертає той самий список).
    """
    if dry_run:
        # Простий мок: повернути список зі prompt-а
        import re
        m = re.search(r"\[.*\]", prompt, flags=re.S)
        if m:
            return m.group(0)
        return "[]"

    from openai import OpenAI

    if api_key is None:
        api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        # Якщо ключа нема, перейти в dry-run режим.
        print("[WARN] OPENAI_API_KEY не встановлено: переходимо в dry-run режим (повертається input). ")
        return call_llm(prompt, model=model, api_key=None, dry_run=True)

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,  # достатньо для 500-1000 чисел
        temperature=0.0  # детермінований
    )

    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    # Тест: нормалізація
    test_signal = np.array([0, 10, -20, 5, 0])
    norm = normalize_signal(test_signal, "max_abs")
    print(f"Оригінальний: {test_signal}")
    print(f"Нормалізований (max_abs): {norm}")
    print(f"Повернено: {denormalize_signal(norm, test_signal, 'max_abs')}")
