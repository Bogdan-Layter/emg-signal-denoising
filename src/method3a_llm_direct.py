"""Метод 3A: LLM Direct Denoising

Цей модуль виконує:
1) Розбиття сигналу на chunks з overlap
2) Нормалізація кожного chunk
3) Перетворення у текстовий формат
4) Виклик LLM для очищення
5) Валідація та денормалізація
6) Склеювання chunks назад
7) Візуалізація та порівняння

Запуск:
  python -m src.method3a_llm_direct --subset pilot --out-dir results/method3a --chunk-length 500 --overlap 50

"""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import DATA_PROCESSED, RESULTS_PLOTS
from utils import (
    load_pair, chunk_signal, normalize_chunk, denormalize_chunk,
    signal_to_text, create_prompt, validate_llm_output, reconstruct_signal,
    call_llm, compute_rmse, compute_snr, visualize_pair
)


def process_chunk_llm(chunk_data: np.ndarray,
                       chunk_id: str,
                       metadata: dict,
                       out_pair_dir: Path = None,
                       dry_run: bool = False,
                       save_io: bool = True) -> np.ndarray or None:
    """Обробити один chunk через LLM.

    Повертає очищений chunk (денормалізований) або None.
    """

    # Нормалізація
    chunk_norm, scale = normalize_chunk(chunk_data)

    # Перетворення у текст
    signal_text = signal_to_text(chunk_norm)

    # Створення prompt
    prompt = create_prompt(signal_text, metadata)

    # Зберегти input/prompt для ручного виклику LLM
    if out_pair_dir is not None and save_io:
        llm_io_dir = out_pair_dir / "llm_io"
        llm_io_dir.mkdir(parents=True, exist_ok=True)

        with open(llm_io_dir / f"chunk_{chunk_id}_prompt.txt", "w", encoding="utf-8") as f:
            f.write(prompt)

        with open(llm_io_dir / f"chunk_{chunk_id}_input.json", "w", encoding="utf-8") as f:
            json.dump({
                "chunk_id": chunk_id,
                "signal": chunk_norm.tolist(),
                "metadata": metadata
            }, f, indent=2)

    # Виклик LLM (або dry-run)
    if dry_run:
        llm_output = signal_text
    else:
        try:
            llm_output = call_llm(prompt, dry_run=dry_run)
            print(f"Chunk {chunk_id}: LLM output length: {len(llm_output)} chars")
        except Exception as e:
            print(f"Chunk {chunk_id}: Помилка виклику LLM: {e}")
            return None

    # Зберегти raw output
    if out_pair_dir is not None and save_io:
        llm_io_dir = out_pair_dir / "llm_io"
        with open(llm_io_dir / f"chunk_{chunk_id}_raw.txt", "w", encoding="utf-8") as f:
            f.write(llm_output)

    # Валідація
    is_valid, parsed_signal = validate_llm_output(llm_output, len(chunk_data))
    if not is_valid:
        print(f"Chunk {chunk_id}: Невалідний вихід LLM")
        return None

    # Зберегти parsed output (numpy)
    if out_pair_dir is not None and save_io:
        llm_io_dir = out_pair_dir / "llm_io"
        np.save(llm_io_dir / f"chunk_{chunk_id}_parsed.npy", parsed_signal)

    # Денормалізація
    return denormalize_chunk(parsed_signal, scale)


def process_pair_llm(pair_id: str,
                     chunk_length: int = 500,
                     overlap: int = 50,
                     out_root: Path = None,
                     dry_run: bool = False,
                     save_io: bool = True,
                     max_chunks: int = None) -> Dict:
    """Обробити одну пару через LLM."""
    pair = load_pair(pair_id)
    noisy = pair["noisy"]
    reference = pair["reference"]

    # Розбиття на chunks
    chunks = chunk_signal(noisy, chunk_length, overlap)
    print(f"Pair {pair_id}: {len(chunks)} chunks")

    # Метадані для prompt
    metadata = {
        "fs": 500,
        "n_samples": len(noisy),
        "chunk_length": chunk_length,
        "overlap": overlap
    }

    # Обробка кожного chunk
    processed_chunks = []
    failed_chunks = 0

    n_processed = 0
    for chunk_id, start, end, chunk_data in chunks:
        # Обробляти лише перші max_chunks, решта лишаються у вигляді noisy
        if max_chunks is not None and n_processed >= max_chunks:
            processed_chunks.append((chunk_id, start, end, chunk_data))
            continue

        processed = process_chunk_llm(
            chunk_data,
            chunk_id,
            metadata,
            out_pair_dir=out_root / pair_id if out_root is not None else None,
            dry_run=dry_run,
            save_io=save_io
        )

        if processed is not None:
            processed_chunks.append((chunk_id, start, end, processed))
        else:
            failed_chunks += 1
            # Якщо failed, використовувати оригінальний chunk
            processed_chunks.append((chunk_id, start, end, chunk_data))

        n_processed += 1

    print(f"Pair {pair_id}: {failed_chunks} failed chunks")

    # Склеювання
    x_llm = reconstruct_signal(processed_chunks, overlap, len(noisy))

    # Збереження
    out_pair_dir = out_root / pair_id
    out_pair_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_pair_dir / "x_noisy.npy", noisy)
    np.save(out_pair_dir / "x_llm.npy", x_llm)
    np.save(out_pair_dir / "x_ref.npy", reference)

    # Візуалізація
    plot_path = visualize_pair(reference, x_llm, f"{pair_id}_llm", out_root / "plots")

    # Помилка
    error = x_llm - reference
    np.save(out_pair_dir / "error.npy", error)

    fig, ax = plt.subplots(figsize=(12, 4))
    time = np.arange(len(error)) / 500
    ax.plot(time, error, linewidth=0.5, alpha=0.8)
    ax.set_title(f"Pair {pair_id}: LLM Denoising Error (llm - reference)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (μV)")
    ax.grid(True, alpha=0.3)
    error_plot = out_root / "plots" / f"{pair_id}_error.png"
    fig.savefig(error_plot, dpi=100)
    plt.close(fig)

    metrics = {
        "pair_id": pair_id,
        "chunk_length": chunk_length,
        "overlap": overlap,
        "n_chunks": len(chunks),
        "processed_chunks": n_processed,
        "failed_chunks": failed_chunks,
        "rmse": compute_rmse(reference, x_llm),
        "snr": compute_snr(reference, x_llm)
    }

    return metrics


def run_method3a(pairs_csv: Path,
                 out_dir: Path,
                 chunk_length: int = 500,
                 overlap: int = 50,
                 dry_run: bool = False,
                 save_io: bool = True,
                 max_chunks: int = None):
    """Запустити Method 3A на підмножині."""
    df_pairs = pd.read_csv(pairs_csv)
    
    results = []
    
    for _, row in df_pairs.iterrows():
        pair_id = row["pair_id"]
        print(f"\n=== Processing pair {pair_id} ===")
        
        try:
            metrics = process_pair_llm(
                pair_id,
                chunk_length=chunk_length,
                overlap=overlap,
                out_root=out_dir,
                dry_run=dry_run,
                save_io=save_io,
                max_chunks=max_chunks
            )
            results.append(metrics)
        except Exception as e:
            print(f"Error processing {pair_id}: {e}")
            results.append({
                "pair_id": pair_id,
                "error": str(e)
            })
    
    # Зберегти результати
    results_df = pd.DataFrame(results)
    results_path = out_dir / "method3a_results.csv"
    results_df.to_csv(results_path, index=False)
    
    print(f"\n✓ Результати збережено: {results_path}")
    
    # Статистика
    if "rmse" in results_df.columns:
        mean_rmse = results_df["rmse"].mean()
        mean_snr = results_df["snr"].mean()
        print(f"Mean RMSE: {mean_rmse:.4f}")
        print(f"Mean SNR: {mean_snr:.2f} dB")
    
    return results_path


def compare_methods(method1_results: Path, method3a_results: Path, out_dir: Path):
    """
    Порівняти Method 1 та 3A.
    """
    df1 = pd.read_csv(method1_results)
    df3a = pd.read_csv(method3a_results)
    
    # Об'єднати
    df_compare = pd.merge(df1, df3a, on="pair_id", suffixes=("_m1", "_m3a"))
    
    # Графік порівняння RMSE
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df_compare["rmse_m1"], df_compare["rmse_m3a"], alpha=0.7)
    ax.plot([df_compare["rmse_m1"].min(), df_compare["rmse_m1"].max()],
            [df_compare["rmse_m1"].min(), df_compare["rmse_m1"].max()],
            'r--', label='Equal performance')
    ax.set_xlabel("Method 1 RMSE")
    ax.set_ylabel("Method 3A RMSE")
    ax.set_title("Comparison: Method 1 vs Method 3A")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    compare_plot = out_dir / "comparison_rmse.png"
    fig.savefig(compare_plot, dpi=100)
    plt.close(fig)
    
    # Зберегти порівняння
    compare_path = out_dir / "comparison.csv"
    df_compare.to_csv(compare_path, index=False)
    
    print(f"✓ Порівняння збережено: {compare_path}")
    print(f"✓ Графік: {compare_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Method 3A: LLM Direct Denoising")
    parser.add_argument("--subset", choices=["pilot", "dev", "test"], default="pilot",
                        help="Підмножина для обробки")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Директорія для результатів")
    parser.add_argument("--chunk-length", type=int, default=500,
                        help="Довжина chunk у семплах")
    parser.add_argument("--overlap", type=int, default=50,
                        help="Overlap між chunks")
    parser.add_argument("--dry-run", action="store_true",
                        help="Не викликайте LLM, просто поверніть той самий chunk (для структури файлових результатів).")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Обробляти лише перші N chunks (інші залишаються noisy).")
    parser.add_argument("--save-llm-io", action="store_true", default=False,
                        help="Зберігати prompt/вхід/вихід для кожного chunk у папці llm_io.")
    parser.add_argument("--compare-with", type=Path,
                        help="Шлях до результатів Method 1 для порівняння")
    
    args = parser.parse_args()
    
    # Шлях до CSV підмножини
    subset_csv = Path("results/tables") / f"{args.subset}_pairs.csv"
    if not subset_csv.exists():
        print(f"Файл {subset_csv} не знайдено. Спочатку запустіть step_0_data_preparation.py")
        exit(1)
    
    # Запуск
    results_path = run_method3a(
        subset_csv,
        args.out_dir,
        chunk_length=args.chunk_length,
        overlap=args.overlap,
        dry_run=args.dry_run,
        save_io=args.save_llm_io,
        max_chunks=args.max_chunks
    )
    
    # Порівняння
    if args.compare_with:
        compare_methods(args.compare_with, results_path, args.out_dir)