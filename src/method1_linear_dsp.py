"""Метод 1: Класичний лінійний DSP (baseline)

Цей модуль виконує:
1) band-pass фільтрацію (0.5–X Hz)
2) згладжування Savitzky–Golay
3) збереження проміжних результатів
4) підбір параметрів на dev-піднаборі

Запуск:
  python -m src.method1_linear_dsp --subset dev --out-dir results/method1

"""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, RESULTS_PLOTS
from utils import (
    load_pair, bandpass_filter, savgol_smooth, compute_rmse, compute_snr,
    plot_filters
)


def process_pair(pair_id: str,
                 lowcut: float,
                 highcut: float,
                 sg_window: int,
                 sg_poly: int,
                 out_root: Path) -> Dict:
    """Обробити одну пару: bandpass + SavGol + збереження файлів та графіків."""
    pair = load_pair(pair_id)
    noisy = pair["noisy"]
    reference = pair["reference"]

    # Bandpass
    noisy_bp = bandpass_filter(noisy, fs=500.0, lowcut=lowcut, highcut=highcut)

    # Smooth
    noisy_lin = savgol_smooth(noisy_bp, window_length=sg_window, polyorder=sg_poly)

    # Зберегти результати
    out_pair_dir = out_root / pair_id
    out_pair_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_pair_dir / "x_noisy.npy", noisy)
    np.save(out_pair_dir / "x_bp.npy", noisy_bp)
    np.save(out_pair_dir / "x_lin.npy", noisy_lin)
    np.save(out_pair_dir / "x_ref.npy", reference)

    # Графіки
    plot_dir = out_root / "plots" / pair_id
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_filters(reference, noisy, noisy_lin, pair_id, plot_dir)

    metrics = {
        "pair_id": pair_id,
        "lowcut": lowcut,
        "highcut": highcut,
        "sg_window": sg_window,
        "sg_poly": sg_poly,
        "rmse": compute_rmse(reference, noisy_lin),
        "snr": compute_snr(reference, noisy_lin)
    }

    return metrics


def run_tuning(pairs_csv: Path,
               out_dir: Path,
               lowcut: float = 0.5,
               highcut_list: list = [35.0, 40.0, 45.0],
               sg_windows: list = [5, 7, 9, 11],
               sg_poly: int = 2):
    """Підібрати найкращі параметри на development set."""
    df_pairs = pd.read_csv(pairs_csv)

    results = []

    for highcut in highcut_list:
        for sg_window in sg_windows:
            print(f"\n=== tuning: highcut={highcut}Hz, sg_window={sg_window}, sg_poly={sg_poly} ===")

            metrics_list = []
            for _, row in df_pairs.iterrows():
                pair_id = row["pair_id"]
                try:
                    m = process_pair(
                        pair_id,
                        lowcut=lowcut,
                        highcut=highcut,
                        sg_window=sg_window,
                        sg_poly=sg_poly,
                        out_root=out_dir
                    )
                    metrics_list.append(m)
                except Exception as e:
                    print(f"  ✗ {pair_id}: {e}")

            if not metrics_list:
                continue

            metrics_df = pd.DataFrame(metrics_list)
            mean_rmse = metrics_df["rmse"].mean()
            mean_snr = metrics_df["snr"].mean()

            results.append({
                "highcut": highcut,
                "sg_window": sg_window,
                "sg_poly": sg_poly,
                "mean_rmse": mean_rmse,
                "mean_snr": mean_snr,
                "n_pairs": len(metrics_df)
            })

            # Зберегти per-pair метрики для цього набору параметрів
            metrics_df.to_csv(out_dir / f"metrics_highcut_{highcut}_sg_{sg_window}.csv", index=False)

    results_df = pd.DataFrame(results)
    results_df.sort_values(by=["mean_rmse"], inplace=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "tuning_results.csv", index=False)

    print("\n=== Tuning completed ===")
    print(results_df.head(10))

    return results_df


def run_evaluation(pairs_csv: Path,
                   out_dir: Path,
                   lowcut: float,
                   highcut: float,
                   sg_window: int,
                   sg_poly: int):
    """Обчислити метрики для кожної пари з фіксованими параметрами."""
    df_pairs = pd.read_csv(pairs_csv)

    metrics_list = []
    for _, row in df_pairs.iterrows():
        pair_id = row["pair_id"]
        try:
            m = process_pair(
                pair_id,
                lowcut=lowcut,
                highcut=highcut,
                sg_window=sg_window,
                sg_poly=sg_poly,
                out_root=out_dir
            )
            metrics_list.append(m)
        except Exception as e:
            print(f"  ✗ {pair_id}: {e}")

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv(out_dir / "metrics_per_pair.csv", index=False)

    print(f"\n✓ Evaluation saved: {out_dir / 'metrics_per_pair.csv'}")
    return metrics_df


def main():
    parser = argparse.ArgumentParser(description="Method 1: Classic linear DSP baseline")
    parser.add_argument("--subset", choices=["pilot", "dev", "test"], default="dev",
                        help="Який набір пар використовувати")
    parser.add_argument("--out-dir", type=Path, default=Path("results/method1"),
                        help="Де зберігати результати")
    parser.add_argument("--highcuts", type=float, nargs="+", default=[35.0, 40.0, 45.0],
                        help="Верхні межі bandpass (Hz)")
    parser.add_argument("--sg-windows", type=int, nargs="+", default=[5, 7, 9, 11],
                        help="Параметри SavGol вікна")
    parser.add_argument("--sg-poly", type=int, default=2,
                        help="Polynom order for SavGol")
    parser.add_argument("--lowcut", type=float, default=0.5,
                        help="Lower cutoff frequency (Hz)")
    parser.add_argument("--eval", action="store_true",
                        help="Запустити evaluation (fixed params) і зберегти метрики per pair")

    args = parser.parse_args()

    # Визначити файл пар
    pairs_file = Path("results/tables") / f"{args.subset}_pairs.csv"
    if not pairs_file.exists():
        raise FileNotFoundError(f"Не знайдено файл пар: {pairs_file}")

    out_subdir = args.out_dir / args.subset
    out_subdir.mkdir(parents=True, exist_ok=True)

    if args.eval:
        run_evaluation(
            pairs_csv=pairs_file,
            out_dir=out_subdir,
            lowcut=args.lowcut,
            highcut=args.highcuts[0],
            sg_window=args.sg_windows[0],
            sg_poly=args.sg_poly
        )
    else:
        run_tuning(
            pairs_csv=pairs_file,
            out_dir=out_subdir,
            lowcut=args.lowcut,
            highcut_list=args.highcuts,
            sg_windows=args.sg_windows,
            sg_poly=args.sg_poly
        )


if __name__ == "__main__":
    main()
