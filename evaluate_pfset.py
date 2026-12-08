import argparse
import os
import re
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
import omegaconf
import pandas as pd
import pytorch3d.ops
import torch
from loguru import logger
from omegaconf import DictConfig
from tqdm import tqdm

from evaluate import _select_niters_for_noise, apply_scdiff_inference_defaults, patch_based_denoise
from models.evaluation import normalize_pcl, normalize_sphere
from models.model_loader import load_diffusion
from models.train_utils import set_seed
from utils.utils import NormalizeUnitSphere, write_array_to_xyz


NOISE_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<noise>\d+(?:\.\d+)?)$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="./data/objects/PFSet",
        help="Path to the PFSet dataset root.",
    )
    parser.add_argument("--data_path", type=str, default=None, help="Path to PFSet noisy xyz files.")
    parser.add_argument("--gt_xyz_dir", type=str, default=None, help="Path to PFSet ground-truth xyz files.")
    parser.add_argument("--output_root", type=str, default="./output_objects", help="Output root directory.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the model checkpoint.",
    )
    parser.add_argument("--save_title", type=str, default="SCDiff", help="Experiment title in output paths.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--k", type=int, default=3, help="Patch oversampling factor.")
    parser.add_argument("--use_ema", action="store_true", help="Use EMA model for prediction.")
    parser.add_argument("--save_intermediate", action="store_true", help="Save intermediate steps.")
    parser.add_argument("--gpu", type=str, default="cuda:0", help="GPU to use.")
    parser.add_argument("--steps", type=int, default=None, help="Number of reverse diffusion steps.")
    parser.add_argument("--niters", type=int, default=1, help="Number of outer denoising iterations.")
    parser.add_argument(
        "--niters_noise_levels",
        type=float,
        nargs="*",
        default=None,
        help="Kept for compatibility with evaluate_objects.py.",
    )
    parser.add_argument("--outlier_k", type=int, default=16, help="kNN size for mild outlier suppression.")
    parser.add_argument("--outlier_alpha", type=float, default=2.75, help="Std-based threshold for outlier repair.")
    parser.add_argument("--disable_outlier_suppression", action="store_true", help="Disable mild outlier repair.")
    parser.add_argument("--distribution_type", default="none")
    args = parser.parse_args()

    cfg_path = os.path.join(os.path.dirname(args.model_path), "opt.yaml")
    cfg = omegaconf.OmegaConf.load(cfg_path)
    cfg = omegaconf.OmegaConf.merge(cfg, omegaconf.OmegaConf.create(vars(args)))
    if cfg.data_path is None:
        cfg.data_path = os.path.join(cfg.data_root, "Test_xyz")
    if cfg.gt_xyz_dir is None:
        cfg.gt_xyz_dir = os.path.join(cfg.data_root, "TestGroundTruth_xyz")
    cfg.restart = False
    cfg.local_rank = 0
    apply_scdiff_inference_defaults(cfg)
    return cfg


def input_iter(input_dir: str) -> Generator[Dict[str, Any], None, None]:
    for fn in sorted(os.listdir(input_dir)):
        if not fn.endswith(".xyz"):
            continue
        input_path = os.path.join(input_dir, fn)
        pcl_noisy = torch.FloatTensor(np.loadtxt(input_path, dtype=np.float32, ndmin=2)[:, :3])
        pcl_noisy, center, scale = NormalizeUnitSphere.normalize(pcl_noisy)
        yield {
            "pcl_noisy": pcl_noisy,
            "name": fn[:-4],
            "center": center,
            "scale": scale,
            "input_path": input_path,
        }


def _make_run_title(cfg: DictConfig) -> str:
    run_title = str(cfg.save_title)
    if cfg.use_ema:
        run_title += "_ema"

    current_niters = max(1, int(cfg.get("niters", 1)))
    if current_niters > 1:
        run_title += f"_niters_{current_niters}_steps_{cfg.steps}"
    else:
        run_title += f"_steps_{cfg.steps}"
    return run_title


def _split_noise_suffix(name: str) -> Tuple[str, Optional[float]]:
    match = NOISE_SUFFIX_RE.match(name)
    if match is None:
        return name, None
    return match.group("base"), float(match.group("noise"))


def _build_gt_index(gt_xyz_dir: str) -> Dict[str, str]:
    gt_index = {}
    for fn in sorted(os.listdir(gt_xyz_dir)):
        if fn.endswith(".xyz"):
            stem = os.path.splitext(fn)[0]
            gt_index[stem.lower()] = os.path.join(gt_xyz_dir, fn)
    return gt_index


def _find_gt_path(gt_index: Dict[str, str], name: str) -> Tuple[Optional[str], Optional[str], Optional[float]]:
    if name.lower() in gt_index:
        return gt_index[name.lower()], name, None

    base_name, noise = _split_noise_suffix(name)
    if base_name.lower() in gt_index:
        return gt_index[base_name.lower()], base_name, noise

    return None, base_name, noise


def _load_xyz(path: str) -> torch.Tensor:
    return torch.FloatTensor(np.loadtxt(path, dtype=np.float32, ndmin=2)[:, :3])


@torch.no_grad()
def evaluate_pfset_predictions(
    records: List[Dict[str, Any]],
    gt_xyz_dir: str,
    output_dir: str,
    experiment_name: str,
    device: str = "cuda",
) -> pd.DataFrame:
    gt_index = _build_gt_index(gt_xyz_dir)
    rows = []

    for record in tqdm(records, desc="Evaluate PFSet"):
        name = record["name"]
        gt_path, gt_name, noise = _find_gt_path(gt_index, name)
        if gt_path is None:
            logger.warning(f"GT xyz not found for {name}, skipped.")
            continue

        pred = _load_xyz(record["output_path"]).to(device)
        gt = _load_xyz(gt_path).to(device)

        gt_norm, center, scale = normalize_sphere(gt.unsqueeze(0))
        pred_norm = normalize_pcl(pred.unsqueeze(0), center=center, scale=scale)
        mse_nn = pytorch3d.ops.knn_points(pred_norm, gt_norm, K=1).dists.mean().item()
        reverse = pytorch3d.ops.knn_points(gt_norm, pred_norm, K=1).dists.mean().item()
        cd = mse_nn + reverse

        rows.append(
            {
                "name": name,
                "gt_name": gt_name,
                "noise": noise,
                "cd": cd,
                "mse_nn": mse_nn,
                "pred_points": pred.shape[0],
                "gt_points": gt.shape[0],
                "input_path": record["input_path"],
                "output_path": record["output_path"],
                "gt_path": gt_path,
            }
        )

    metrics = pd.DataFrame(rows)
    metrics_path = os.path.join(output_dir, "Metrics_PFSet.csv")
    metrics.to_csv(metrics_path, index=False, float_format="%.12f")
    logger.info(f"PFSet metrics saved to {metrics_path}")

    noise_summary_path = os.path.join(output_dir, "Metrics_PFSet_by_noise.csv")
    if metrics.empty:
        noise_summary = pd.DataFrame(columns=["method", "noise", "cd(mean)", "mse_nn(mean)", "num_shapes", "num_mse_nn"])
    else:
        noise_summary = (
            metrics.groupby("noise", dropna=False)
            .agg(
                **{
                    "cd(mean)": ("cd", "mean"),
                    "mse_nn(mean)": ("mse_nn", "mean"),
                    "num_shapes": ("name", "count"),
                    "num_mse_nn": ("mse_nn", "count"),
                }
            )
            .reset_index()
            .sort_values("noise", na_position="last")
        )
        noise_summary.insert(0, "method", experiment_name)
    noise_summary.to_csv(noise_summary_path, index=False, float_format="%.12f")
    logger.info(f"PFSet noise summary saved to {noise_summary_path}")

    if metrics.empty:
        summary = pd.DataFrame(columns=["method", "cd(mean)", "mse_nn(mean)", "num_shapes", "num_mse_nn"])
    else:
        mse_valid = metrics["mse_nn"].dropna()
        summary = pd.DataFrame(
            [
                {
                    "method": experiment_name,
                    "cd(mean)": metrics["cd"].mean(),
                    "mse_nn(mean)": mse_valid.mean() if not mse_valid.empty else np.nan,
                    "num_shapes": len(metrics),
                    "num_mse_nn": len(mse_valid),
                }
            ]
        )

    summary_path = os.path.join(output_dir, "Summary_PFSet.csv")
    summary.to_csv(summary_path, index=False, float_format="%.12f")
    logger.info(f"PFSet summary saved to {summary_path}")
    return metrics


@torch.no_grad()
def sample_pfset(cfg: DictConfig) -> None:
    set_seed(cfg)
    torch.cuda.manual_seed_all(cfg.training.seed)
    torch.backends.cudnn.benchmark = True

    model, _ = load_diffusion(cfg)
    model.eval()

    run_title = _make_run_title(cfg)
    output_dir = os.path.join(cfg.output_root, "PFSet", run_title)
    output_pcl_dir = os.path.join(output_dir, "pcl")
    current_niters = _select_niters_for_noise(0.0, cfg)
    records = []

    for data in input_iter(cfg.data_path):
        logger.info(f"Processing {data['name']}")
        pcl_next = data["pcl_noisy"].cuda()
        all_iter_steps: List[Tuple[int, torch.Tensor]] = []

        for iter_idx in range(current_niters):
            pcl_next, pcl_next_steps = patch_based_denoise(
                model=model,
                pcl_noisy=pcl_next,
                patch_size=cfg.data.get("npoints", 2048),
                seed_k=cfg.k,
                cfg=cfg,
                save_intermediate=cfg.save_intermediate,
            )
            if cfg.save_intermediate and pcl_next_steps is not None:
                all_iter_steps.append((iter_idx, pcl_next_steps))

        pcl_denoised = pcl_next.cpu()
        pcl_denoised = pcl_denoised * data["scale"] + data["center"]

        save_path = os.path.join(output_pcl_dir, data["name"] + ".xyz")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        write_array_to_xyz(save_path, pcl_denoised.numpy())
        records.append({"name": data["name"], "input_path": data["input_path"], "output_path": save_path})

        if cfg.save_intermediate and all_iter_steps:
            single_iter = len(all_iter_steps) == 1
            for iter_idx, iter_steps in all_iter_steps:
                for step, item in enumerate(iter_steps):
                    step_points = item.cpu()
                    step_points = step_points * data["scale"] + data["center"]
                    file_name = data["name"] + f"_{step}.xyz"
                    if single_iter:
                        out_path = os.path.join(output_dir, "steps", data["name"], file_name)
                    else:
                        out_path = os.path.join(output_dir, "steps", data["name"], f"iter_{iter_idx + 1}", file_name)
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    write_array_to_xyz(out_path, step_points.numpy())

    evaluate_pfset_predictions(
        records=records,
        gt_xyz_dir=cfg.gt_xyz_dir,
        output_dir=output_dir,
        experiment_name=run_title,
        device="cuda",
    )


def main():
    opt = parse_args()
    sample_pfset(opt)


if __name__ == "__main__":
    main()
