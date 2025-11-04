import sys
import time
from typing import Callable

import hydra
import logging
import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from op_utils import (
    load_image_tensor,
    image_capture_to_tensor,
)
from data_loaders import LiveVideoFeed

log = logging.getLogger(__name__)


def compute_anomaly_map(
    image: torch.Tensor,
    feature_extractor: Callable,
    stat_method: Callable,
) -> torch.Tensor:
    features: torch.Tensor = feature_extractor(image)
    # different fe have different output sizes, features might be normalized accross dim 3, 4
    # features = features / (features.shape[0] * features.shape[1])
    age = stat_method(features)
    return age


def getOutputShape(input_shape, function: Callable, device) -> tuple | None:
    r = function(torch.zeros(input_shape, device=device))
    if type(r) is torch.Tensor:
        return r.size()
    print(f"Unkown return type {type(r)}")
    return None


def run_anomaly_detection(dataset, cfg: DictConfig):
    fe = instantiate(cfg.fe.params)
    sc = instantiate(cfg.sc.method)
    try:
        log.info(
            f"fe output shape: {getOutputShape([1, 3, *cfg.image_size], fe, cfg.device)}"
        )
    except Exception:
        print("Can't determine output shape, because input shape is not specified.")
    if cfg.profiler == "delta_t":
        times = []
        for in_image_path in tqdm(dataset):
            image = load_image_tensor(in_image_path, cfg.image_size, device=cfg.device)
            t_start = time.time()
            anomaly_map = compute_anomaly_map(image, fe, sc)
            torch.cuda.synchronize()
            times.append(time.time() - t_start)
            dataset.save_output(anomaly_map, in_image_path)
        log.info(f"avg time: {np.mean(times[3:]) * 1000}ms - 3 entries warmup")
        return

    with profile(
        schedule=torch.profiler.schedule(
            wait=2, warmup=2, active=len(dataset) - 4, repeat=1
        ),
        on_trace_ready=(lambda p: trace_handler(p, cfg)),
        with_stack=(
            cfg.profiler == "torch_stack"
        ),  # turn off for performance benchmarking
        # record_shapes=True,
        # profile_memory=True,
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],  # record_shapes=True,
        experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True),  # type: ignore
    ) as profiler:
        for in_image_path in tqdm(dataset):
            image = load_image_tensor(in_image_path, cfg.image_size, device=cfg.device)
            with torch.profiler.record_function("Anomaly computation"):
                anomaly_map = compute_anomaly_map(image, fe, sc)
            dataset.save_output(anomaly_map, in_image_path)
            profiler.step()


def trace_handler(p, cfg):
    log.info(p.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    log.info(p.key_averages().table(sort_by="cpu_time_total", row_limit=10))
    log.info(torch.cuda.memory_summary())
    if cfg.profiler == "torch_stack":
        p.export_stacks("profiler_cuda_stacks.txt", "self_cuda_time_total")
        p.export_stacks("profiler_cpu_stacks.txt", "self_cpu_time_total")
        p.export_chrome_trace("trace_" + str(p.step_num) + ".json")
        log.info("exported cuda and cpu stack times")


def run_live_anomaly_detection(video_feed: LiveVideoFeed, cfg: DictConfig):
    assert cfg.dataset.name == "live"

    fe = instantiate(cfg.fe.params)
    sc = instantiate(cfg.sc.method)

    anomaly_map = torch.zeros([1, 3, *cfg.image_size])
    fps = 0
    lastFrameTimestamp = time.time()
    for cv2_image in video_feed:
        cv2_image = cv2_image[:, ::-1, :]  # Flip horizontally
        image = image_capture_to_tensor(cv2_image, cfg.image_size, cfg.device)
        if video_feed.compute_anomalies:
            anomaly_map = compute_anomaly_map(image, fe, sc)
        video_feed.show_output(image, anomaly_map)
        now = time.time()
        if now > lastFrameTimestamp:  # avoid div0
            fps = (fps * 9 + 1 / (now - lastFrameTimestamp)) / 10
        lastFrameTimestamp = now
        sys.stdout.write(f"\rfps: {fps:.2f} - max error: {anomaly_map.max():.4f}")
        sys.stdout.flush()


@hydra.main(version_base=None, config_path="conf", config_name="base")
def my_app(cfg: DictConfig) -> None:
    numba_logger = logging.getLogger("numba")
    numba_logger.setLevel(logging.WARNING)
    log.info(OmegaConf.to_yaml(cfg))
    data_manager = instantiate(cfg.dataset.data_manager)
    if cfg.dataset.name == "live":
        run_live_anomaly_detection(data_manager, cfg)
    else:
        run_anomaly_detection(data_manager, cfg)
    data_manager.run_evaluation()


if __name__ == "__main__":
    my_app()
