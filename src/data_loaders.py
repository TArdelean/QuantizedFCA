from pathlib import Path

import torch
from op_utils import normalize, overlay, tensor_to_image
import tifffile as tiff
from PIL import Image
import numpy as np
import cv2

from torch.utils.data import Dataset, IterableDataset

from evaluation import evaluate_experiment


class StandardFormatDataset(Dataset):
    def __init__(
        self,
        data_dir,
        out_dir,
        objects,
        paddings=(100,),
        pro_integration_limit=0.3,
        resize=False,
    ):
        super(StandardFormatDataset, self).__init__()
        self.data_dir = Path(data_dir)
        self.out_dir = Path(out_dir)
        self.objects = objects

        self.paddings = paddings
        self.resize = resize
        self.pro_integration_limit = pro_integration_limit

        self.in_image_paths = self.get_input_paths()

    def __getitem__(self, index):
        in_image_path = self.in_image_paths[index]
        return in_image_path

    def __len__(self):
        return len(self.in_image_paths)

    def get_input_paths(self):
        in_image_paths = []
        for obj in self.objects:
            in_obj_path = self.data_dir / obj / "test"
            for defect in sorted(in_obj_path.iterdir()):
                in_image_paths.extend(sorted(list(defect.iterdir())))
        return in_image_paths

    def save_output(self, age: torch.Tensor, in_image_path):
        np_age = age.cpu().numpy()
        obj, _, defect, _ = in_image_path.parts[-4:]
        stem = in_image_path.stem
        out_def_path = self.out_dir / obj / "test" / defect
        vis_def_path = self.out_dir / obj / "visualize" / defect
        out_def_path.mkdir(parents=True, exist_ok=True)
        vis_def_path.mkdir(parents=True, exist_ok=True)

        tiff.imwrite(out_def_path / f"{stem}.tiff", np_age)
        # Save for visualization
        vis = (np_age - np_age.min()) / (np_age.max() - np_age.min()) * 255
        Image.fromarray(vis.astype(np.uint8)).save(vis_def_path / f"{stem}.jpg")

    def run_evaluation(self):
        args = {
            "dataset_base_dir": str(self.data_dir),
            "anomaly_maps_dir": str(self.out_dir),
            "output_dir": str(self.out_dir),
            "evaluated_objects": self.objects,
            "pro_integration_limit": self.pro_integration_limit,
            "resize": self.resize if self.resize else 0,
        }
        args = type("dict_as_obj", (object,), args)  # Object from dict
        for padding in self.paddings:
            args.padding = padding
            evaluate_experiment.main(args)


class LiveVideoFeed(IterableDataset):
    def __init__(
        self, image_size, camera=0, crop=20, anomaly_threshold=1.5
    ):
        self.camera = camera
        self.image_size = image_size
        self.crop = crop
        self.compute_anomalies = True
        self.isOverlay = False
        self.threshold = anomaly_threshold
        self.heatmap = None

        self.capture = cv2.VideoCapture(camera)
        if type(image_size) is list or type(image_size) is tuple:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, image_size[0])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, image_size[1])

        if not self.capture.isOpened():
            print("Error establishing connection")

        frame_size = [int(self.capture.get(3)), int(self.capture.get(4))]
        print(f"Input stream of size {frame_size} scaled to {image_size}")
        print(f"Video output size {[a - crop - crop for a in frame_size]}")

        print("Press j to decrease the threshold")
        print("Press k to increase the threshold")
        print("Press ESC to quit ...")

        cv2.namedWindow("Live anomaly detection", cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.imshow("Live anomaly detection", np.zeros((2400, 900, 3)))
        cv2.resizeWindow("Live anomaly detection", 2400, 900)

    def __del__(self):
        self.capture.release()
        cv2.destroyAllWindows()

    def __iter__(self):
        return self

    def __next__(self):
        if self.capture.isOpened():
            ret, image = self.capture.read()
            if ret:
                return image
            return torch.zeros([1, 3, *self.image_size])
        else:
            raise StopIteration

    def handle_key(self, key):
        if key == -1:
            return
        elif key == 27 or chr(key) == "q":
            self.capture.release()
        elif chr(key) == "o":
            self.isOverlay = not self.isOverlay
        elif chr(key) == "k":
            self.threshold += 0.1
        elif chr(key) == "j":
            self.threshold = max(self.threshold - 0.1, 0)

    def show_output(self, image, age: torch.Tensor):
        if cv2.getWindowProperty("Live anomaly detection", cv2.WND_PROP_VISIBLE) < 1:
            self.capture.release()
            return
        img_prev_in = cv2.cvtColor(tensor_to_image(image), cv2.COLOR_BGR2RGB)
        h, w, c = img_prev_in.shape
        img_prev_in = img_prev_in[self.crop: -self.crop, self.crop: -self.crop]

        anomaly_map: np.ndarray = age.cpu().numpy() * 10
        anomaly_map = cv2.resize(anomaly_map, dsize=(w, h), interpolation=cv2.INTER_LINEAR)
        anomaly_map = anomaly_map[self.crop: -self.crop, self.crop: -self.crop]
        anomaly_norm = (normalize(anomaly_map, n_max=self.threshold) * 255).astype(np.uint8)
        self.heatmap = cv2.applyColorMap(anomaly_norm, cv2.COLORMAP_HOT)

        if self.isOverlay:
            mask = np.where(anomaly_map > self.threshold, 1, 0)
            self.heatmap = overlay(img_prev_in, anomaly_norm * mask, (255, 10, 10), 0.5)

        os = (1200, 900)
        cv2.imshow(
            "Live anomaly detection",
            np.concatenate(
                (
                    cv2.resize(img_prev_in, os),
                    cv2.resize(self.heatmap, os),
                ),
                axis=1,
            ),
        )
        key = cv2.waitKey(25)
        self.handle_key(key)

    def run_evaluation(self):
        pass
