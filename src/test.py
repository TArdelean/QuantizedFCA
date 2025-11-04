import glob
import torch
import matplotlib.cm as cm
from PIL import Image
from tqdm import tqdm

from sc_methods import ScQFCA
from op_utils import load_image_tensor
from feature_extractors import WideResnetExtractor


def tensor_to_heatmap(t: torch.Tensor, pad=10) -> Image.Image:
    np_im = t.cpu().numpy()[pad:-pad, pad:-pad]
    np_im = (np_im - np_im.min()) / (np_im.max() - np_im.min())
    cma = cm.Reds(np_im, bytes=True)
    return Image.fromarray(cma, "RGBA").convert("RGB")


def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Running in GPU mode.")
    else:
        device = torch.device("cpu")
        print("Running in CPU mode!")
    feature_extractor = WideResnetExtractor(device=device)

    sc = ScQFCA((9, 9), nr_bins=16, sigma_s=1.0, sigma_p='avg')

    for png_file in tqdm(glob.glob("example/*[0-9][0-9][0-9].png", recursive=False)):
        image = load_image_tensor(png_file, "original", device)
        features = feature_extractor(image)
        tqdm.write(f"Feature shape: {list(features.shape)}")
        a = sc(features)

        a_result = tensor_to_heatmap(a, pad=10)
        a_result.save(png_file.replace(".png", "_out.png"))


if __name__ == "__main__":
    main()
