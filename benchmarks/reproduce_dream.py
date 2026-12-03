"""Reproduce the upstream DREAM M6 example on CPU (separate optional environment)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

SHA256 = "b52fcf490bd281fac2fce8096bd2e8c26a6097f951dac73c0f1f87bb319f429d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    upstream = args.upstream.resolve()
    checkpoint = upstream / "Result/DOSY/last.ckpt"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit("Incorrect checkpoint SHA256; fetch the pinned Git LFS object.")
    import numpy as np
    from scipy.io import loadmat
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, str(upstream))
    os.environ["TYPE"] = "DOSY"
    os.chdir(upstream)
    from model import model
    from post_process.utils import load_data, preprocess_data, process_result, result_process

    model.DEVICE = torch.device("cpu")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = model.DReaM_net(**weights.get("hyper_parameters", {}))
    net.load_state_dict(weights["state_dict"], strict=True)
    del weights
    net.prepare_for_testing()
    data = load_data("M6")
    hard, rate, interp, var_rate, expand = result_process("M6")
    values = preprocess_data(data["NmrData"], interp)
    with torch.inference_mode():
        mean, var = net(torch.as_tensor(values / values[:, :, :1], dtype=torch.float32))
        mean, std = mean.squeeze().numpy(), var.sqrt().squeeze().numpy()
    scale = (values[:, :, 0] / np.max(values[:, :, 0], axis=1, keepdims=True)).T / model.config.mul_label
    mean, std = mean * scale, std * scale
    mean[mean < mean.max(axis=1, keepdims=True) * rate] = 0
    std[std < std.max(axis=1, keepdims=True) * var_rate] = 0
    mean[mean < mean.max() * hard] = 0
    std[std < std.max() * 0.02] = 0
    std, _, _ = process_result(mean, data["ppm"], std, data["idx_peaks"], data["HNMR"], expand)
    ref = loadmat("MATLAB/Result/M6_Result.mat")
    summary = {"checkpoint_sha256": SHA256, "torch": torch.__version__, "input_shape": list(values.shape)}
    for name, result in (("Z", mean), ("var", std)):
        expected = ref[name]
        if result.shape != expected.shape or not np.isfinite(result).all():
            raise SystemExit(f"Shape or finiteness failure: {name}")
        diff = np.linalg.norm(result - expected) / np.linalg.norm(expected)
        summary[name] = {"shape": list(result.shape), "relative_l2": float(diff),
                         "max_abs": float(np.max(np.abs(result - expected)))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(output.read_text(), end="")
    return int(any(summary[key]["relative_l2"] > 1e-3 for key in ("Z", "var")))


if __name__ == "__main__":
    raise SystemExit(main())
