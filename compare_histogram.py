import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.transforms import ToTensor

# 導入改進後的模組與模型
from model import myModel, GrayWorldRetinex as ImprovedGrayWorldRetinex


class OriginalGrayWorldRetinex(nn.Module):
    """原始未適當約束極值的 Retinex 模組（用於對比實驗）"""
    def __init__(self, eps=1e-6):
        super(OriginalGrayWorldRetinex, self).__init__()
        self.eps = eps

    def forward(self, x):
        B, C, H, W = x.shape
        mean = x.mean(dim=(2, 3), keepdim=True)
        gray_mean = mean.mean(dim=1, keepdim=True)
        gain = gray_mean / (mean + self.eps)  # 未受限的增益，暗色通道容易暴衝
        x = x * gain
        x_log = torch.log(x + self.eps)
        x_log = x_log - x_log.mean(dim=(2, 3), keepdim=True)
        x_out = torch.exp(x_log)
        x_min = x_out.amin(dim=(-2, -1), keepdim=True)
        x_max = x_out.amax(dim=(-2, -1), keepdim=True)
        x_out = (x_out - x_min) / (x_max - x_min + self.eps)  # 極值敏感的硬性 min-max 正規化
        return x_out


def plot_rgb_histogram(ax, img_np, title):
    """繪製 RGB 三通道直方圖與統計數據"""
    colors = ("red", "green", "blue")
    channel_names = ("R", "G", "B")
    
    for i, (color, name) in enumerate(zip(colors, channel_names)):
        channel_data = img_np[:, :, i].ravel()
        hist, bins = np.histogram(channel_data, bins=256, range=(0.0, 1.0))
        ax.plot(bins[:-1], hist, color=color, alpha=0.7, label=f"{name} (mean: {channel_data.mean():.2f})")
    
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim([0.0, 1.0])
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Pixel Count")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.5)


def run_histogram_comparison(img_path, save_path="output/histogram_comparison.png", ckpt_path=None):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 1. 載入輸入圖片
    raw_img = Image.open(img_path).convert("RGB")
    transform = ToTensor()
    input_tensor = transform(raw_img).unsqueeze(0)  # [1, 3, H, W]

    # 2. 初始化原始與改進後的 Retinex 模組
    orig_retinex = OriginalGrayWorldRetinex()
    imp_retinex = ImprovedGrayWorldRetinex()

    with torch.no_grad():
        orig_ret_out = torch.clamp(orig_retinex(input_tensor), 0.0, 1.0)
        imp_ret_out = torch.clamp(imp_retinex(input_tensor), 0.0, 1.0)

    # 轉為 numpy (H, W, C)
    input_np = input_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    orig_ret_np = orig_ret_out.squeeze(0).permute(1, 2, 0).cpu().numpy()
    imp_ret_np = imp_ret_out.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # 3. 若提供模型權重，則比較完整模型輸出
    imp_model_np = None
    if ckpt_path and os.path.exists(ckpt_path):
        model = myModel(use_white_balance=True)
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint if isinstance(checkpoint, dict) and "state_dict" not in checkpoint else checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        with torch.no_grad():
            model_out = torch.clamp(model(input_tensor), 0.0, 1.0)
            imp_model_np = model_out.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # 4. 繪製對比圖
    num_rows = 4 if imp_model_np is not None else 3
    fig, axes = plt.subplots(num_rows, 2, figsize=(12, 3.5 * num_rows))
    fig.suptitle("Extreme Value Suppression & RGB Histogram Comparison (Original vs. Improved)", fontsize=13, fontweight="bold")

    # (A) 原始輸入圖
    axes[0, 0].imshow(input_np)
    axes[0, 0].set_title("Input Underwater Image", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")
    plot_rgb_histogram(axes[0, 1], input_np, "Input Image RGB Histogram")

    # (B) 原始方法 (Unstable Retinex)
    axes[1, 0].imshow(orig_ret_np)
    axes[1, 0].set_title("Original Method (Unconstrained Retinex)", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")
    plot_rgb_histogram(axes[1, 1], orig_ret_np, "Original Method RGB Histogram (Unstable Spikes)")

    # (C) 改進後方法 (Stabilized Retinex)
    axes[2, 0].imshow(imp_ret_np)
    axes[2, 0].set_title("Improved Method (Bounded & Robust Retinex)", fontsize=11, fontweight="bold")
    axes[2, 0].axis("off")
    plot_rgb_histogram(axes[2, 1], imp_ret_np, "Improved Method RGB Histogram (Balanced Distribution)")

    # (D) 完整模型輸出 (若有)
    if imp_model_np is not None:
        axes[3, 0].imshow(imp_model_np)
        axes[3, 0].set_title("Full Improved Model Output", fontsize=11, fontweight="bold")
        axes[3, 0].axis("off")
        plot_rgb_histogram(axes[3, 1], imp_model_np, "Full Model Output RGB Histogram")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[Success] 對比直方圖實驗結果已成功儲存至: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="極值抑制與 RGB 直方圖對比實驗腳本")
    parser.add_argument("--img_path", type=str, default="demo/LSUI_GT.jpg", help="測試圖片路徑")
    parser.add_argument("--save_path", type=str, default="output/histogram_comparison.png", help="結果對比圖儲存路徑")
    parser.add_argument("--ckpt", type=str, default=None, help="模型 Checkpoint 檔案路徑 (可選)")

    args = parser.parse_args()
    run_histogram_comparison(args.img_path, args.save_path, args.ckpt)


if __name__ == "__main__":
    main()
