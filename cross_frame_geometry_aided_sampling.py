import os
import glob
import numpy as np
import torch
import cv2
from PIL import Image
from decord import VideoReader, gpu
from tqdm import tqdm
import sys

sys.path.append("/root/VGGT4D")
from VGGT4D.demo_vggt4d import main as vggt4d_main
import argparse
from vggt.vggt.models.vggt import VGGT
from vggt.vggt.utils.load_fn import load_and_preprocess_images
from vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.vggt.utils.geometry import unproject_depth_map_to_point_map

device = "cuda"


#Extract video frames (GPU decoding)

def save_frames_warpped(video_path, save_dir, num_frames=77, mode="top_left"):
    os.makedirs(save_dir, exist_ok=True)

    from decord import cpu
    try:
        reader = VideoReader(video_path, ctx=gpu(0))
  
    except:
        reader = VideoReader(video_path, ctx=cpu(0))


    length = len(reader)
    frame_ids = np.linspace(0, length - 1, num_frames).astype(np.int64)
    video = reader.get_batch(frame_ids).asnumpy()
    frames = torch.from_numpy(video).permute(0, 3, 1, 2)

    _, _, H, W = frames.shape
    h_half, w_half = H // 2, W // 2
    frames = frames[:, :, h_half:, :w_half] if mode == "top_left" else frames[:, :, h_half:, w_half:]

    for i in range(num_frames):
        frame = frames[i].permute(1, 2, 0).byte().numpy()
        Image.fromarray(frame).save(f"{save_dir}/frame_{i:04d}.png")

    print(f"Saved {num_frames} frames → {save_dir}")

#Generate masks with VGGT4D
def generate_mask_with_vggt4d(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print("Running VGGT4D mask inference...")
    vggt4d_main(input_dir, output_dir)
    print("Mask generation completed")

#Apply mask to images
def apply_mask_to_images(base_dir, num_frames=77):
    image_dir = "vggt/images/images"
    mask_dir = os.path.join(base_dir, "mask/images")
    output_dir = os.path.join(base_dir, "images2")
    os.makedirs(output_dir, exist_ok=True)

    for i in range(num_frames):
        img_path = f"{image_dir}/frame_{i:04d}.png"
        mask_path = f"{mask_dir}/dynamic_mask_{i:04d}.png"

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)
        if img is None or mask is None:
            continue

        H, W = mask.shape
        img = torch.from_numpy(img).permute(2,0,1)[None].float().to(device)
        img_resized = torch.nn.functional.interpolate(img, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1,2,0)
        mask_tensor = torch.from_numpy(mask).float().to(device)[:, :, None] / 255.0
        result = (img_resized * (1 - mask_tensor)).clamp(0, 255).byte().cpu().numpy()
        cv2.imwrite(f"{output_dir}/frame_{i:04d}.png", result)

    print("Mask applied successfully")

#CUDA novel-view projection function
def project_world_points_cuda(pts, colors, extrinsic, intrinsic, H, W):
    pts = torch.from_numpy(pts).float().to(device)
    colors = torch.from_numpy(colors).float().to(device)
    extrinsic = torch.from_numpy(extrinsic).float().to(device)
    intrinsic = torch.from_numpy(intrinsic).float().to(device)

    R, t = extrinsic[:3, :3], extrinsic[:3, 3]
    pts_cam = pts @ R.T + t
    z = pts_cam[:, 2]
    valid = z > 1e-4
    pts_cam, colors = pts_cam[valid], colors[valid]

    x, y = pts_cam[:, 0] / pts_cam[:, 2], pts_cam[:, 1] / pts_cam[:, 2]
    u = (intrinsic[0, 0] * x + intrinsic[0, 2]).long()
    v = (intrinsic[1, 1] * y + intrinsic[1, 2]).long()
    valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)

    img = torch.zeros((H, W, 3), dtype=torch.uint8).to(device)
    img[v[valid], u[valid]] = colors[valid].byte()
    return img.cpu().numpy()

#Run VGGT inference
def run_vggt_model(base_dir, scene_dir):
    model = VGGT().to(device)
    model.load_state_dict(torch.load(os.path.join(base_dir, "weights/model.pt"), map_location="cpu"))
    model.eval()

    images = load_and_preprocess_images(sorted(glob.glob(f"{scene_dir}/images/*"))).to(device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.inference_mode(), torch.cuda.amp.autocast(dtype=dtype):
        preds = model(images)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
    extrinsic, intrinsic = extrinsic.cpu().numpy().squeeze(0), intrinsic.cpu().numpy().squeeze(0)
    world_pts = unproject_depth_map_to_point_map(preds["depth"].cpu().numpy().squeeze(0), extrinsic, intrinsic)

    S, H, W, _ = world_pts.shape
    os.makedirs(f"{scene_dir}/novel_views", exist_ok=True)

    for src_idx in range(S):
        pts = world_pts[src_idx].reshape(-1, 3)
        rgb = cv2.imread(os.path.join(base_dir, "images2", f"frame_{src_idx:04d}.png")).reshape(-1, 3)
        frame_dir = f"{scene_dir}/novel_views/frame_{src_idx:02d}"
        os.makedirs(frame_dir, exist_ok=True)

        for view_idx in range(S):
            img = project_world_points_cuda(pts, rgb, extrinsic[view_idx], intrinsic[view_idx], H, W)
            cv2.imwrite(f"{frame_dir}/view_{view_idx:02d}.png", img)

    print("Novel views generated successfully")

#Restore novel_views to original resolution
def restore_novel_views(base_dir, scene_dir, orig_frame_dir):
    SRC_ROOT = os.path.join(scene_dir, "novel_views")
    DST_ROOT = os.path.join(base_dir, "novel_views_restored")
    os.makedirs(DST_ROOT, exist_ok=True)

    sample_img_path = sorted(glob.glob(os.path.join(orig_frame_dir, "frame_*.png")))[0]
    sample_img = cv2.imread(sample_img_path)
    ORIG_H, ORIG_W = sample_img.shape[:2]

    frame_dirs = sorted(glob.glob(os.path.join(SRC_ROOT, "frame_*")))
    for frame_dir in tqdm(frame_dirs, desc="Restore Frames"):
        frame_name = os.path.basename(frame_dir)
        frame_idx = int(frame_name.split("_")[-1])
        out_frame_dir = os.path.join(DST_ROOT, f"frame_{frame_idx:04d}")
        os.makedirs(out_frame_dir, exist_ok=True)

        for img_path in sorted(glob.glob(os.path.join(frame_dir, "*.png"))):
            img = cv2.imread(img_path)
            if img is None:
                continue
            restored = cv2.resize(img, (ORIG_W, ORIG_H), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(out_frame_dir, os.path.basename(img_path)), restored)

    print(f"All novel views restored to original resolution {ORIG_W}x{ORIG_H}!")

#Multi-view hole filling
def fill_holes_multiview(base_dir):
    IMG_DIR = "vggt/images/images"
    MASK_DIR = os.path.join(base_dir, "frames_mask")
    NOVEL_ROOT = os.path.join(base_dir, "novel_views_restored")
    OUT_DIR = os.path.join(base_dir, "filled_frames")
    OUT_MASK_DIR = os.path.join(base_dir, "filled_frames_mask")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(OUT_MASK_DIR, exist_ok=True)

    frame_imgs = sorted(glob.glob(f"{IMG_DIR}/frame_*.png"))
    all_frame_dirs = sorted(glob.glob(os.path.join(NOVEL_ROOT, "frame_*")))

    for img_path in tqdm(frame_imgs):
        frame_name = os.path.splitext(os.path.basename(img_path))[0]
        frame_idx = int(frame_name.split("_")[-1])

        img0_np = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB).astype(np.float32)
        mask_np = cv2.cvtColor(cv2.imread(os.path.join(MASK_DIR, f"{frame_name}.png")), cv2.COLOR_BGR2GRAY) > 128

        src_list = []
        for other_frame_dir in all_frame_dirs:
            other_idx = int(os.path.basename(other_frame_dir).split("_")[-1])
            if other_idx == frame_idx:
                continue
            for view_file in glob.glob(os.path.join(other_frame_dir, "view_*.png")):
                view_idx = int(os.path.splitext(os.path.basename(view_file))[0].split("_")[-1])
                if view_idx == frame_idx:
                    src_list.append(cv2.cvtColor(cv2.imread(view_file), cv2.COLOR_BGR2RGB).astype(np.float32))
                    break
        if len(src_list) == 0:
            continue

        img0 = torch.from_numpy(img0_np).to(device)
        mask = torch.from_numpy(mask_np).to(device)
        src = torch.from_numpy(np.stack(src_list, axis=0)).to(device)

        non_black = src.max(dim=-1).values > 50
        valid_mask = mask.unsqueeze(0) & non_black
        valid_count = valid_mask.sum(dim=0)

        src_masked = src.clone()
        src_masked[~valid_mask] = 0
        count_safe = valid_count.clamp(min=1)
        avg = src_masked.sum(dim=0) / count_safe.unsqueeze(-1)
        valid_fill = valid_count > 0

        out = img0.clone()
        out[valid_fill] = avg[valid_fill]

        out_np = out.clamp(0, 255).byte().cpu().numpy()
        cv2.imwrite(os.path.join(OUT_DIR, f"{frame_name}_filled.png"), cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR))

        fill_mask_np = (valid_fill.byte() * 255).cpu().numpy()
        cv2.imwrite(os.path.join(OUT_MASK_DIR, f"{frame_name}_fill_mask.png"), fill_mask_np)

    print("All frames hole filling completed!")

#Main entry
if __name__ == "__main__":


    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--num_frames", type=int, default=77, help="Number of frames to sample from video")
    args = parser.parse_args()

    base_dir = os.path.join(os.getcwd(), "preprocessed_data")

    save_frames_warpped(args.video_path, os.path.join(base_dir, "frames_mask"),args.num_frames, mode="top_left")
    save_frames_warpped(args.video_path, "vggt/images/images", mode="bottom_right")
    generate_mask_with_vggt4d("vggt/images", os.path.join(base_dir, "mask"))
    apply_mask_to_images(base_dir, args.num_frames)
    run_vggt_model(base_dir, "vggt/images")
    restore_novel_views(base_dir, "vggt/images", "vggt/images/images")
    fill_holes_multiview(base_dir)

    print("Full CUDA pipeline completed successfully")