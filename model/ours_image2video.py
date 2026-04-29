# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import gc
import logging
import math
import os
import random
import cv2
import sys
import types
from contextlib import contextmanager
from functools import partial
import kornia
import numpy as np
import torch
import torch.cuda.amp as amp
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.transforms.functional as TF 
from tqdm import tqdm

from wan.distributed.fsdp import shard_model
from wan.modules.clip import CLIPModel
from wan.modules.model import WanModel
from wan.modules.t5 import T5EncoderModel
from wan.modules.vae import WanVAE
from wan.utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
#from wan.utils.vace_processor import VaceVideoProcessor
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

from einops import rearrange, repeat
import torch.nn as nn
from wan.modules.model import WanAttentionBlock




import matplotlib.pyplot as plt
import os

class VaceVideoProcessor(object):

    def __init__(self, downsample, min_area, max_area, min_fps, max_fps,
                 zero_start, seq_len, keep_last, **kwargs):
        self.downsample = downsample
        self.min_area = min_area
        self.max_area = max_area
        self.min_fps = min_fps
        self.max_fps = max_fps
        self.zero_start = zero_start
        self.keep_last = keep_last
        self.seq_len = seq_len
        assert seq_len >= min_area / (self.downsample[1] * self.downsample[2])

    def set_area(self, area):
        self.min_area = area
        self.max_area = area

    def set_seq_len(self, seq_len):
        self.seq_len = seq_len

    @staticmethod
    def resize_crop(video: torch.Tensor, oh: int, ow: int):
        """
        Resize, center crop and normalize for decord loaded video (torch.Tensor type)

        Parameters:
          video - video to process (torch.Tensor): Tensor from `reader.get_batch(frame_ids)`, in shape of (T, H, W, C)
          oh - target height (int)
          ow - target width (int)

        Returns:
            The processed video (torch.Tensor): Normalized tensor range [-1, 1], in shape of (C, T, H, W)

        Raises:
        """
        # permute ([t, h, w, c] -> [t, c, h, w])
        video = video.permute(0, 3, 1, 2)
        height, width = video.shape[2] // 2, video.shape[3] // 2
        print(video.shape)

        frames_left = video[:, :, :height, :width]
        frames_mask = video[:, :, height:, :width]
        frames_warpped = video[:, :, height:, width:]

        ih, iw = frames_left.shape[2:]
        if ih != oh or iw != ow:
            scale = max(ow / iw, oh / ih)
            frames_left = F.interpolate(
                frames_left,
                size=(round(scale * ih), round(scale * iw)),
                mode='bicubic',
                antialias=True
            )
            x1 = (frames_left.size(3) - ow) // 2
            y1 = (frames_left.size(2) - oh) // 2
            frames_left = frames_left[:, :, y1:y1 + oh, x1:x1 + ow]
        frames_left = frames_left.transpose(0, 1).float().div_(127.5).sub_(1.)  # [-1,1]

        ih, iw = frames_warpped.shape[2:]
        if ih != oh or iw != ow:
            scale = max(ow / iw, oh / ih)
            frames_warpped = F.interpolate(
                frames_warpped,
                size=(round(scale * ih), round(scale * iw)),
                mode='bicubic',
                antialias=True
            )
            x1 = (frames_warpped.size(3) - ow) // 2
            y1 = (frames_warpped.size(2) - oh) // 2
            frames_warpped = frames_warpped[:, :, y1:y1 + oh, x1:x1 + ow]
        frames_warpped = frames_warpped.transpose(0, 1).float().div_(127.5).sub_(1.)  # [-1,1]

        ih, iw = frames_mask.shape[2:]
        if ih != oh or iw != ow:
            scale = max(ow / iw, oh / ih)
            frames_mask = F.interpolate(
                frames_mask,
                size=(round(scale * ih), round(scale * iw)),
                mode='nearest' 
            )
            x1 = (frames_mask.size(3) - ow) // 2
            y1 = (frames_mask.size(2) - oh) // 2
            frames_mask = frames_mask[:, :, y1:y1 + oh, x1:x1 + ow]
        frames_mask = frames_mask.float().div_(255.)  # 0~1
        frames_mask = frames_mask.mean(dim=1, keepdim=True)  

  
        return frames_left, frames_warpped, frames_mask



    def _video_preprocess(self, video, oh, ow):
        return self.resize_crop(video, oh, ow)

    def _get_frameid_bbox_default(self, fps, frame_timestamps, h, w, crop_box,
                                  rng):
        target_fps = min(fps, self.max_fps)
        duration = frame_timestamps[-1].mean()
        x1, x2, y1, y2 = [0, w, 0, h] if crop_box is None else crop_box
        h, w = y2 - y1, x2 - x1
        ratio = h / w
        df, dh, dw = self.downsample

        area_z = min(self.seq_len, self.max_area / (dh * dw),
                     (h // dh) * (w // dw))
        of = min((int(duration * target_fps) - 1) // df + 1,
                 int(self.seq_len / area_z))

        # deduce target shape of the [latent video]
        target_area_z = min(area_z, int(self.seq_len / of))
        oh = round(np.sqrt(target_area_z * ratio))
        ow = int(target_area_z / oh)
        of = (of - 1) * df + 1
        oh *= dh
        ow *= dw

        # sample frame ids
        target_duration = of / target_fps
        begin = 0. if self.zero_start else rng.uniform(
            0, duration - target_duration)
        timestamps = np.linspace(begin, begin + target_duration, of)
        frame_ids = np.argmax(
            np.logical_and(timestamps[:, None] >= frame_timestamps[None, :, 0],
                           timestamps[:, None] < frame_timestamps[None, :, 1]),
            axis=1).tolist()
        return frame_ids, (x1, x2, y1, y2), (oh, ow), target_fps

    def _get_frameid_bbox_adjust_last(self, fps, frame_timestamps, h, w,
                                      crop_box, rng):
        duration = frame_timestamps[-1].mean()
        x1, x2, y1, y2 = [0, w, 0, h] if crop_box is None else crop_box
        h, w = y2 - y1, x2 - x1
        ratio = h / w
        df, dh, dw = self.downsample

        area_z = min(self.seq_len, self.max_area / (dh * dw),
                     (h // dh) * (w // dw))
        of = min((len(frame_timestamps) - 1) // df + 1,
                 int(self.seq_len / area_z))

        # deduce target shape of the [latent video]
        target_area_z = min(area_z, int(self.seq_len / of))
        oh = round(np.sqrt(target_area_z * ratio))
        ow = int(target_area_z / oh)
        of = (of - 1) * df + 1
        oh *= dh
        ow *= dw

        # sample frame ids
        target_duration = duration
        target_fps = of / target_duration
        timestamps = np.linspace(0., target_duration, of)
        frame_ids = np.argmax(
            np.logical_and(timestamps[:, None] >= frame_timestamps[None, :, 0],
                           timestamps[:, None] <= frame_timestamps[None, :, 1]),
            axis=1).tolist()
        # print(oh, ow, of, target_duration, target_fps, len(frame_timestamps), len(frame_ids))
        return frame_ids, (x1, x2, y1, y2), (oh, ow), target_fps

    def _get_frameid_bbox(self, fps, frame_timestamps, h, w, crop_box, rng):
        if self.keep_last:
            return self._get_frameid_bbox_adjust_last(fps, frame_timestamps, h,
                                                      w, crop_box, rng)
        else:
            return self._get_frameid_bbox_default(fps, frame_timestamps, h, w,
                                                  crop_box, rng)

    def load_video(self,frame_num,img_size, data_key, crop_box=None, seed=2024, **kwargs):
        return self.load_video_batch(
            frame_num,img_size, data_key, crop_box=crop_box, seed=seed, **kwargs)
    



    def load_video_pair(self,
                        frame_num,
                        img_size,
                        data_key,
                        data_key2,
                        crop_box=None,
                        seed=2024,
                        **kwargs):
        return self.load_video_batch(
            frame_num,img_size, data_key, data_key2, crop_box=crop_box, seed=seed, **kwargs)

    def load_video_batch(self,
                        frame_num,
                        img_size,
                         *data_key_batch,
                         crop_box=None,
                         seed=2024,
                         **kwargs):
        rng = np.random.default_rng(seed + hash(data_key_batch[0]) % 10000)


        PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # ================= filled frames =================
        FILLED_DIR = os.path.join(PROJECT_ROOT, "preprocessed_data/filled_frames")


        frame_filled_ids = list(range(frame_num))

        filled_paths = [
            os.path.join(FILLED_DIR, f"frame_{i:04d}_filled.png")
            for i in frame_filled_ids
        ]

        filled_list = []
        for p in filled_paths:
            img = cv2.imread(p)
            if img is None:
                raise FileNotFoundError(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            filled_list.append(img)

        # (T, H, W, 3) -> (T, C, H, W)
        frames_filled = torch.from_numpy(
            np.stack(filled_list, axis=0)
        ).permute(0, 3, 1, 2).float()

        # ================= filled frames_mask =================
        
        FILLED_DIR = os.path.join(PROJECT_ROOT, "preprocessed_data/filled_frames_mask")

        filled_mask_paths = [
            os.path.join(FILLED_DIR, f"frame_{i:04d}_fill_mask.png")
            for i in frame_filled_ids
        ]

        filled_mask_list = []
        for p in filled_mask_paths:
            img = cv2.imread(p)
            if img is None:
                raise FileNotFoundError(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            filled_mask_list.append(img)

        # (T, H, W, 3) -> (T, C, H, W)
        frames_filled_mask = torch.from_numpy(
            np.stack(filled_mask_list, axis=0)
        ).permute(0, 3, 1, 2).float()


        # read video
        import decord
        decord.bridge.set_bridge('torch')
        readers = []
        for data_k in data_key_batch:
            reader = decord.VideoReader(data_k)
            readers.append(reader)

        fps = readers[0].get_avg_fps()
        length = min([len(r) for r in readers])
        frame_timestamps = [
            readers[0].get_frame_timestamp(i) for i in range(length)
        ]
        frame_timestamps = np.array(frame_timestamps, dtype=np.float32)
        h, w = readers[0].next().shape[:2]


        frame_ids = list(range(length))
        
        frame_ids = np.linspace(
            0, length - 1, frame_num
        ).astype(np.int64).tolist()

        # preprocess video
        videos = [
            reader.get_batch(frame_ids)
            for reader in readers
        ]

        frames_warpped_list = []
        frames_left_list = []
        frames_filled_list = []
        frames_mask_list = []
        frames_filled_mask_list = []

        for video in videos:

            frames = torch.tensor(video).permute(0, 3, 1, 2).float()  # (T, C, H, W)

            height, width = frames.shape[2] // 2, frames.shape[3] // 2
            frames_left = frames[:, :, :height, :width]
            frames_mask = frames[:, :, height:, :width]
            frames_warpped = frames[:, :, height:, width:]


            w, h = img_size 
            target_size = (h, w)
       
            frames_left = F.interpolate(frames_left, size=target_size, mode='bilinear', align_corners=False)
            frames_mask = F.interpolate(frames_mask, size=target_size, mode='nearest')
            kernel = torch.ones(3, 1, 3, 3, device=frames_mask.device)
            
            frames_mask = F.conv2d(
                frames_mask,
                kernel,
                padding=1,
                groups=3
            )


            frames_warpped = F.interpolate(frames_warpped, size=target_size, mode='bilinear', align_corners=False)
            frames_filled = F.interpolate(frames_filled, size=target_size, mode='bilinear', align_corners=False)
            frames_filled_mask = F.interpolate(frames_filled_mask, size=target_size, mode='nearest')

            first_frame = frames_left[0]  # (C, H, W)

            img = first_frame.permute(1, 2, 0).cpu().numpy()

       
            if img.max() <= 1.0:
                img = img * 255.0

            img = img.clip(0, 255).astype("uint8")

            # RGB -> BGR
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            cv2.imwrite("frames_left_0.png", img)
            print("abc")



            # frames_warpped / frames_left -> [-1,1]
            frames_warpped = frames_warpped.transpose(0, 1).div_(127.5).sub_(1.)
            frames_left = frames_left.transpose(0, 1).div_(127.5).sub_(1.)
            frames_filled = frames_filled.transpose(0, 1).div_(127.5).sub_(1.)


            frames_mask = frames_mask.div_(255.)
            frames_mask = (frames_mask > 0.5).float()
            
            frames_mask = frames_mask.mean(dim=1, keepdim=True)


            frames_filled_mask = frames_filled_mask.div_(255.)
            frames_filled_mask = (frames_filled_mask > 0.5).float()
            
            frames_filled_mask = frames_filled_mask.mean(dim=1, keepdim=True)

            
            frames_warpped_list.append(frames_warpped)
            frames_left_list.append(frames_left)
            frames_filled_list.append(frames_filled)
            frames_mask_list.append(frames_mask)
            frames_filled_mask_list.append(frames_filled_mask)

        oh = height
        ow = width



        return *frames_warpped_list, *frames_left_list, *frames_mask_list, *frames_filled_list, *frames_filled_mask_list, frame_ids, (oh, ow), fps
        


def get_x0_from_noise_wan(xt, v_pred, t_index, scheduler):

    sigma_t = scheduler.sigmas[t_index]
    sigma_t = torch.tensor(sigma_t, device=xt.device) 
    if isinstance(sigma_t, float):
        sigma_t = torch.tensor(sigma_t, device=xt.device)

    sigma_t = sigma_t.view(*([1] * xt.ndim))


    x0_hat = xt - sigma_t * v_pred

    return x0_hat,sigma_t



class WanI2V:

    def __init__(
        self,
        config,
        checkpoint_dir,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
        init_on_cpu=True,
    ):
        r"""
        Initializes the image-to-video generation model components.

        Args:
            config (EasyDict):
                Object containing model parameters initialized from config.py
            checkpoint_dir (`str`):
                Path to directory containing model checkpoints
            device_id (`int`,  *optional*, defaults to 0):
                Id of target GPU device
            rank (`int`,  *optional*, defaults to 0):
                Process rank for distributed training
            t5_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for T5 model
            dit_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for DiT model
            use_usp (`bool`, *optional*, defaults to False):
                Enable distribution strategy of USP.
            t5_cpu (`bool`, *optional*, defaults to False):
                Whether to place T5 model on CPU. Only works without t5_fsdp.
            init_on_cpu (`bool`, *optional*, defaults to True):
                Enable initializing Transformer Model on CPU. Only works without FSDP or USP.
        """
        self.device = torch.device(f"cuda:{device_id}")
        self.config = config
        self.rank = rank
        self.use_usp = use_usp
        self.t5_cpu = t5_cpu




        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype

        shard_fn = partial(shard_model, device_id=device_id)
        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device('cpu'),
            checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
            shard_fn=shard_fn if t5_fsdp else None,
        )

        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.vae = WanVAE(
            vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint),
            device=self.device)



        self.vid_proc = VaceVideoProcessor(
            downsample=tuple(
                [x * y for x, y in zip(config.vae_stride, self.patch_size)]),
            min_area=720 * 1280,
            max_area=720 * 1280,
            min_fps=config.sample_fps,
            max_fps=config.sample_fps,
            zero_start=True,
            seq_len=75600,
            keep_last=True)

        self.clip = CLIPModel(
            dtype=config.clip_dtype,
            device=self.device,
            checkpoint_path=os.path.join(checkpoint_dir,
                                         config.clip_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.clip_tokenizer))

        logging.info(f"Creating WanModel from {checkpoint_dir}")
        self.model = WanModel.from_pretrained(checkpoint_dir)
        self.model.eval().requires_grad_(False)

        if t5_fsdp or dit_fsdp or use_usp:
            init_on_cpu = False

        if use_usp:
            from xfuser.core.distributed import get_sequence_parallel_world_size

            from .distributed.xdit_context_parallel import (
                usp_attn_forward,
                usp_dit_forward,
            )
            for block in self.model.blocks:
                block.self_attn.forward = types.MethodType(
                    usp_attn_forward, block.self_attn)
            self.model.forward = types.MethodType(usp_dit_forward, self.model)
            self.sp_size = get_sequence_parallel_world_size()
        else:
            self.sp_size = 1

        if dist.is_initialized():
            dist.barrier()
        if dit_fsdp:
            self.model = shard_fn(self.model)
        else:
            if not init_on_cpu:
                self.model.to(self.device)

        self.sample_neg_prompt = config.sample_neg_prompt

    def prepare_source(self, src_video, src_mask, src_ref_images, num_frames,
                    image_size, device):


        image_size = (image_size[1], image_size[0])
        image_sizes = []
        frames_warpped = [None] * len(src_video)
        frames_left = [None] * len(src_video)
        frames_mask = [None] * len(src_video)
        frames_filled = [None] * len(src_video)
        frames_filled_mask = [None] * len(src_video)
        for i, (sub_src_video,
                sub_src_mask) in enumerate(zip(src_video, src_mask)):
            if sub_src_mask is not None and sub_src_video is not None:
                src_video[i], src_mask[
                    i], _, _, _ = self.vid_proc.load_video_pair(
                        num_frames,image_size,sub_src_video, sub_src_mask)
                src_video[i] = src_video[i].to(device)
                src_mask[i] = src_mask[i].to(device)
                src_mask[i] = torch.clamp(
                    (src_mask[i][:1, :, :, :] + 1) / 2, min=0, max=1)
                image_sizes.append(src_video[i].shape[2:])
            elif sub_src_video is None:
                src_video[i] = torch.zeros(
                    (3, num_frames, image_size[0], image_size[1]),
                    device=device)
                src_mask[i] = torch.ones_like(src_video[i], device=device)
                image_sizes.append(image_size)
            else:
                frames_warpped[i], frames_left[i], frames_mask[i], frames_filled[i], frames_filled_mask[i], _, (oh, ow), _ = self.vid_proc.load_video(num_frames,image_size,sub_src_video)


                area = oh * ow
                self.vid_proc.set_area(area)
                self.vid_proc.set_seq_len(area)

                frames_warpped[i] = frames_warpped[i].to(device)
                frames_left[i] = frames_left[i].to(device)
                frames_mask[i] = frames_mask[i].to(device)
                frames_filled[i] = frames_filled[i].to(device)
                frames_filled_mask[i] = frames_filled_mask[i].to(device)
                src_mask[i] = torch.ones(
                    1,
                    frames_left[i].shape[1],
                    frames_left[i].shape[2],
                    frames_left[i].shape[3],
                    device=device
                )
                #src_mask[i] = torch.ones_like(frames_warpped[i], device=device)
                image_sizes.append(frames_warpped[i].shape[2:])

        

        for i, ref_images in enumerate(src_ref_images):

            if ref_images is not None:
                image_size = image_sizes[i]
                for j, ref_img in enumerate(ref_images):
                    if ref_img is not None:
                        ref_img = Image.open(ref_img).convert("RGB")
                        ref_img = F.to_tensor(ref_img).sub_(0.5).div_(
                            0.5).unsqueeze(1)
                        if ref_img.shape[-2:] != image_size:
                            canvas_height, canvas_width = image_size
                            ref_height, ref_width = ref_img.shape[-2:]
                            white_canvas = torch.ones(
                                (3, 1, canvas_height, canvas_width),
                                device=device)  # [-1, 1]
                            scale = min(canvas_height / ref_height,
                                        canvas_width / ref_width)
                            new_height = int(ref_height * scale)
                            new_width = int(ref_width * scale)
                            resized_image = F.interpolate(
                                ref_img.squeeze(1).unsqueeze(0),
                                size=(new_height, new_width),
                                mode='bilinear',
                                align_corners=False).squeeze(0).unsqueeze(1)
                            top = (canvas_height - new_height) // 2
                            left = (canvas_width - new_width) // 2
                            white_canvas[:, :, top:top + new_height,
                                        left:left + new_width] = resized_image
                            ref_img = white_canvas
                        src_ref_images[i][j] = ref_img.to(device)

        

        return frames_warpped, frames_left, frames_mask, frames_filled, frames_filled_mask, src_mask, src_ref_images, (oh, ow)






    def generate(self,
                 input_prompt,
                 rho,
                 img,
                 frames_left,frames_warpped,frames_mask,frames_filled, frames_filled_mask,oh, ow,
                 max_area=720 * 1280,
                 frame_num=37,
                 shift=5.0,
                 sample_solver='unipc',
                 sampling_steps=40,
                 guide_scale=5.0,
                 n_prompt="",
                 seed=-1,
                 offload_model=True):
        r"""
        Generates video frames from input image and text prompt using diffusion process.

        Args:
            input_prompt (`str`):
                Text prompt for content generation.
            img (PIL.Image.Image):
                Input image tensor. Shape: [3, H, W]
            max_area (`int`, *optional*, defaults to 720*1280):
                Maximum pixel area for latent space calculation. Controls video resolution scaling
            frame_num (`int`, *optional*, defaults to 81):
                How many frames to sample from a video. The number should be 4n+1
            shift (`float`, *optional*, defaults to 5.0):
                Noise schedule shift parameter. Affects temporal dynamics
                [NOTE]: If you want to generate a 480p video, it is recommended to set the shift value to 3.0.
            sample_solver (`str`, *optional*, defaults to 'unipc'):
                Solver used to sample the video.
            sampling_steps (`int`, *optional*, defaults to 40):
                Number of diffusion sampling steps. Higher values improve quality but slow generation
            guide_scale (`float`, *optional*, defaults 5.0):
                Classifier-free guidance scale. Controls prompt adherence vs. creativity
            n_prompt (`str`, *optional*, defaults to ""):
                Negative prompt for content exclusion. If not given, use `config.sample_neg_prompt`
            seed (`int`, *optional*, defaults to -1):
                Random seed for noise generation. If -1, use random seed
            offload_model (`bool`, *optional*, defaults to True):
                If True, offloads models to CPU during generation to save VRAM

        Returns:
            torch.Tensor:
                Generated video frames tensor. Dimensions: (C, N H, W) where:
                - C: Color channels (3 for RGB)
                - N: Number of frames (81)
                - H: Frame height (from max_area)
                - W: Frame width from max_area)
        """
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)

        is_valid = torch.all(frames_filled_mask[0] <= frames_mask[0]).item()




        frame_num = frame_num+4
        S = frame_num
        h, w = img.shape[1:]
        aspect_ratio = h / w
        lat_h = round(
            np.sqrt(max_area * aspect_ratio) // self.vae_stride[1] //
            self.patch_size[1] * self.patch_size[1])
        lat_w = round(
            np.sqrt(max_area / aspect_ratio) // self.vae_stride[2] //
            self.patch_size[2] * self.patch_size[2])
        
        lat_h = int(h / self.vae_stride[1])
        lat_w = int(w / self.vae_stride[2])

        max_seq_len = ((S - 1) // self.vae_stride[0] + 1) * lat_h * lat_w // (
            self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)




        noise = torch.randn(
            16, (S-1) // 4 + 1,
            lat_h,
            lat_w,
            dtype=torch.float32,
            generator=seed_g,
            device=self.device)
                
 
        msk = torch.ones(1, 41, lat_h, lat_w, device=self.device)
        msk[:, 1:] = 0
        msk = torch.concat([
            torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]
        ],
                           dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt

        # preprocess
        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        self.clip.model.to(self.device)
  
        

        first_frame = frames_left[0][:, :1, :, :].repeat(1, 2, 1, 1)

        rest_frames1 = frames_left[0][:, 1::4, :, :]
    
        rest_frames2 = frames_left[0][:, 4::4, :, :]
       

        frames_selected1 = torch.cat([first_frame, rest_frames1], dim=1)
        frames_selected2 = torch.cat([first_frame, rest_frames2], dim=1)
        clip_context = self.clip.visual([frames_selected1,frames_selected2])
     
        

        if offload_model:
            self.clip.model.cpu()


        frames_left[0] = frames_filled[0][:,:,:,:]  
        first_frame = frames_left[0][:, 0:1, :, :]   
        first_frame_repeat = first_frame.repeat(1, 5, 1, 1)  

        rest_frames = frames_left[0][:, 1:, :, :]       

        frames_left[0] = torch.cat([first_frame_repeat, rest_frames], dim=1)  

        

        
       

        y = self.vae.encode([
            torch.concat([
                torch.nn.functional.interpolate(
                    img[None].cpu(), size=(h, w), mode='bicubic').transpose(
                        0, 1),
                torch.zeros(3, S - 1, h, w)
            ],
                         dim=1).to(self.device)
        ])[0]

        y = torch.concat([msk, y])
        print(y.shape)

        
        frames_mask = frames_mask[0][:,:,:,:]
        T, C, H, W = frames_mask.shape
        assert C == 1, "Mask must be single-channel"

        frames_mask_resized = torch.nn.functional.interpolate(
            frames_mask, 
            size=(60, 104),
            mode='nearest'
        )  # shape: (T, 1, H_latent, W_latent)

        latent_masks = []
        latent_masks_new = []
        latent_masks.append(frames_mask_resized[0:1])
        latent_masks_new.append(frames_mask_resized[0:1]) 


        for i in range(1, T - 3, 4): 
            group = frames_mask_resized[i:i+4]       
            group_latent = group.max(dim=0, keepdim=True)[0]
            latent_masks.append(group_latent)



        mask_latent = torch.cat(latent_masks, dim=0)




        frames_filled_mask = frames_filled_mask[0]
        frames_filled_mask_resized = torch.nn.functional.interpolate(
            frames_filled_mask, 
            size=(60, 104),
            mode='nearest'
        ) 

        latent_filled_masks = []
        
        latent_filled_masks.append(frames_filled_mask_resized[0:1])


        for i in range(1, T - 3, 4): 
            group = frames_filled_mask_resized[i:i+4]    
            group_latent = group.max(dim=0, keepdim=True)[0]
            latent_filled_masks.append(group_latent)
        



        mask_filled_latent = torch.cat(latent_filled_masks, dim=0)



        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)

        # evaluation mode
        with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():

            if sample_solver == 'unipc':
                sample_scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sample_scheduler.set_timesteps(
                    sampling_steps, device=self.device, shift=shift)
                timesteps = sample_scheduler.timesteps
            elif sample_solver == 'dpm++':
                sample_scheduler = FlowDPMSolverMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
                timesteps, _ = retrieve_timesteps(
                    sample_scheduler,
                    device=self.device,
                    sigmas=sampling_sigmas)
            else:
                raise NotImplementedError("Unsupported solver.")

            # sample videos
            latent = noise

            arg_c = {
                'context': [context[0]],
                'clip_fea': clip_context,
                'seq_len': max_seq_len,
                'y': [y],
            }

            arg_null = {
                'context': context_null,
                'clip_fea': clip_context,
                'seq_len': max_seq_len,
                'y': [y],
            }
            frames_mask = frames_mask[:,:,:,:].transpose(0, 1)

            
            frames_filled[0] = frames_filled[0][:,:,:,:] 
            frames_filled_mask = frames_filled_mask[:,:,:,:].transpose(0, 1) 
            first_frame = frames_warpped[0][:, 0:1, :, :]        
            first_frame_repeat = first_frame.repeat(1, 1, 1, 1)

            rest_frames = frames_warpped[0][:, 1:, :, :]       

            frames_warpped[0] = torch.cat([first_frame_repeat, rest_frames], dim=1) 
            z_traj = self.vae.encode(
                frames_warpped)
 


            first_frame = frames_mask[:, 0:1, :, :]       

            first_frame_repeat = first_frame.repeat(1, 1, 1, 1) 

            rest_frames = frames_mask[:, 1:, :, :]       

            frames_mask = torch.cat([first_frame_repeat, rest_frames], dim=1)  

            first_frame = frames_filled[0][:, 0:1, :, :]       
            first_frame_repeat = first_frame.repeat(1, 1, 1, 1)

            rest_frames = frames_filled[0][:, 1:, :, :]    

            frames_filled[0] = torch.cat([first_frame_repeat, rest_frames], dim=1) 

            first_frame = frames_filled_mask[:, 0:1, :, :]       
            first_frame_repeat = first_frame.repeat(1, 1, 1, 1) 

            rest_frames = frames_filled_mask[:, 1:, :, :]       

            frames_filled_mask = torch.cat([first_frame_repeat, rest_frames], dim=1)  

            if offload_model:
                torch.cuda.empty_cache()

            self.model.to(self.device)

            beta = torch.tensor(1)

            for idx, t in enumerate(tqdm(timesteps)):



                
                timestep = [t]
                sigma_t = sample_scheduler.sigmas[idx]

                timestep = torch.stack(timestep).to(self.device)
                
                latent = latent.to(self.device)
               

                print(latent.shape)
               
                latent_model_input = [latent.to(self.device)]
                noise_pred_cond = self.model(
                    latent_model_input, t=timestep,latent_left=None, **arg_c)[0].to(
                        torch.device('cpu') if offload_model else self.device)
                if offload_model:
                    torch.cuda.empty_cache()
                noise_pred_uncond = self.model(
                    latent_model_input, t=timestep,latent_left=None, **arg_null)[0].to(
                        torch.device('cpu') if offload_model else self.device)
                if offload_model:
                    torch.cuda.empty_cache()
                noise_pred_ori = noise_pred_uncond + guide_scale * (
                    noise_pred_cond - noise_pred_uncond)
                latent = latent.to(
                    torch.device('cpu') if offload_model else self.device)


                
                #latent_t = latent
                noise_pred_corr = noise_pred_ori

                rp_times = 1


                

                for j in range(rp_times): 

                
                    x0_hat,sigma_t = get_x0_from_noise_wan(latent, noise_pred_corr, idx, sample_scheduler)
                    x0_hat = x0_hat.to(
                        self.device)

                    rgb_pred  = self.vae.decode(x0_hat[:,1:,:,:].unsqueeze(0))[0]  # [3,F,H,W]
                        
                    mask = mask_latent.transpose(0, 1).to(
                        torch.device('cpu') if offload_model else self.device)  

                    traj = z_traj[0].to(
                        torch.device('cpu') if offload_model else self.device)


                    z_traj = [z_traj[0].to(
                        self.device)]
                    self.vae.model.to(self.device)

                    mask = mask.to(self.device)





                    x0_fused = rgb_pred.clone()
                    x0_new = x0_hat.clone()



                    sigma_max = sample_scheduler.sigmas[0]

                    
                    w = (sigma_t / sigma_max).clamp(0, 1) .to(self.device) 


                    
                    x0_fused = (
                        (1 - frames_mask) * frames_warpped[0] +
                        frames_mask * rgb_pred
                    )


                    sigma_t = sigma_t.to(self.device)   
                    
                    k = sigma_t

                    x0_fused = (
                        (1 - frames_filled_mask) * x0_fused +
                        frames_filled_mask * (k*frames_filled[0]+ (1-k)*x0_fused)
                    )


                    x0_fused = self.vae.encode([x0_fused])

                    x0_new[:,1:,:,:] = x0_fused[0][:,:,:,:]

                    x0_new = x0_new.to(
                        torch.device('cpu') if offload_model else self.device)

                    sigma_t = sigma_t.to(torch.device('cpu') if offload_model else self.device)

                    
                    noise = torch.randn_like(x0_new)



                    latents_prime = (1-sigma_t) * x0_new + sigma_t * noise


                    
                    



                    
                    latents_prime = latents_prime.to(self.device)
                    
                    latent = latent.to(self.device)


                    noise_pred_traj_cond = self.model(
                        [latents_prime], t=timestep,latent_left=None, **arg_c)[0].to(
                            torch.device('cpu') if offload_model else self.device)
                    if offload_model:
                        torch.cuda.empty_cache()
                    noise_pred_traj_uncond = self.model(
                        [latents_prime], t=timestep,latent_left=None, **arg_null)[0].to(
                            torch.device('cpu') if offload_model else self.device)
                    if offload_model:
                        torch.cuda.empty_cache()

                


                    noise_pred_traj = noise_pred_traj_uncond + guide_scale * (noise_pred_traj_cond - noise_pred_traj_uncond)
                    
                    B = noise_pred_ori.shape[0] if noise_pred_ori.dim() == 5 else 1

                    v_ori = noise_pred_ori.reshape(B, -1)
                    v_traj = noise_pred_traj.reshape(B, -1)

                    norm_ori  = v_ori.norm(dim=1, keepdim=True)
                    norm_traj = v_traj.norm(dim=1, keepdim=True)

                    dot_product = torch.sum(v_ori * v_traj, dim=list(range(1, v_ori.dim())), keepdim=True)
                    norm_good = torch.sqrt(torch.sum(v_ori**2, dim=list(range(1, v_ori.dim())), keepdim=True))
                    norm_worse = torch.sqrt(torch.sum(v_traj**2, dim=list(range(1, v_traj.dim())), keepdim=True))
                    cos_theta = dot_product / (norm_good * norm_worse + 1e-8)
                    
                    angle_rad = torch.acos(torch.clamp(cos_theta, -1.0, 1.0))
                    sin_theta = torch.sin(angle_rad)
                    print("alpha",cos_theta)
                    magnitude_ratio = norm_good / (norm_worse + 1e-8)

                    #rho = 0.2

                    v_corr = noise_pred_traj + rho * sin_theta * (noise_pred_traj - (magnitude_ratio*cos_theta) * noise_pred_ori)



                    noise_pred_corr = v_corr.view_as(noise_pred_traj)

                    latent = latents_prime.to(
                            torch.device('cpu') if offload_model else self.device)

                     
                



                
                
                temp_x0 = sample_scheduler.step(
                    noise_pred_corr.unsqueeze(0),
                    t,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=seed_g)[0]
                latent = temp_x0.squeeze(0)


                x0 = [latent[:,1:,:,:].to(self.device)]
                del latent_model_input,timestep

            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()

            del noise, latent
            del sample_scheduler
            print(offload_model)
            if offload_model:
                gc.collect()
                torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()

            if self.rank == 0:

                videos = self.vae.decode(x0)


        




        return videos[0] if self.rank == 0 else None

