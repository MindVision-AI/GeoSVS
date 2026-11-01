
<div align="center">
<h2>Training-Free Stereo Video Synthesis via 
Geometry-Guided Latent Alignment</h2>


<a href=''><img src='https://img.shields.io/badge/arXiv-PDF-a92225'></a> &emsp;
<a href='https://mindvision-ai.github.io/GeoBVS_project_page'><img src='https://img.shields.io/badge/Project_Page-Page-64fefe' alt='Project Page'></a> &emsp;
<a href='https://huggingface.co/datasets/jiangyu123/GeoSVS'><img src='https://img.shields.io/badge/Dataset-HuggingFace-yellow' alt='Dataset'></a> &emsp;</div>

## 💡 Abstract

Despite the remarkable success of video diffusion models in high-fidelity generation, synthesizing stereo video remains challenging due to the demand of cross-view consistency and epipolar accuracy. Existing methods struggle with structural distortions from naive warping or require computationally prohibitive fine-tuning of video foundation models. In this paper, we present Geometry-guided Stereo Video Synthesis (GeoSVS), a novel, training-free framework that elegantly synergizes explicit geometric constraints with the robust implicit priors of pre-trained video diffusion models. To overcome the limitations of standard 3D warping, our framework introduces two core innovations. First, Cross-Frame Geometry-Guided Sampling (CFGS) accurately reconstructs disoccluded areas by aggregating reliable pixels across frames, providing a physically grounded geometric reference. Second, an Intra-Step Latent Refinement stage employs Dual-Path Latent Alignment (DLA) to seamlessly harmonize these structural anchors with the diffusion model's latent space (e.g., Wan2.1).   By integrating precise geometric guidance, GeoSVS produces stereoscopically accurate videos with highly stable, temporally coherent textures. In addition, we present a new benchmark dataset that supports more reliable full-reference evaluation than existing no-reference benchmarks with diverse domains and controllable disparity settings. Extensive experiments on this benchmark demonstrate that our approach consistently outperforms existing baselines in both perceptual quality and cross-view consistency.


![figure1](assets/figure1.jpg)

## 📣 News
- `2026/3/23` We released our inference code.


## 🎞️ Showcases
Here we show some examples of input videos and their corresponding stereo outputs in Anaglyph 3D format.
<div align="center">
    <img src="assets/demo.gif">
</div>


## 🛠️ Installation

#### 1. Set up the environment
We run our code on Python 3.12 and Cuda 12.4. You can use Anaconda or Docker to build this basic environment.

#### 2. Clone the repo
```bash
# use --recursive to clone the dependent submodules
git clone --recursive https://github.com/MindVision-AI/GeoBVS.git
cd GeoBVS
```

#### 3. Install the requirements
```bash
pip install -r requirements.txt
```


#### 4. Install customized 'Forward-Warp' package for forward splatting
```
cd StereoCrafter/dependency/Forward-Warp
chmod a+x install.sh
./install.sh
```


## 📦 Model Weights

#### 1. Download the [SVD img2vid model](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1) for the image encoder and VAE.

```bash
# in StereoCrafter project root directory
cd StereoCrafter
mkdir weights
cd ./weights
git lfs install
git clone https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1
```

#### 2. Download the [DepthCrafter model](https://huggingface.co/tencent/DepthCrafter) for the video depth estimation.
```bash
cd StereoCrafter/weights
git clone https://huggingface.co/tencent/DepthCrafter
```

#### 3.  Download the [VGGT4D model](https://huggingface.co/facebook/VGGT_tracker_fixed/resolve/main/model_tracker_fixed_e20.pt) for the Dynamic-Static Disentanglement.
```bash
cd VGGT4D
mkdir -p ckpts/
wget -c "https://huggingface.co/facebook/VGGT_tracker_fixed/resolve/main/model_tracker_fixed_e20.pt?download=true" -O ckpts/model_tracker_fixed_e20.pt
```
#### 4.  Download the [vggt model](https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt) for the Cross-Frame Geometry-Aided Sampling.
```bash
cd GeoBVS/weights
git clone “https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt”
```
#### 5.   Download the [Wan2.1-I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) model for the Intra-Step Latent Refinement.
```bash
cd GeoBVS/weights
git clone “https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P”
```


## 🔄 Inference


There are three main steps in this script for generating stereo video.

#### 1. Depth-Based Video Splatting Using the Video Depth from DepthCrafter
Execute the following command:
```bash
cd StereoCrafter
python depth_splatting_inference.py --pre_trained_path [PATH] --unet_path [PATH]
                                    --input_video_path [PATH] --output_video_path [PATH]
```
Arguments:
- `--pre_trained_path`: Path to the SVD img2vid model weights (e.g., `./weights/stable-video-diffusion-img2vid-xt-1-1`).
- `--unet_path`: Path to the DepthCrafter model weights (e.g., `./weights/DepthCrafter`).
- `--input_video_path`: Path to the input video (e.g., `/root/GeoBVS/skiing.mp4`).
- `--output_video_path`: Path to the output video (e.g., `./outputs/skiing_splatting_results.mp4`).
- `--max_disp`: Parameter controlling the maximum disparity between the generated right video and the input left video. Default value is `20` pixels.

The first step generates a video grid with input video, visualized depth map, occlusion mask, and splatting right video, as shown below:

<img src="assets/skiing_splatting_results.jpg" alt="skiing_splatting_results" width="800"/> 

#### 2. .Cross-Frame Geometry-Aided Sampling
Execute the following command:
```bash
cd GeoBVS
python cross_frame_geometry_aided_sampling.py --video_path [PATH] --num_frames [NUMBER]
```
Arguments:
- `--video_path`: Path to the splatting video result generated by the first stage
(e.g., StereoCrafter/outputs/skiing_splatting_results.mp4).
- `--num_frames`: Number of frames to be sampled from the splatting video for geometry-aware processing
(e.g., 37). This should match the number of frames expected in the next refinement stage.

The second step performs cross-frame geometry-aware sampling to improve spatial consistency across frames before latent refinement. It prepares aligned frame data for the next stage, as shown below:

<div style="display: flex; justify-content: center; gap: 10px;">
    <img src="assets/mask.jpg" alt="mask" width="400"/>
    <img src="assets/skiing.jpg" alt="skiing" width="400"/>
</div>


#### 3. Intra-Step Latent Refinement
Execute the following command:
```bash
cd GeoBVS
python intra_step_latent_refinement.py --task i2v-14B --ckpt_dir [PATH] --image [PATH] --src_video [PATH] --size [WIDTH]*[HEIGHT] --offload_model True --frame_num [NUMBER] --prompt [TEXT PROMPT] --rho [NUMBER]
```
Arguments:
- `--task`: Specifies the inference task type and model scale
(e.g., i2v-14B).
- `--ckpt_dir`: Path to the Wan2.1 Image-to-Video model checkpoint directory
(e.g., ./weights/Wan2.1-I2V-14B-720P).
- `--image`: Path to the reference left-view first frame.This frame serves as the initialization image for the image-to-video generation process and will be automatically generated in Step 3 from the input video frames (e.g., frames_left_0.png).
- `--src_video`: Path to the video generated from Step 1
(e.g., root/GeoBVS/StereoCrafter/outputs/skiing_splatting_results.mp4).
- `--size`: Output video resolution in WIDTH,HEIGHT format
(e.g., 832*480).
- `--offload_model`: Enables CPU offloading to reduce GPU memory usage during inference(e.g., True).
- `--frame_num`: Number of frames to generate in the refined stereo video sequence
(e.g., 37).
- `--prompt`: Text prompt used to guide visual refinement and motion generation.
- `--rho`: A scaling hyperparameter that empirically dictates the overall intensity of the geometric constraints(e.g., 2).

The third step performs intra-step latent refinement using the Wan2.1 I2V model to enhance stereo consistency, improve visual quality, and generate the final refined right-view video sequence.

<img src="assets/skiing_sbs.jpg" alt="skiing_sbs" width="800"/> 


## 🤝 Acknowledgements

We would like to thank the contributors to the [Wan](https://github.com/Wan-Video/Wan2.1), [StereoCrafter](https://github.com/TencentARC/StereoCrafter), [DepthCrafter](https://github.com/Tencent/DepthCrafter), [vggt](https://github.com/facebookresearch/vggt) and [VGGT4D](https://github.com/3DAgentWorld/VGGT4D) repositories, for their open research.




## 📚 Citation

```bibtex

```
