<h1 align="center">GeoSVS</h1>

<h3 align="center">Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis</h3>

<p align="center">
  <a href="https://openreview.net/profile?id=~Yu_Jiang22">Yu Jiang</a><sup>1 2</sup>,
  <a href="https://openreview.net/profile?id=~Xiaoyan_Li4">Xiaoyan Li</a><sup>2</sup>,
  <a href="https://openreview.net/profile?id=~Chaofeng_Chen1">Chaofeng Chen</a><sup>1 3 *</sup>
</p>

<p align="center">
  <sup>1</sup>School of Artificial Intelligence, Wuhan University<br>
  <sup>2</sup>Beijing University of Technology<br>
  <sup>3</sup>Institute for Math and AI, Wuhan<br>
   <sub><em>*Corresponding author</em></sub>
</p>

<div align="center">
<a href="https://arxiv.org/abs/2612.28176" target="_blank" rel="noopener noreferrer">
  <img src="https://img.shields.io/badge/arXiv-PDF-a92225" alt="arXiv PDF">
</a> &emsp;
<a href='https://mindvision-ai.github.io/GeoSVS/'><img src='https://img.shields.io/badge/Project_Page-Page-64fefe' alt='Project Page'></a> &emsp;
<a href='https://huggingface.co/datasets/mindvision-ai/StereoBench-100'><img src='https://img.shields.io/badge/Dataset-HuggingFace-yellow' alt='Dataset'></a> 
</div>


<p align="center">
  <img src="assets/figure1.jpg" width="100%" alt="GeoSVS overview.">
</p>

**GeoSVS** enables training-free stereoscopic video synthesis by bridging explicit geometric constraints and the generative priors of pretrained video diffusion models. It leverages cross-frame geometric correspondences to recover disoccluded regions and geometry-aware latent refinement to preserve structural fidelity, realistic textures, and temporal consistency across stereo views.

<p align="center">
  <img src="assets/figure2.jpg" width="100%" alt="GeoSVS framework.">
</p>

## 📣 News
- `2026/12/17` We released our inference code and benchmark.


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
git clone --recursive https://github.com/MindVision-AI/GeoSVS.git
cd GeoSVS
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
cd GeoSVS/weights
git clone “https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt”
```
#### 5.   Download the [Wan2.1-I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) model for the Intra-Step Latent Refinement.
```bash
cd GeoSVS/weights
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
- `--input_video_path`: Path to the input video (e.g., `/root/GeoSVS/example.mp4`).
- `--output_video_path`: Path to the output video (e.g., `./outputs/splatting_results.mp4`).
- `--max_disp`: Parameter controlling the maximum disparity between the generated right video and the input left video. Default value is `20` pixels.

The first step generates a video grid with input video, visualized depth map, occlusion mask, and splatting right video, as shown below:

<img src="assets/splatting_results.png" alt="splatting_results" width="800"/> 

#### 2. .Cross-Frame Geometry-Aided Sampling
Execute the following command:
```bash
cd GeoSVS
python cross_frame_geometry_aided_sampling.py --video_path [PATH] --num_frames [NUMBER]
```
Arguments:
- `--video_path`: Path to the splatting video result generated by the first stage
(e.g., ./outputs/splatting_results.mp4).
- `--num_frames`: Number of frames to be sampled from the splatting video for geometry-aware processing
(e.g., 37). This should match the number of frames expected in the next refinement stage.

The second step performs cross-frame geometry-aware sampling to improve spatial consistency across frames before latent refinement. It prepares aligned frame data for the next stage, as shown below:

<div style="display: flex; justify-content: center; gap: 10px;">
    <img src="assets/mask.png" alt="mask" width="400"/>
    <img src="assets/left.png" alt="left" width="400"/>
</div>


#### 3. Intra-Step Latent Refinement
Execute the following command:
```bash
cd GeoSVS
python intra_step_latent_refinement.py --task i2v-14B --ckpt_dir [PATH] --image [PATH] --src_video [PATH] --size [WIDTH]*[HEIGHT] --offload_model True --frame_num [NUMBER] --prompt [TEXT PROMPT] --rho [NUMBER]
```
Arguments:
- `--task`: Specifies the inference task type and model scale
(e.g., i2v-14B).
- `--ckpt_dir`: Path to the Wan2.1 Image-to-Video model checkpoint directory
(e.g., ./weights/Wan2.1-I2V-14B-720P).
- `--image`: Path to the reference left-view first frame.This frame serves as the initialization image for the image-to-video generation process and will be automatically generated in Step 3 from the input video frames (e.g., frames_left_0.png).
- `--src_video`: Path to the video generated from Step 1
(e.g., root/GeoSVS/StereoCrafter/outputs/splatting_results.mp4).
- `--size`: Output video resolution in WIDTH,HEIGHT format
(e.g., 832*480).
- `--offload_model`: Enables CPU offloading to reduce GPU memory usage during inference(e.g., True).
- `--frame_num`: Number of frames to generate in the refined stereo video sequence
(e.g., 37).
- `--prompt`: Text prompt used to guide visual refinement and motion generation.
- `--rho`: A scaling hyperparameter that empirically dictates the overall intensity of the geometric constraints(e.g., 2).

The third step performs intra-step latent refinement using the Wan2.1 I2V model to enhance stereo consistency, improve visual quality, and generate the final refined right-view video sequence.

<img src="assets/sbs.png" alt="sbs" width="800"/> 


## 🤝 Acknowledgements

We would like to thank the contributors to the [Wan](https://github.com/Wan-Video/Wan2.1), [StereoCrafter](https://github.com/TencentARC/StereoCrafter), [DepthCrafter](https://github.com/Tencent/DepthCrafter), [vggt](https://github.com/facebookresearch/vggt) and [VGGT4D](https://github.com/3DAgentWorld/VGGT4D) repositories, for their open research.




## 📚 Citation

```bibtex
@misc{jiang2026seeingocclusionssteeringvideo,
      title={Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis}, 
      author={Yu Jiang and Xiaoyan Li and Chaofeng Chen},
      year={2026},
      eprint={2612.28176},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.28176}, 
}
```


## License

The source code of GeoSVS is released under the [MIT License](LICENSE).
Pretrained model weights, including Wan2.1, Stable Video Diffusion, DepthCrafter, VGGT, and VGGT4D, as well as third-party code and datasets, remain subject to their respective upstream licenses and terms.
These model weights and datasets are not redistributed with this repository.

