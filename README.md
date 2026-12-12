<h1 align="center">Particle Forcing</h1>
<p align="center"><strong>Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation</strong></p>

<p align="center">
  Liang Dong<sup>1,2</sup>, Haowen Xu<sup>1</sup>, Tieyue Yin<sup>1,3</sup>, Yunfeng Wu<sup>1,4</sup>,<br>
  Jun Sun<sup>3</sup>, Songhua Liu<sup>1,*</sup>, Yingtian Zou<sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup> Shanghai Jiao Tong University · <sup>2</sup> Carnegie Mellon University<br>
  <sup>3</sup> Nanjing University · <sup>4</sup> The University of Hong Kong<br>
  <small>* Corresponding authors</small>
</p>

<p align="center">
    <a href="https://brady-png.github.io/parforce-project/"><img src="https://img.shields.io/badge/Project%20Page-2563EB?style=flat" height="28" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.37479v2"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat" height="28" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/BRADY99/ParForce"><img src="https://img.shields.io/badge/Model%20Weights-Hugging%20Face-F5C542?style=flat&amp;logo=huggingface&amp;logoColor=white" height="28" alt="Model weights on Hugging Face"></a>
</p>

<p align="center">
  <img src="assets/teaser.webp" width="960" alt="ParForce-generated videos with their projected particles and surface-depth sequences.">
</p>

ParForce uses projected particles and surface depth to guide motion and occlusion. A distilled four-step student generates video from a first frame and text.

## Results

### Teacher

Particle and surface-depth conditions with the generated video.

<p align="center">
  <img src="assets/parforce-teacher-row-1.gif" width="100%" alt="Teacher: soft body in wind, red wine pour, and milk pour, each with particle and depth conditions."><br>
  <img src="assets/parforce-teacher-row-2.gif" width="100%" alt="Teacher: die on fabric, pull books, and dominoes, each with particle and depth conditions.">
</p>

**Teacher benchmark.** 150 paired cases. Bold indicates the best result within each backbone. V-Int. and P-Phys. are VLM pass rates for visual integrity and physical plausibility.

| Method | Backbone | FID ↓ | FVD ↓ | LPIPS ↓ | PSNR ↑ | SSIM ↑ | EPE ↓ | Canny F1 ↑ | D-nRMSE ↓ | V-Int. ↑ | P-Phys. ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tora | CogVideoX 5B | 45.05 | 424.8 | 0.166 | 26.22 | 0.914 | 6.443 | 0.653 | 0.089 | 0.413 | 0.213 |
| Go-with-the-Flow | CogVideoX 5B | 46.62 | 309.1 | 0.133 | 26.20 | 0.931 | 6.971 | 0.709 | 0.075 | 0.373 | 0.133 |
| ParForce | CogVideoX 5B | **29.31** | **143.0** | **0.057** | **31.04** | **0.960** | **3.962** | **0.823** | **0.045** | **0.667** | **0.293** |
| RealWonder | Wan2.1 1.3B | 35.47 | 252.2 | 0.082 | 29.37 | 0.946 | 5.638 | 0.759 | 0.052 | 0.407 | 0.187 |
| ParForce | Wan2.1 1.3B | **20.51** | **64.56** | **0.027** | **35.37** | **0.974** | **2.417** | **0.929** | **0.030** | **0.800** | **0.300** |
| Go-with-the-Track | Wan2.2 14B | **18.81** | 70.18 | 0.029 | 34.00 | 0.975 | 2.251 | 0.922 | **0.028** | 0.820 | 0.313 |
| ParForce | Wan2.2 14B | 19.93 | **62.00** | **0.025** | **36.55** | **0.976** | **2.238** | **0.936** | 0.029 | **0.860** | **0.327** |
| Original H3 | H3 33B | 34.39 | 290.7 | 0.141 | 27.25 | 0.932 | 8.826 | 0.677 | 0.082 | 0.873 | 0.320 |
| ParForce | H3 33B | **22.03** | **69.25** | **0.028** | **33.77** | **0.972** | **3.176** | **0.923** | **0.031** | **0.887** | **0.393** |

### Student

Both models use four steps with the same first frame and prompt. Red numbers show the Physics-IQ score gain over H3 Turbo.

<p align="center">
  <img src="assets/parforce-student-row.gif" width="100%" alt="ParForce Student vs. H3 Turbo: Roll into box 88.51 vs. 26.52 (+61.99), paper smoke 96.38 vs. 52.83 (+43.55), and ball and block fall 48.60 vs. 6.45 (+42.15).">
</p>

**Student benchmark.** VBench and Physics-IQ Verified. Best results are bold, second best are underlined, and Dynamic is unranked. [Evaluation details](https://arxiv.org/html/2611.37479v2#S4).

| Method | Backbone | Steps | Subject ↑ | Background ↑ | Smoothness ↑ | Dynamic | Aesthetic ↑ | Imaging ↑ | Physics-IQ Verified ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wan2.2-TI2V | Wan2.2 5B | 50 | 90.89 | 94.11 | 99.21 | 47.95 | 41.49 | <ins>55.60</ins> | 27.70 |
| CogVideoX-I2V | CogVideoX 5B | 50 | 91.95 | 95.15 | 99.27 | 41.10 | 42.30 | 53.59 | 28.90 |
| H3 Turbo | H3 33B | 4 | <ins>93.46</ins> | <ins>95.59</ins> | <ins>99.41</ins> | 31.51 | <ins>43.90</ins> | **60.06** | <ins>32.64</ins> |
| ParForce Student | H3 33B | 4 | **95.42** | **96.81** | **99.63** | 12.33 | **44.74** | 50.06 | **40.00** |

## Method

<img src="assets/method.webp" width="960" alt="ParForce teacher and student architecture, including the physical conditions and the distillation path.">

| Component | Inputs | Output |
| --- | --- | --- |
| Physical condition constructor | First frame and action, with prepared actor perception for rigid scenes | Projected particle states and visible surface depth |
| ParForce Teacher | First frame, prompt, particles, and depth | Motion-controlled RGB video |
| ParForce Student | First frame and prompt | RGB video in four denoiser calls |

During distillation, the teacher supplies guidance from particle and depth sequences while the student learns to generate from the first frame and text.

## Quick start

### 1. Prepare the environment

Use an Ascend NPU environment with Python 3.12, CANN 9.0.1, PyTorch 2.7.1 and matching `torch_npu`. The inference entry points were smoke-tested on four Ascend 910B devices. Initialize CANN and install FFmpeg with libx264. The [bundled runtime](runtime/README.md) provides the VideoX-Fun source used by the launchers.

```bash
git clone https://github.com/Brady-png/ParForce.git
cd ParForce

python -m pip install "huggingface_hub[cli]" pillow numpy opencv-python-headless \
  diffusers==0.40.0 transformers==5.14.1 peft==0.20.0 \
  safetensors==0.8.0 tokenizers==0.22.2
```

### 2. Download the base and adapters

| Model | Download | Inputs |
| --- | --- | --- |
| MiniMax-H3 FL2VA | [Upstream base](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/FL2VA) | Shared base for both commands |
| ParForce H3 Teacher | [Teacher adapter](https://huggingface.co/BRADY99/ParForce/blob/main/conditioned_models/parforce_h3_conditioned.safetensors) · [Union 2.0](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0) | First frame, prompt, particles, depth |
| ParForce H3 Student | [Student adapter](https://huggingface.co/BRADY99/ParForce/blob/main/parforce_h3_student.safetensors) | First frame and prompt |

```bash
hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' --local-dir weights/minimax-h3
hf download BRADY99/ParForce \
  conditioned_models/parforce_h3_conditioned.safetensors \
  parforce_h3_student.safetensors --local-dir weights/parforce
hf download alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0 \
  MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors --local-dir weights/union
```

### 3. Run Teacher inference

```bash
input_dir=/path/to/teacher-inputs
python infer.py teacher --base weights/minimax-h3/FL2VA --runtime runtime \
  --adapter weights/parforce/conditioned_models/parforce_h3_conditioned.safetensors \
  --control weights/union/MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors \
  --first-frame "$input_dir/first_frame.png" --prompt-file "$input_dir/prompt.txt" \
  --particle "$input_dir/particles.mp4" --depth "$input_dir/depth.mp4" \
  --work-dir runs/teacher --devices 4 --seed 42
```

Output is `runs/teacher/outputs/result.mp4`. Use your own first frame, prompt, particle video and depth video. Keep the first frame and both control videos registered to the same camera view.

### 4. Run four-step Student inference

```bash
input_dir=/path/to/student-inputs
python infer.py student --base weights/minimax-h3/FL2VA --runtime runtime \
  --adapter weights/parforce/parforce_h3_student.safetensors \
  --first-frame "$input_dir/first_frame.png" --prompt-file "$input_dir/prompt.txt" \
  --work-dir runs/student --devices 4 --seed 42
```

Output is `runs/student/outputs/student/result.mp4`. Use your own first frame and prompt. Both launchers write inference receipts beside the video. Use a fresh work directory per run.

## Condition rendering

The constructor produces synchronized `particles.mp4` and `depth.mp4` from the simulated state and a shared camera. It uses OpenCV, NumPy, SciPy, Pillow, trimesh, Numba, MuJoCo, and FFmpeg with libx264.

### Cloth and pouring from a first frame

Supported cloth actions include local grips, folds, returning lifted edges to the support, and wind on attached cloth. The liquid route pours into a stationary vessel and can preserve a visible initial fill or stream. The simulator represents the liquid's geometry and flow. Its color and appearance come from the text passed to the video generator.

Create `inputs.json` with a unique case ID, a 384 × 256 RGB frame, and the original text for each case. Image paths are relative to the manifest.

```json
[
  {
    "case": "cloth_fold",
    "image": "first_frame.png",
    "prompt": "Initial Scene: A towel lies on a table. External Force: Lift its left edge and fold it toward the right."
  }
]
```

The offline agent uses a local [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) checkpoint. Download the revision listed in the [checkpoint manifest](parforce/conditions/policies/qwen-weights.json). Use Transformers with `Qwen3_5MoeForConditionalGeneration`, Accelerate, and a compatible Ascend PyTorch runtime. The verified BF16 configuration uses five 64 GiB Ascend devices.

```bash
python -m parforce.conditions.verify_checkpoint /path/to/qwen-checkpoint
python -m parforce.conditions.material_agent \
  --manifest inputs.json --model /path/to/qwen-checkpoint \
  --output runs/material-conditions --devices 5 --rounds 4 --batched-npu-experts
```

Each accepted attempt has a compiled plan, solver states, both condition videos, and a review record. Review the initial alignment, action, physical continuity, and agreement between the two videos before supplying them to the teacher.

### Rendering prepared plans

The renderer runs on CPU with a prepared rigid, cloth, or pouring plan. Rigid plans supply masks, camera-space depth, and action fields. Use a fresh output directory. The result reports technical checks for each condition pair.

```bash
python -m parforce.conditions.run --manifest plans.json --output runs/conditions
```

## Model terms

The upstream models and runtime retain their own terms. [MiniMax-H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) · [Union 2.0 license](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0/blob/main/LICENSE) · [VideoX-Fun license](runtime/licenses/VideoX-Fun-LICENSE.txt)

## Citation

```bibtex
@misc{dong2026particleforcingguidingspatiotemporal,
  title         = {Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation},
  author        = {Liang Dong and Haowen Xu and Tieyue Yin and Yunfeng Wu
                   and Jun Sun and Songhua Liu and Yingtian Zou},
  year          = {2026},
  eprint        = {2611.37479},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.37479v2}
}
```
