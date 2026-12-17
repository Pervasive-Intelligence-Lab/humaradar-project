# HumaRadar

[Project page](https://pervasive-intelligence-lab.github.io/humaradar-project/) ·
[Paper](https://pervasive-intelligence-lab.github.io/humaradar-project/assets/HumaRadar.pdf)

HumaRadar simulates the radar image of a moving person. This repository holds the trained parameters and the code to use
them.

![The page: place the radar, give a motion, simulate its radar image](docs/page.png)

## Quick start

    git clone --depth 1 https://github.com/Pervasive-Intelligence-Lab/humaradar-project.git
    cd humaradar-project
    pip install -r requirements.txt     # Python 3.10 or newer
    python serve.py

Open http://127.0.0.1:8000:

1. **Radar:** drag the transmitter (TX) and the receiver (RX), or type their positions.
2. **Motion:** choose an example, or write a sentence (needs Kimodo, see below).
3. **Radar image:** press "Simulate".

## Connect Kimodo

[Kimodo](https://github.com/nv-tlabs/kimodo) turns a sentence into a motion. It needs an NVIDIA GPU with 17 GB of free
memory, or 3 GB with `TEXT_ENCODER_DEVICE=cpu` in front of the commands of step 3.

1. On Hugging Face, request access to
   [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) and
   [Kimodo-SMPLX-RP-v1](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1). Then install Kimodo:

       conda create -n kimodo python=3.10
       conda activate kimodo
       pip install torch
       pip install git+https://github.com/nv-tlabs/kimodo.git
       hf auth login
       which python

2. Download SMPL-X v1.1, the body model of Kimodo's motions, from https://smpl-x.is.tue.mpg.de and unpack it.

3. Back in the environment of HumaRadar, put in your two paths: `KIMODO_PYTHON` is what `which python` printed,
   `MODEL_DIR` is the unpacked folder `models`.

       KIMODO_PYTHON tools/kimodo_generate.py "A person waves." test.npz
       python serve.py --kimodo-python KIMODO_PYTHON --smplx-model MODEL_DIR

   The first line is needed only once: it downloads Kimodo's models (17 GB).

## Import a motion

Drop the file on the page:

- a motion made with Kimodo itself, the file that ends in `_amass.npz`:

      kimodo_gen "A person waves with the right hand." --model Kimodo-SMPLX-RP-v1 --output my_wave

- any other motion of an MHR or SMPL-X body: an `.npz` with `verts` [frames, vertices, 3] in metres (y up), `faces` and
  `fps`.

## Python

```python
import humaradar
from humaradar import motion

sim = humaradar.Simulator()
m = motion.load("examples/motions/wave.npz")
verts, _ = motion.place(m, sim.radar.floor_z)
out = sim.run(verts, m.faces, keep_responses=True)

out.responses  # the radar signal: [frames, delay, receive elements]
out.voxels     # the radar image of every frame
```

## Licence

The code and the trained parameters are under the [MIT licence](LICENSE). The example motions were generated with Kimodo
and are for non-commercial use. [NOTICE.md](NOTICE.md) lists what comes from others.

## Citation

```bibtex
@misc{si2026humaradar,
  title  = {HumaRadar: A High-Fidelity Differentiable Millimeter-Wave Radar Simulator for Human Sensing},
  author = {Si, Runnan and Caromi, Raied and Berweger, Samuel and Senic, Jelena and Gentile, Camillo and
            Shangguan, Longfei and Jamieson, Kyle and An, Zhenlin},
  year   = {2026},
  note   = {Preprint},
  url    = {https://pervasive-intelligence-lab.github.io/humaradar-project/}
}
```
