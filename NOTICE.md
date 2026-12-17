# Notices

The code and the trained parameters are under the [MIT licence](LICENSE). This comes from others:

- **Radar data.** `assets/radar.npz`, and the recordings the parameters were learned from: data of the National Institute
  of Standards and Technology (NIST), which we gratefully acknowledge as the source. We changed the data in December 2026:
  the antenna positions and patterns of one set-up were taken out and scaled, and the pulse, the calibration and the noise
  were estimated from the recordings. Terms: https://www.nist.gov/open/license
- **Example motions.** Generated with [Kimodo](https://github.com/nv-tlabs/kimodo) (NVIDIA, model Kimodo-SMPLX-RP-v1), for
  non-commercial research.
- **Bodies of the examples.** SMPL-X bodies, used courtesy of the Max Planck Institute for Intelligent Systems under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  ([SMPL-X Body License](https://smpl-x.is.tue.mpg.de/bodylicense.html)), posed by us. The body of `walk_fall_forward` is
  [MHR](https://github.com/facebookresearch/MHR) (Meta Platforms), [Apache License
  2.0](https://www.apache.org/licenses/LICENSE-2.0), fitted to the motion by us.
- **Libraries** in `viewer/lib`: three.js (MIT) and pako (MIT and zlib). Their licence texts are in the same folder.
