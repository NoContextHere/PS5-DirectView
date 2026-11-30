# Licences of the bundled models

These weight files are not DirectView's code; each keeps the licence listed here.
Why each GPU gets which file: docs/MODELS.md.

- `nire/nire_small_x2.onnx`: NIRE small x2. AGPL-3.0, same as DirectView; trained on CC-BY 3.0 footage (see below). By DirectView project. Source: https://github.com/NoContextHere/PS5-DirectView/blob/main/tools/models/configs/default_small_x2.yaml
- `nire/nire_base_x2.onnx`: NIRE base x2. AGPL-3.0, same as DirectView; trained on CC-BY 3.0 footage (see below). By DirectView project. Source: https://github.com/NoContextHere/PS5-DirectView/blob/main/tools/models/configs/default_base_x2.yaml
- `nire/2x-NomosUni-compact-multijpg.onnx`: NomosUni Compact x2 multijpg (extra). CC-BY-4.0. By Helaman. Source: https://openmodeldb.info/models/2x-NomosUni-compact-multijpg
- `nire/2x-Compact-Pretrain.onnx`: Compact x2 pretrain (extra). WTFPL. By zarxrax. Source: https://openmodeldb.info/models/2x-Compact-Pretrain
- `nire/2x-UltraCompact-Pretrain.onnx`: UltraCompact x2 pretrain (extra). WTFPL. By zarxrax. Source: https://openmodeldb.info/models/2x-UltraCompact-Pretrain
- `nire/2x-HFA2k-compact-multijpg.onnx`: HFA2k Compact x2 multijpg (anime) (extra). CC-BY-4.0. By Helaman. Source: https://openmodeldb.info/models/2x-HFA2k-compact-multijpg
- `rife/rife_v4.25-lite_s1.0_fp16.onnx`: RIFE 4.25 lite. MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.25_s1.0_fp16.onnx`: RIFE 4.25. MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.25-heavy_s1.0_fp16.onnx`: RIFE 4.25 heavy. MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.15-lite_s1.0_fp16.onnx`: RIFE 4.15 lite (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.6_s1.0_fp16.onnx`: RIFE 4.6 (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.17-lite_s1.0_fp16.onnx`: RIFE 4.17 lite (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.18_s1.0_fp16.onnx`: RIFE 4.18 (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.22-lite_s1.0_fp16.onnx`: RIFE 4.22 lite (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.22_s1.0_fp16.onnx`: RIFE 4.22 (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.26_s1.0_fp16.onnx`: RIFE 4.26 (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.26-heavy_s1.0_fp16.onnx`: RIFE 4.26 heavy (extra). MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE

## Training data of the NIRE models

The NIRE defaults were trained by this project on frames of two open films by the Blender Foundation,
both CC-BY 3.0: Sintel (c) copyright Blender Foundation | durian.blender.org and
Tears of Steel (c) copyright Blender Foundation | mango.blender.org, taken from Xiph.org's
lossless 4K frame archives (media.xiph.org). tools/models/make_trainset.py lists the exact frames.

## Ready-made upscalers from OpenModelDB (extras)

`nire/2x-NomosUni-compact-multijpg.onnx` and `nire/2x-HFA2k-compact-multijpg.onnx` are by Helaman and are licensed
under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). `nire/2x-Compact-Pretrain.onnx` and `nire/2x-UltraCompact-Pretrain.onnx`
are by zarxrax under the WTFPL (http://www.wtfpl.net/). Source pages are listed above.
Changes made by DirectView: the original PyTorch weights were converted to ONNX with FP16 weights
(tools/models/export_sr.py); the network and what it computes are otherwise unchanged. The authors do not endorse
DirectView. No warranties are given.

## MIT licence (RIFE weights, Practical-RIFE)

Copyright (c) 2021 hzwer

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
notice and this permission notice shall be included in all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
