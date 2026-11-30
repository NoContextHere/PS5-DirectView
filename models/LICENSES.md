# Licences of the default models

These weight files are not DirectView's code; each keeps the licence listed here.
Why each GPU gets which file: docs/MODELS.md.

- `nire/nire_small_x2.onnx`: NIRE small x2. AGPL-3.0, same as DirectView; trained on CC-BY 3.0 footage (see below). By DirectView project. Source: https://github.com/NoContextHere/PS5-DirectView/blob/main/tools/models/configs/default_small_x2.yaml
- `rife/rife_v4.25-lite_s1.0_fp16.onnx`: RIFE 4.25 lite. MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.25_s1.0_fp16.onnx`: RIFE 4.25. MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE
- `rife/rife_v4.25-heavy_s1.0_fp16.onnx`: RIFE 4.25 heavy. MIT. By hzwer (Practical-RIFE). Source: https://github.com/hzwer/Practical-RIFE

## Training data of the NIRE models

The NIRE defaults were trained by this project on frames of two open films by the Blender Foundation,
both CC-BY 3.0: Sintel (c) copyright Blender Foundation | durian.blender.org and
Tears of Steel (c) copyright Blender Foundation | mango.blender.org, taken from Xiph.org's
lossless 4K frame archives (media.xiph.org). tools/models/make_trainset.py lists the exact frames.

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
