[README.md](https://github.com/user-attachments/files/35645800/README.md)
# arena-mech-interp# ARENA 3.0 — Deep Learning Fundamentals & Mechanistic Interpretability

My work through [ARENA 3.0](https://github.com/callummcdougall/ARENA_3.0), an intensive curriculum in ML engineering and transformer interpretability. Exercise prompts and test suites come from ARENA; the implementations in these notebooks are my own.

**Stack:** Python, PyTorch, einops, jaxtyping · run on Google Colab (GPU)

## Notebooks

| Section | Topic | What I built | Status |
|---|---|---|---|
| [0.1 Ray Tracing](0_1_Ray_Tracing_exercises.ipynb) | Batched tensor operations | A ray tracer written entirely in vectorized PyTorch: ray–segment and ray–triangle intersection via batched linear solves, full mesh rendering, a 3D rotation matrix, a GPU-accelerated renderer, and Lambertian shading | ✅ Complete incl. bonus · 6/6 test suites passing |
| [0.2 CNNs & ResNets](0_2_CNNs_and_ResNets_exercises.ipynb) ([nbviewer](https://nbviewer.org/github/CodeInquirer2000/arena-mech-interp/blob/main/0_2_CNNs_and_ResNets_exercises.ipynb)) | Neural network modules from scratch | Custom `Linear`, `ReLU`, `Flatten`, MLP, `Conv2d`, `BatchNorm2d` (with running statistics) and residual blocks, assembled into **ResNet-34**; loaded pretrained ImageNet weights and **matched the reference model's predictions exactly**. Bonus: conv1d/conv2d, padding and max-pooling from first principles using strided tensor views (`as_strided`) | ✅ Complete incl. bonus · 19 test suites passing |
| [0.0 Prerequisites](0_0_Prerequisites_exercises.ipynb) | Tensor manipulation, einops & einsum | Tensor indexing, `gather`, and batched cross-entropy exercises | 🚧 In progress |

> The CNNs & ResNets notebook is ~14 MB; if GitHub shows "Unable to render," use the nbviewer link.

## Highlights

- **ResNet-34 from scratch:** every layer re-implemented as an `nn.Module`, structured to load torchvision's pretrained weights directly — output predictions match the reference model on the test images.
- **Convolutions without `nn.Conv2d`:** convolution and pooling built by constructing strided views over the input tensor and reducing with `einsum`, avoiding Python loops.
- **Vectorized rendering:** ray tracing a full mesh as one batched linear-algebra problem across all rays × triangles, then moved to GPU.

## Running the notebooks

Each notebook opens in Colab (`Open in Colab` link at the top). Run the setup cell first; it installs ARENA's dependencies and test utilities. A GPU runtime is recommended for 0.1 (GPU rendering) and 0.2 (ResNet).

## Roadmap

- [ ] Finish 0.0 (einops & einsum)
- [ ] Remaining Chapter 0 sections (optimization, backpropagation)
- [ ] Chapter 1 — Transformer interpretability: building a transformer from scratch, TransformerLens, induction heads and circuit analysis
