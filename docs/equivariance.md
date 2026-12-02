# cuEquivariance adapter

The adapter dispatches all eight public cuEquivariance PyTorch classes, with O(3), ir_mul layout, shared internal weights, evaluation mode, and forward-only timing. Size is the batch dimension. Rotation uses three sampled Euler angles. Symmetric contraction uses one element class and configurable degree (default 3). Spherical harmonics uses degrees 0 through lmax (default 3).

The candidate defaults to native fused_tp for linear and tensor products, and uniform_1d for other polynomial operators. A patched FastEq cuEquivariance installation is rejected to avoid mislabeling its kernels as NVIDIA. Explicit `method` overrides are recorded. The CPU reference uses the same module's naive PyTorch implementation; this is not an independent e3nn oracle. BatchNorm uses the documented cuequivariance_torch.layers.BatchNorm namespace, verified present in native 0.8.0. Evaluation uses fixed initialized running statistics. Nonzero derivative requests raise NotImplementedError.

Remote GPU1 integration against native cuEquivariance-torch 0.8.0 passed all eight operators with default irreps and batch 4 in float32 and float64. Maximum absolute differences were 9.54e-6 and 1.25e-14 respectively. Structured evidence is in reports/equivariance-api-validation.json. No backward benchmark is provided.

`run` returns device tensors. `snapshot` performs CPU transfer outside timing. Imports are lazy; missing dependencies raise ModuleNotFoundError. Required packages are torch, cuequivariance, cuequivariance-torch, and numpy. CUDA integration tests skip when packages or hardware are absent. Real GPU execution and version compatibility remain unverified locally.

API sources consulted December 2, 2026: NVIDIA's generated API pages at https://docs.nvidia.com/cuda/cuequivariance/api/generated/cuequivariance_torch.Linear.html and corresponding class pages for ChannelWiseTensorProduct, FullyConnectedTensorProduct, SymmetricContraction, SphericalHarmonics, Rotation, Inversion, and layers.BatchNorm. cuEquivariance releases change available methods; this adapter does not silently substitute another backend.
