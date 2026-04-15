import os
import torch # NOTE: Do not remove this.
from ssqr.torch_lib import Sources

CUDA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)))
Sources(CUDA_FOLDER).register_sources("ssqr_cuda",
                                      ["quant.cpp"],
                                      ["gptq_matryoshka_kernel.cu"],
                                      cuda_flags="-O3 -lineinfo -arch=native -g -std=c++20",
                                      cpp_flags="-O3 -lineinfo -g",
                                      global_dictionary=globals())
