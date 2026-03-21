"""
TensorRT runtime wrapper for FoundationPose RefineNet / ScoreNet.

Uses the official NVIDIA TAO ONNX models from NGC:
    https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/foundationpose

These use native NCHW layout — same as PyTorch — so NO transpose is needed.

Provides a drop-in replacement for:
    self.model(A, B)  →  {"trans": (B,3), "rot": (B,3)}

Compatible with TensorRT 8.5+ (JetPack 5.x) and TensorRT 10.x (desktop).

ONNX model specs (TAO deployable_v1.0):
  Refine model (refiner_net.onnx):
    inputA:  (batch_size, 6, 160, 160)   NCHW float32
    inputB:  (batch_size, 6, 160, 160)   NCHW float32
    trans:   (batch_size, 3)             translation update
    rot:     (batch_size, 3)             rotation update (axis-angle)

  Score model (score_net.onnx):
    inputA:  (batch_size, 6, 160, 160)   NCHW float32
    inputB:  (batch_size, 6, 160, 160)   NCHW float32
    score_logit: (batch_size, 1)         pose score
"""

import os
import logging
import torch

logger = logging.getLogger(__name__)

# Lazy import — TensorRT may not be installed
trt = None

def _ensure_trt():
    global trt
    if trt is None:
        import tensorrt as _trt
        trt = _trt


class TRTModel:
    """
    Loads a serialised TensorRT engine (.plan / .engine) and provides
    a __call__(A, B) interface compatible with RefineNet.forward().

    The TAO ONNX models use NCHW layout — same as PyTorch — so inputs
    are passed directly without any transpose.

    Parameters
    ----------
    engine_path : str
        Path to the .engine / .plan file.
    model_type : str
        'refine' or 'score' — determines how outputs are mapped.
    """

    def __init__(self, engine_path: str, model_type: str = "refine"):
        _ensure_trt()

        if not os.path.isfile(engine_path):
            raise FileNotFoundError(f"TRT engine not found: {engine_path}")

        self.model_type = model_type
        self.logger_trt = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger_trt)

        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine from {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        # Discover bindings
        self._input_names = []
        self._output_names = []
        self._output_dtypes = {}

        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            if self.engine.binding_is_input(i):
                self._input_names.append(name)
            else:
                self._output_names.append(name)
                trt_dtype = self.engine.get_binding_dtype(i)
                self._output_dtypes[name] = self._trt_to_torch_dtype(trt_dtype)

        logger.info(
            f"TRT {model_type} engine loaded: inputs={self._input_names}, "
            f"outputs={self._output_names}"
        )

        # Pre-allocated output buffers (reused across calls)
        self._output_buffers = {}

    @staticmethod
    def _trt_to_torch_dtype(trt_dtype):
        mapping = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int8: torch.int8,
        }
        return mapping.get(trt_dtype, torch.float32)

    def _ensure_output_buffer(self, name: str, shape: tuple, dtype: torch.dtype):
        """Allocate or reuse a CUDA output buffer."""
        if name in self._output_buffers:
            buf = self._output_buffers[name]
            if buf.shape == shape and buf.dtype == dtype:
                return buf
        buf = torch.empty(shape, dtype=dtype, device="cuda")
        self._output_buffers[name] = buf
        return buf

    @torch.inference_mode()
    def __call__(self, A: torch.Tensor, B: torch.Tensor) -> dict:
        """
        Run inference — drop-in replacement for RefineNet.forward(A, B).

        Parameters
        ----------
        A : Tensor  (B, 6, 160, 160)  — rendered crop (NCHW)
        B : Tensor  (B, 6, 160, 160)  — observed crop  (NCHW)

        Returns
        -------
        For refine:  {"trans": (B, 3), "rot": (B, 3)}
        For score:   {"score": (B,)}
        """
        # TAO ONNX uses NCHW — same as PyTorch, no transpose needed
        A_in = A.contiguous().float()
        B_in = B.contiguous().float()

        # Set dynamic input shapes
        # TAO binding names: "inputA", "inputB"
        input1_name = self._input_names[0]
        input2_name = self._input_names[1]

        idx1 = self.engine.get_binding_index(input1_name)
        idx2 = self.engine.get_binding_index(input2_name)
        self.context.set_binding_shape(idx1, tuple(A_in.shape))
        self.context.set_binding_shape(idx2, tuple(B_in.shape))

        # Prepare output buffers
        outputs = {}
        for name in self._output_names:
            idx = self.engine.get_binding_index(name)
            shape = tuple(self.context.get_binding_shape(idx))
            dtype = self._output_dtypes[name]
            buf = self._ensure_output_buffer(name, shape, dtype)
            outputs[name] = buf

        # Build bindings array (device pointers)
        bindings = [None] * self.engine.num_bindings
        bindings[idx1] = A_in.data_ptr()
        bindings[idx2] = B_in.data_ptr()
        for name, buf in outputs.items():
            bindings[self.engine.get_binding_index(name)] = buf.data_ptr()

        # Execute async on dedicated CUDA stream
        self.context.execute_async_v2(
            bindings=bindings,
            stream_handle=self.stream.cuda_stream,
        )
        self.stream.synchronize()

        # Map outputs to RefineNet-compatible dict
        if self.model_type == "refine":
            # TAO outputs: "trans" (B,3), "rot" (B,3)
            return {
                "trans": outputs["trans"].float(),
                "rot": outputs["rot"].float(),
            }
        elif self.model_type == "score":
            # TAO output: "score_logit" (B,1) → squeeze to (B,)
            return {
                "score": outputs["score_logit"].float().squeeze(-1),
            }
        else:
            # Generic fallback — works with any binding names
            return {name: buf.float() for name, buf in outputs.items()}

    def __del__(self):
        """Clean up TensorRT resources."""
        try:
            del self.context
            del self.engine
            del self.runtime
        except Exception:
            pass
