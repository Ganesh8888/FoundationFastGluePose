#!/usr/bin/env python3
"""
Build TensorRT engines from the official NVIDIA TAO FoundationPose ONNX models.

The ONNX models are downloaded from NGC and placed in:
    weights/tensorrt/refiner_net.onnx   (from nvidia/tao/foundationpose)
    weights/tensorrt/score_net.onnx     (from nvidia/tao/foundationpose)

These TAO models use native NCHW layout (same as PyTorch) with named
outputs: "trans", "rot", "score_logit" — no transpose needed at runtime.

Usage:
    python convert_to_tensorrt.py                    # FP32 (safe, works everywhere)
    python convert_to_tensorrt.py --fp16             # FP16 (faster on Volta+/Ampere)
    python convert_to_tensorrt.py --max_batch 2      # limit batch for low VRAM

Alternatively, use trtexec directly (recommended on Jetson):
    trtexec --onnx=weights/tensorrt/refiner_net.onnx \\
            --saveEngine=weights/tensorrt/refine_trt_engine.plan \\
            --minShapes=inputA:1x6x160x160,inputB:1x6x160x160 \\
            --optShapes=inputA:2x6x160x160,inputB:2x6x160x160 \\
            --maxShapes=inputA:4x6x160x160,inputB:4x6x160x160

Creates:
    weights/tensorrt/refine_trt_engine.plan
    weights/tensorrt/score_trt_engine.plan
"""

import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

code_dir = os.path.dirname(os.path.realpath(__file__))


def build_trt_engine(onnx_path, engine_path, fp16=False, max_batch=4):
    """Build a TensorRT engine from an ONNX model."""
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.INFO)

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # Parse ONNX
    logger.info(f"Parsing ONNX: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"  Parse error: {parser.get_error(i)}")
            raise RuntimeError("Failed to parse ONNX model")

    logger.info(f"  {network.num_inputs} inputs, {network.num_outputs} outputs")

    # Print input/output info
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        logger.info(f"  Input: {inp.name} shape={inp.shape} dtype={inp.dtype}")
    for i in range(network.num_outputs):
        out = network.get_output(i)
        logger.info(f"  Output: {out.name} shape={out.shape} dtype={out.dtype}")

    # Builder config — keep workspace small to avoid OOM
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * (1 << 20))  # 512 MiB

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("  FP16 enabled")
    elif fp16:
        logger.warning("  FP16 requested but not natively fast on this GPU — building FP32")
        # Still set the flag; TRT will use FP16 where beneficial
        config.set_flag(trt.BuilderFlag.FP16)

    # Optimization profiles for dynamic batch
    # TAO ONNX uses NCHW: (batch_size, 6, 160, 160) — native PyTorch layout
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        name = inp.name
        shape = inp.shape  # (-1, 6, 160, 160) for NCHW

        min_shape = (1,) + tuple(shape[1:])
        opt_shape = (2,) + tuple(shape[1:])  # typical: 2 objects
        max_shape = (max_batch,) + tuple(shape[1:])

        profile.set_shape(name, min_shape, opt_shape, max_shape)
        logger.info(f"  {name}: min={min_shape}, opt={opt_shape}, max={max_shape}")

    config.add_optimization_profile(profile)

    # Build engine
    logger.info("Building TensorRT engine (this may take several minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT engine")

    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    size_mb = os.path.getsize(engine_path) / 1e6
    logger.info(f"Engine saved to {engine_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Build TRT engines from NVIDIA FoundationPose ONNX models"
    )
    parser.add_argument(
        "--fp16", action="store_true", default=False,
        help="Enable FP16 (recommended on Volta+ / Ampere GPUs with Tensor Cores)"
    )
    parser.add_argument(
        "--max_batch", type=int, default=4,
        help="Max batch size for dynamic shapes (default: 4)"
    )
    parser.add_argument(
        "--trt_dir", type=str,
        default=os.path.join(code_dir, "weights", "tensorrt"),
        help="Directory containing ONNX files and where engines will be saved"
    )
    args = parser.parse_args()

    # --- Check ONNX files exist ---
    refine_onnx = os.path.join(args.trt_dir, "refiner_net.onnx")
    score_onnx = os.path.join(args.trt_dir, "score_net.onnx")

    if not os.path.isfile(refine_onnx):
        logger.error(f"refiner_net.onnx not found at {refine_onnx}")
        logger.error("Download from NGC (TAO FoundationPose):")
        logger.error("  wget 'https://api.ngc.nvidia.com/v2/models/nvidia/tao/foundationpose/versions/deployable_v1.0/files/refiner_net.onnx' -O weights/tensorrt/refiner_net.onnx")
        logger.error("  wget 'https://api.ngc.nvidia.com/v2/models/nvidia/tao/foundationpose/versions/deployable_v1.0/files/score_net.onnx' -O weights/tensorrt/score_net.onnx")
        sys.exit(1)

    # --- Refiner ---
    logger.info("=" * 60)
    logger.info("REFINE MODEL")
    logger.info("=" * 60)
    refine_engine = os.path.join(args.trt_dir, "refine_trt_engine.plan")
    build_trt_engine(refine_onnx, refine_engine, fp16=args.fp16, max_batch=args.max_batch)

    # --- Scorer (optional) ---
    if os.path.isfile(score_onnx):
        logger.info("=" * 60)
        logger.info("SCORE MODEL")
        logger.info("=" * 60)
        score_engine = os.path.join(args.trt_dir, "score_trt_engine.plan")
        try:
            build_trt_engine(score_onnx, score_engine, fp16=args.fp16, max_batch=args.max_batch)
        except Exception as e:
            logger.warning(f"Score model conversion failed (non-critical): {e}")
    else:
        logger.info(f"score_net.onnx not found, skipping scorer conversion")

    logger.info("=" * 60)
    logger.info(f"Done! Engine files are in: {args.trt_dir}")
    logger.info("These engines are platform-specific — rebuild on each target device.")


if __name__ == "__main__":
    main()
