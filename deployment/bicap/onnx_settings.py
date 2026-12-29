"""Shared ONNX Runtime session configuration used for export checks and inference."""

ONNX_OPTIMIZATION = "extended"


def session_options(threads: int, optimization: str = ONNX_OPTIMIZATION):
    import onnxruntime as ort

    levels = {
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    if threads < 1 or optimization not in levels:
        raise ValueError("Invalid ONNX Runtime thread count or optimization level")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = levels[optimization]
    return options
