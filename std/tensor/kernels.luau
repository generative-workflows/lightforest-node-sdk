local tensor = require("@std/tensor/dispatch")

export type NVFP4Parts = {
    data: Tensor,
    blockScale: Tensor,
    globalScale: Tensor,
    inputScale: Tensor?,
}

type NVFP4 = {
    validate: (tensor.Shape, NVFP4Parts) -> (),
    dequantize: (NVFP4Parts, tensor.Shape, tensor.DType) -> Tensor,
    linear: ((Tensor, NVFP4Parts, tensor.Shape, Tensor?, tensor.DType) -> Tensor)?,
}

type Native = {
    nvfp4: NVFP4,
}

local native: Native = ...
return native
