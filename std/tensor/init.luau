local indexing = require("@std/tensor/indexing")
local dispatch = require("@std/tensor/dispatch")

export type Tensor = dispatch.NativeTensor
export type TensorLike = dispatch.TensorLike
export type DType = dispatch.DType
export type Shape = dispatch.Shape
export type Device = dispatch.Device
export type Selector = TensorSelector
export type Span = TensorSpan
export type Protocol<T> = {
    dequantize: (T) -> Tensor,
    bind: ((T, DType) -> T)?,
    storages: ((T) -> {Tensor})?,
}

type Factory = (Shape, DType, Device) -> Tensor

type Native = {
    -- Construction
    empty: Factory,
    zeros: Factory,
    randn: Factory,
    fromTable: ({number}, DType, Device) -> Tensor,

    -- Storage
    bind: (Tensor, DType) -> Tensor,
    prefetch: ({Tensor}) -> (),

    -- Operations
    cast: (Tensor, DType) -> Tensor,
    gelu: (Tensor) -> Tensor,
    matmul: (Tensor, Tensor) -> Tensor,
    rmsNorm: (Tensor, Tensor, number) -> Tensor,
    linear: (Tensor, Tensor, Tensor?) -> Tensor,
    attention: (Tensor, Tensor, Tensor, {}?) -> Tensor,
}

local native: Native = ...

local attention = dispatch.ternary("attention", function(q: Tensor, k: Tensor, v: Tensor?, options: {}?)
    return native.attention(q, k, assert(v), options)
end)

local tensor = {
    NotImplemented = dispatch.NotImplemented,
    empty = native.empty,
    zeros = native.zeros,
    randn = native.randn,
    fromTable = native.fromTable,
    cast = dispatch.unary("cast", native.cast),
    gelu = dispatch.unary("gelu", native.gelu),
    matmul = dispatch.binary("matmul", native.matmul),
    rmsNorm = dispatch.binary("rmsNorm", native.rmsNorm),
    linear = dispatch.ternary("linear", native.linear),
    attention = function(q: TensorLike, k: TensorLike, v: TensorLike, options: {}?)
        return attention(q, k, v, options)
    end,
    all = "all" :: "all",
    ellipsis = "ellipsis" :: "ellipsis",
    span = indexing.span,
    index = dispatch.index,
    indexSelect = dispatch.indexSelect,
    add = dispatch.binary("add", function(a: Tensor, b: Tensor) return a + b end),
    sub = dispatch.binary("sub", function(a: Tensor, b: Tensor) return a - b end),
    mul = dispatch.binary("mul", function(a: Tensor, b: Tensor) return a * b end),
    div = dispatch.binary("div", function(a: Tensor, b: Tensor) return a / b end),
    reshape = dispatch.unary("reshape", function(x: Tensor, shape: Shape) return x:reshape(shape) end),
    transpose = dispatch.unary("transpose", function(x: Tensor, a: number, b: number) return x:transpose(a, b) end),
    slice = dispatch.unary("slice", function(x: Tensor, dim: number, a: number, b: number, step: number?)
        return x:slice(dim, a, b, step)
    end),
    select = dispatch.unary("select", function(x: Tensor, dim: number, i: number) return x:select(dim, i) end),
    clone = dispatch.unary("clone", function(x: Tensor) return x:clone() end),
    contiguous = dispatch.unary("contiguous", function(x: Tensor) return x:contiguous() end),
}

-- Custom representations can opt into the same bracket and method syntax.
function tensor.__index(x: TensorLike, key: any): any
    if type(key) == "string" then
        return (tensor :: any)[key]
    elseif type(key) == "number" then
        return tensor.index(x, key)
    end
    assert(type(key) == "table", "expected a position or selector list")
    local limit = #x.shape + 1
    local count = 0
    for i in next, key do
        count += 1
        assert(type(i) == "number" and i % 1 == 0 and i > 0 and i <= limit,
            "invalid selector list")
    end
    assert(count == #key, "expected a contiguous selector list")
    return tensor.index(x, table.unpack(key))
end

function tensor.bind(t: TensorLike, dtype: DType): TensorLike
    local ops = dispatch.protocol(t)
    if not ops then
        return native.bind(t :: Tensor, dtype)
    end
    if ops.bind then
        return ops.bind(t, dtype)
    end
    local bound = table.clone(t :: any)
    bound.dtype = dtype
    return bound
end

function tensor.prefetch(tensors: {TensorLike})
    local handles: {Tensor} = {}
    for _, t in tensors do
        local ops = dispatch.protocol(t)
        if not ops then
            table.insert(handles, t :: Tensor)
        elseif ops.storages then
            for _, handle in ops.storages(t) do
                table.insert(handles, handle)
            end
        end
    end
    native.prefetch(handles)
end

return tensor
