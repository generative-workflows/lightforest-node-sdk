#include "lightforest-runtime/src/tensor/aten.rs.h"
#include <ATen/ATen.h>
#include <cstring>

namespace lightforest {
static at::ScalarType scalar(DType dtype) {
    switch (dtype) {
        case DType::F32: return at::kFloat;
        case DType::F16: return at::kHalf;
        case DType::BF16: return at::kBFloat16;
        case DType::F64: return at::kDouble;
        case DType::I64: return at::kLong;
        case DType::I32: return at::kInt;
        case DType::I8: return at::kChar;
        case DType::U8: return at::kByte;
        case DType::F8E4M3: return at::kFloat8_e4m3fn;
    }
    throw std::invalid_argument("unknown dtype");
}

static Tensor wrap(Handle value) {
    return std::make_unique<Handle>(std::move(value));
}

Tensor create(Init init, Shape shape, DType dtype) {
    at::IntArrayRef dims(shape.data(), shape.size());
    auto type = scalar(dtype);
    switch (init) {
        case Init::Empty: return wrap(at::empty(dims, type));
        case Init::Zeros: return wrap(at::zeros(dims, type));
        case Init::Randn: return wrap(at::randn(dims, type));
    }
    throw std::invalid_argument("unknown initializer");
}

Tensor from_values(rust::Slice<const double> data, DType dtype) {
    return wrap(at::tensor(at::ArrayRef<double>(data.data(), data.size()), at::kDouble).to(scalar(dtype)));
}

Tensor load_bytes(rust::Slice<const uint8_t> data, Shape shape, DType stored, DType target) {
    // ATen owns the resident buffer, including any aliases saved for backward.
    auto t = at::empty(at::IntArrayRef(shape.data(), shape.size()), scalar(stored));
    TORCH_CHECK(t.nbytes() == data.size(), "invalid tensor byte length");
    if (!data.empty()) std::memcpy(t.data_ptr(), data.data(), data.size());
    return wrap(t.to(scalar(target)));
}

template<class T>
static rust::Vec<T> copy_array(at::ArrayRef<T> input) {
    rust::Vec<T> result;
    result.reserve(input.size());
    for (auto item : input) result.push_back(item);
    return result;
}

rust::Vec<int64_t> sizes(const Handle& t) { return copy_array(t.sizes()); }
rust::Vec<int64_t> strides(const Handle& t) { return copy_array(t.strides()); }
rust::Vec<double> values(const Handle& t) {
    auto flat = t.to(at::kDouble).contiguous();
    return copy_array(at::ArrayRef<double>(flat.data_ptr<double>(), flat.numel()));
}

Tensor cast(const Handle& t, DType dtype) { return wrap(t.to(scalar(dtype))); }
Tensor binary(Binary op, const Handle& x, const Handle& y) {
    switch (op) {
        case Binary::Add: return wrap(x + y);
        case Binary::Sub: return wrap(x - y);
        case Binary::Mul: return wrap(x * y);
        case Binary::Div: return wrap(x / y);
        case Binary::Matmul: return wrap(at::matmul(x, y));
    }
    throw std::invalid_argument("unknown operation");
}

Tensor linear(const Handle& x, const Handle& w) { return wrap(at::linear(x, w)); }
Tensor linear_bias(const Handle& x, const Handle& w, const Handle& b) {
    return wrap(at::linear(x, w, b));
}
Tensor rms_norm(const Handle& x, const Handle& w, double eps) {
    return wrap(at::rms_norm(x, w.sizes(), w, eps));
}
Tensor gelu(const Handle& x) { return wrap(at::gelu(x)); }
Tensor attention(const Handle& q, const Handle& k, const Handle& v) {
    return wrap(at::scaled_dot_product_attention(q, k, v));
}

Tensor reshape(const Handle& x, Shape shape) {
    return wrap(x.reshape(at::IntArrayRef(shape.data(), shape.size())));
}
Tensor transpose(const Handle& x, int64_t a, int64_t b) { return wrap(x.transpose(a, b)); }
Tensor slice(const Handle& x, int64_t dim, int64_t first, int64_t last, int64_t step) {
    return wrap(x.slice(dim, first, last, step));
}
Tensor select(const Handle& x, int64_t dim, int64_t index) { return wrap(x.select(dim, index)); }
Tensor gather(const Handle& x, int64_t dim, const Handle& indices) {
    TORCH_CHECK(indices.dim() == 1, "expected a vector of indices");
    // Positive positions start at one. Negative positions count from the end.
    const auto size = x.size(dim);
    if (!indices.numel()) return wrap(x.index_select(dim, indices));
    const auto first = indices.min().item<int64_t>();
    const auto last = indices.max().item<int64_t>();
    TORCH_CHECK(first >= -size && last <= size && first != 0, "index out of range");
    if (first > 0) return wrap(x.index_select(dim, indices - 1));
    TORCH_CHECK(!indices.eq(0).any().item<bool>(), "index out of range");
    auto positions = indices.to(at::kLong);
    auto offsets = at::where(positions.lt(0), positions + size, positions - 1);
    return wrap(x.index_select(dim, offsets));
}
Tensor contiguous(const Handle& x) { return wrap(x.contiguous()); }
Tensor duplicate(const Handle& x) { return wrap(x.clone()); }

Tensor retain(const Handle& t) { return wrap(t); }

void copy_columns(Handle& output, int64_t first, const Handle& tile) {
    output.narrow(-1, first, tile.size(-1)).copy_(tile);
}

// Each scale tile stores 128 rows by 4 blocks in [32, 4, 4] order.
// Index the original scales so row tiles may start anywhere in the matrix.
template<class T>
static void decode_rows(const Handle& data, const Handle& block, float global,
                        int64_t first, Handle& output) {
    constexpr float table[] = {0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6};
    auto packed = data.accessor<uint8_t, 2>();
    auto scales = block.accessor<at::Float8_e4m3fn, 2>();
    auto dst = output.accessor<T, 2>();
    const auto stride = block.size(1);
    for (int64_t row = 0; row < output.size(0); ++row) {
        const auto r = first + row;
        for (int64_t col = 0; col < output.size(1); col += 16) {
            const auto b = col / 16;
            const auto offset = (r / 128 * (stride / 4) + b / 4) * 512
                              + (r % 32) * 16 + (r % 128 / 32) * 4 + b % 4;
            const float scale = global * float(scales[offset / stride][offset % stride]);
            for (int i = 0; i < 16; i += 2) {
                const auto byte = packed[r][(col + i) / 2];
                dst[row][col + i] = T(table[byte >> 4] * scale);
                dst[row][col + i + 1] = T(table[byte & 15] * scale);
            }
        }
    }
}

void unpack_nvfp4(const Handle& data, const Handle& block, const Handle& global,
                  int64_t first, Handle& output) {
    TORCH_CHECK(data.is_cpu() && block.is_cpu() && global.is_cpu() && output.is_cpu());
    TORCH_CHECK(data.dim() == 2 && output.dim() == 2 && block.dim() == 2);
    TORCH_CHECK(first >= 0 && output.size(0) <= data.size(0) - first);
    TORCH_CHECK(output.size(1) % 16 == 0 && data.size(1) == output.size(1) / 2);
    TORCH_CHECK(block.size(0) % 128 == 0 && block.size(0) >= data.size(0));
    TORCH_CHECK(block.size(1) % 4 == 0 && block.size(1) >= output.size(1) / 16);
    const auto scale = global.item<float>();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, output.scalar_type(),
                                    "unpack_nvfp4", [&] {
        decode_rows<scalar_t>(data, block, scale, first, output);
    });
}

int64_t offset(const Handle& t) { return t.storage_offset(); }
bool aliases(const Handle& x, const Handle& y) { return x.is_alias_of(y); }
Tensor view(const Handle& x, Shape shape, Shape strides, int64_t offset) {
    return wrap(x.as_strided(at::IntArrayRef(shape.data(), shape.size()),
                             at::IntArrayRef(strides.data(), strides.size()), offset));
}
}
