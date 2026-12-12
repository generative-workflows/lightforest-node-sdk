use anyhow::{Result, ensure};
use cxx::UniquePtr;

pub use ffi::{Binary, DType, Init};

// SAFETY: Native functions accept borrowed slices only for the duration of
// each call and return owned tensors. C++ exceptions cross as Results.
#[cxx::bridge(namespace = "lightforest")]
mod ffi {
    enum DType {
        F32,
        F16,
        BF16,
        F64,
        I64,
        I32,
        I8,
        U8,
        F8E4M3,
    }
    enum Init {
        Empty,
        Zeros,
        Randn,
    }
    enum Binary {
        Add,
        Sub,
        Mul,
        Div,
        Matmul,
    }
    unsafe extern "C++" {
        include!("lightforest-runtime/native/aten.h");
        type Handle;
        fn create(init: Init, shape: &[i64], dtype: DType) -> Result<UniquePtr<Handle>>;
        fn from_values(values: &[f64], dtype: DType) -> Result<UniquePtr<Handle>>;
        fn load_bytes(
            bytes: &[u8],
            shape: &[i64],
            stored: DType,
            target: DType,
        ) -> Result<UniquePtr<Handle>>;
        fn sizes(t: &Handle) -> Result<Vec<i64>>;
        fn strides(t: &Handle) -> Result<Vec<i64>>;
        fn offset(t: &Handle) -> Result<i64>;
        fn aliases(x: &Handle, y: &Handle) -> Result<bool>;
        fn view(
            x: &Handle,
            shape: &[i64],
            strides: &[i64],
            offset: i64,
        ) -> Result<UniquePtr<Handle>>;
        fn cast(t: &Handle, dtype: DType) -> Result<UniquePtr<Handle>>;
        fn binary(op: Binary, x: &Handle, y: &Handle) -> Result<UniquePtr<Handle>>;
        fn linear(x: &Handle, w: &Handle) -> Result<UniquePtr<Handle>>;
        fn linear_bias(x: &Handle, w: &Handle, bias: &Handle) -> Result<UniquePtr<Handle>>;
        fn rms_norm(x: &Handle, w: &Handle, eps: f64) -> Result<UniquePtr<Handle>>;
        fn gelu(x: &Handle) -> Result<UniquePtr<Handle>>;
        fn attention(q: &Handle, k: &Handle, v: &Handle) -> Result<UniquePtr<Handle>>;
        fn reshape(x: &Handle, shape: &[i64]) -> Result<UniquePtr<Handle>>;
        fn transpose(x: &Handle, a: i64, b: i64) -> Result<UniquePtr<Handle>>;
        fn slice(
            x: &Handle,
            dim: i64,
            first: i64,
            last: i64,
            step: i64,
        ) -> Result<UniquePtr<Handle>>;
        fn select(x: &Handle, dim: i64, index: i64) -> Result<UniquePtr<Handle>>;
        fn gather(x: &Handle, dim: i64, indices: &Handle) -> Result<UniquePtr<Handle>>;
        fn contiguous(x: &Handle) -> Result<UniquePtr<Handle>>;
        fn duplicate(x: &Handle) -> Result<UniquePtr<Handle>>;
        fn retain(t: &Handle) -> Result<UniquePtr<Handle>>;
        fn unpack_nvfp4(
            data: &Handle,
            block: &Handle,
            global: &Handle,
            first: i64,
            output: Pin<&mut Handle>,
        ) -> Result<()>;
        fn copy_columns(output: Pin<&mut Handle>, first: i64, tile: &Handle) -> Result<()>;
        #[allow(dead_code)]
        fn values(x: &Handle) -> Result<Vec<f64>>;
    }
}

/// Owns one ATen tensor handle. ATen tracks shared data and autograd history.
pub struct AtenTensor(UniquePtr<ffi::Handle>);

impl AtenTensor {
    fn new(value: UniquePtr<ffi::Handle>) -> Result<Self> {
        ensure!(!value.is_null(), "ATen returned a null tensor");
        Ok(Self(value))
    }
    pub fn create(init: Init, shape: &[i64], dtype: DType) -> Result<Self> {
        Self::new(ffi::create(init, shape, dtype)?)
    }
    pub fn from_values(values: &[f64], dtype: DType) -> Result<Self> {
        Self::new(ffi::from_values(values, dtype)?)
    }
    pub fn load_bytes(bytes: &[u8], shape: &[i64], stored: DType, target: DType) -> Result<Self> {
        Self::new(ffi::load_bytes(bytes, shape, stored, target)?)
    }
    pub fn sizes(&self) -> Result<Vec<i64>> {
        Ok(ffi::sizes(&self.0)?)
    }
    pub fn strides(&self) -> Result<Vec<i64>> {
        Ok(ffi::strides(&self.0)?)
    }
    pub fn offset(&self) -> Result<i64> {
        Ok(ffi::offset(&self.0)?)
    }
    pub fn aliases(&self, y: &Self) -> Result<bool> {
        Ok(ffi::aliases(&self.0, &y.0)?)
    }
    pub fn view(&self, shape: &[i64], strides: &[i64], offset: i64) -> Result<Self> {
        Self::new(ffi::view(&self.0, shape, strides, offset)?)
    }
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        Self::new(ffi::cast(&self.0, dtype)?)
    }
    pub fn binary(&self, op: Binary, y: &Self) -> Result<Self> {
        Self::new(ffi::binary(op, &self.0, &y.0)?)
    }
    pub fn linear(&self, w: &Self) -> Result<Self> {
        Self::new(ffi::linear(&self.0, &w.0)?)
    }
    pub fn linear_bias(&self, w: &Self, bias: &Self) -> Result<Self> {
        Self::new(ffi::linear_bias(&self.0, &w.0, &bias.0)?)
    }
    pub fn rms_norm(&self, w: &Self, eps: f64) -> Result<Self> {
        Self::new(ffi::rms_norm(&self.0, &w.0, eps)?)
    }
    pub fn gelu(&self) -> Result<Self> {
        Self::new(ffi::gelu(&self.0)?)
    }
    pub fn attention(&self, k: &Self, v: &Self) -> Result<Self> {
        Self::new(ffi::attention(&self.0, &k.0, &v.0)?)
    }
    pub fn reshape(&self, shape: &[i64]) -> Result<Self> {
        Self::new(ffi::reshape(&self.0, shape)?)
    }
    pub fn transpose(&self, a: i64, b: i64) -> Result<Self> {
        Self::new(ffi::transpose(&self.0, a, b)?)
    }
    pub fn slice(&self, dim: i64, first: i64, last: i64, step: i64) -> Result<Self> {
        Self::new(ffi::slice(&self.0, dim, first, last, step)?)
    }
    pub fn select(&self, dim: i64, index: i64) -> Result<Self> {
        Self::new(ffi::select(&self.0, dim, index)?)
    }
    pub fn gather(&self, dim: i64, indices: &Self) -> Result<Self> {
        Self::new(ffi::gather(&self.0, dim, &indices.0)?)
    }
    pub fn contiguous(&self) -> Result<Self> {
        Self::new(ffi::contiguous(&self.0)?)
    }
    pub fn duplicate(&self) -> Result<Self> {
        Self::new(ffi::duplicate(&self.0)?)
    }
    pub fn retain(&self) -> Result<Self> {
        Self::new(ffi::retain(&self.0)?)
    }
    pub fn unpack_nvfp4(
        &mut self,
        data: &Self,
        block: &Self,
        global: &Self,
        first: i64,
    ) -> Result<()> {
        Ok(ffi::unpack_nvfp4(
            &data.0,
            &block.0,
            &global.0,
            first,
            self.0.pin_mut(),
        )?)
    }
    pub fn copy_columns(&mut self, first: i64, tile: &Self) -> Result<()> {
        Ok(ffi::copy_columns(self.0.pin_mut(), first, &tile.0)?)
    }
    #[cfg(test)]
    pub fn values(&self) -> Result<Vec<f64>> {
        Ok(ffi::values(&self.0)?)
    }
}
