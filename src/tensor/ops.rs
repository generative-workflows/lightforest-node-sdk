use anyhow::{Result, ensure};

use super::{AtenTensor, Binary, DType, Device, ExecutionContext, Init, Tensor};

impl Tensor {
    pub fn create(init: Init, shape: &[i64], dtype: DType, device: Device) -> Result<Self> {
        Self::allocated(AtenTensor::create(init, shape, dtype)?, dtype, device)
    }

    pub fn from_values(values: &[f64], dtype: DType, device: Device) -> Result<Self> {
        Self::allocated(AtenTensor::from_values(values, dtype)?, dtype, device)
    }

    pub fn cast(&self, ctx: &ExecutionContext, dtype: DType) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.cast(dtype)?, dtype, self.device)
    }

    fn check_dtype(&self, other: &Self) -> Result<()> {
        ensure!(self.dtype == other.dtype, "incompatible dtypes");
        Ok(())
    }

    pub fn binary(&self, ctx: &ExecutionContext, op: Binary, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        let value = ctx.acquire(self)?.binary(op, &*ctx.acquire(other)?)?;
        let dtype = if op == Binary::Div
            && matches!(self.dtype, DType::I64 | DType::I32 | DType::I8 | DType::U8)
        {
            DType::F32
        } else {
            self.dtype
        };
        Self::allocated(value, dtype, self.device)
    }

    pub fn linear(
        &self,
        ctx: &ExecutionContext,
        weight: &Self,
        bias: Option<&Self>,
    ) -> Result<Self> {
        self.check_dtype(weight)?;
        ensure!(
            weight.shape.len() == 2 && self.shape.last() == weight.shape.get(1),
            "invalid linear dimensions"
        );
        if let Some(b) = bias {
            self.check_dtype(b)?;
            ensure!(b.shape == [weight.shape[0]], "invalid bias dimensions");
        }
        let x = ctx.acquire(self)?;
        let w = ctx.acquire(weight)?;
        let value = if let Some(b) = bias {
            x.linear_bias(&w, &*ctx.acquire(b)?)?
        } else {
            x.linear(&w)?
        };
        Self::allocated(value, self.dtype, self.device)
    }

    pub fn rms_norm(&self, ctx: &ExecutionContext, weight: &Self, eps: f64) -> Result<Self> {
        self.check_dtype(weight)?;
        ensure!(
            eps.is_finite()
                && eps >= 0.0
                && weight.shape.len() == 1
                && self.shape.last() == weight.shape.first(),
            "invalid rmsNorm arguments"
        );
        Self::allocated(
            ctx.acquire(self)?.rms_norm(&*ctx.acquire(weight)?, eps)?,
            self.dtype,
            self.device,
        )
    }

    pub fn gelu(&self, ctx: &ExecutionContext) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.gelu()?, self.dtype, self.device)
    }

    pub fn attention(&self, ctx: &ExecutionContext, k: &Self, v: &Self) -> Result<Self> {
        self.check_dtype(k)?;
        self.check_dtype(v)?;
        Self::allocated(
            ctx.acquire(self)?
                .attention(&*ctx.acquire(k)?, &*ctx.acquire(v)?)?,
            self.dtype,
            self.device,
        )
    }

    fn dimension(&self, dim: i64) -> Result<i64> {
        ensure!(
            dim >= 1 && dim <= self.shape.len() as i64,
            "dimension out of range"
        );
        Ok(dim - 1)
    }

    pub fn reshape(&self, ctx: &ExecutionContext, shape: &[i64]) -> Result<Self> {
        self.view(ctx.acquire(self)?.reshape(shape)?)
    }

    pub fn transpose(&self, ctx: &ExecutionContext, a: i64, b: i64) -> Result<Self> {
        let (a, b) = (self.dimension(a)?, self.dimension(b)?);
        self.view(ctx.acquire(self)?.transpose(a, b)?)
    }

    pub fn slice(
        &self,
        ctx: &ExecutionContext,
        dim: i64,
        first: i64,
        last: i64,
        step: i64,
    ) -> Result<Self> {
        let d = self.dimension(dim)?;
        ensure!(
            step > 0 && first >= 1 && first <= last && last <= self.shape[d as usize],
            "invalid slice"
        );
        self.view(ctx.acquire(self)?.slice(d, first - 1, last, step)?)
    }

    pub fn select(&self, ctx: &ExecutionContext, dim: i64, index: i64) -> Result<Self> {
        let d = self.dimension(dim)?;
        ensure!(
            index >= 1 && index <= self.shape[d as usize],
            "index out of range"
        );
        self.view(ctx.acquire(self)?.select(d, index - 1)?)
    }

    pub fn index_select(&self, ctx: &ExecutionContext, dim: i64, indices: &Self) -> Result<Self> {
        let d = self.dimension(dim)?;
        ensure!(
            matches!(indices.dtype, DType::I64 | DType::I32),
            "expected integer indices"
        );
        Self::allocated(
            ctx.acquire(self)?.gather(d, &*ctx.acquire(indices)?)?,
            self.dtype,
            self.device,
        )
    }

    pub fn duplicate(&self, ctx: &ExecutionContext) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.duplicate()?, self.dtype, self.device)
    }

    pub fn contiguous(&self, ctx: &ExecutionContext) -> Result<Self> {
        self.view(ctx.acquire(self)?.contiguous()?)
    }
}
