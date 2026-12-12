use mlua::{
    AnyUserData, Error, Function, Lua, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods, UserDataRef, Value,
};

use super::execution;
use crate::tensor::{Binary, DType, Device, Init, Tensor};

type T = UserDataRef<Tensor>;

// Native userdata can come from safetensors before @std/tensor is imported.
// Use the program's module cache for mixed operands in either order.
fn operation(lua: &Lua, name: &str) -> Result<Function> {
    let require: Function = lua.named_registry_value("lightforest/require")?;
    require.call::<Table>("@std/tensor")?.get(name)
}

impl UserData for Tensor {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Tensor");
        fields.add_field_method_get("shape", |_, t| Ok(t.shape().to_vec()));
        fields.add_field_method_get("strides", |_, t| Ok(t.strides().to_vec()));
        fields.add_field_method_get("dtype", |_, t| Ok(t.dtype().name()));
        fields.add_field_method_get("device", |_, t| Ok(t.device().name()));
    }

    fn add_methods<M: UserDataMethods<Self>>(m: &mut M) {
        // mlua resolves registered fields and methods before this fallback.
        m.add_meta_function(
            MetaMethod::Index,
            |lua, (source, key): (AnyUserData, Value)| {
                if key.is_string() {
                    return Ok(Value::Nil);
                }
                operation(lua, "__index")?.call::<Value>((source, key))
            },
        );
        m.add_method("reshape", |lua, t, shape: Vec<i64>| {
            t.reshape(&*execution(lua)?, &shape)
                .map_err(Error::external)
        });
        m.add_method("transpose", |lua, t, (a, b)| {
            t.transpose(&*execution(lua)?, a, b)
                .map_err(Error::external)
        });
        m.add_method(
            "slice",
            |lua, t, (d, a, b, step): (i64, i64, i64, Option<i64>)| {
                t.slice(&*execution(lua)?, d, a, b, step.unwrap_or(1))
                    .map_err(Error::external)
            },
        );
        m.add_method("select", |lua, t, (d, i)| {
            t.select(&*execution(lua)?, d, i).map_err(Error::external)
        });
        m.add_function(
            "indexSelect",
            |lua, (source, dim, indices): (AnyUserData, i64, Value)| {
                if indices.is_table() {
                    return operation(lua, "indexSelect")?.call::<Value>((source, dim, indices));
                }
                let tensor = source.borrow::<Tensor>()?;
                let indices: T = lua.unpack(indices)?;
                let result = tensor
                    .index_select(&*execution(lua)?, dim, &indices)
                    .map_err(Error::external)?;
                Ok(Value::UserData(lua.create_userdata(result)?))
            },
        );
        m.add_method("clone", |lua, t, ()| {
            t.duplicate(&*execution(lua)?).map_err(Error::external)
        });
        m.add_method("contiguous", |lua, t, ()| {
            t.contiguous(&*execution(lua)?).map_err(Error::external)
        });
        for (method, name, op) in [
            (MetaMethod::Add, "add", Binary::Add),
            (MetaMethod::Sub, "sub", Binary::Sub),
            (MetaMethod::Mul, "mul", Binary::Mul),
            (MetaMethod::Div, "div", Binary::Div),
        ] {
            m.add_meta_function(method, move |lua, (a, b): (Value, Value)| {
                // Luau may pick the native metamethod for either operand.
                if a.is_table() || b.is_table() {
                    return operation(lua, name)?.call::<Value>((a, b));
                }
                let a: T = lua.unpack(a)?;
                let b: T = lua.unpack(b)?;
                let result = a
                    .binary(&*execution(lua)?, op, &b)
                    .map_err(Error::external)?;
                Ok(Value::UserData(lua.create_userdata(result)?))
            });
        }
    }
}

fn dtype(name: String) -> Result<DType> {
    DType::parse(&name).map_err(Error::external)
}
fn device(name: String) -> Result<Device> {
    Device::parse(&name).map_err(Error::external)
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    for (name, init) in [
        ("empty", Init::Empty),
        ("zeros", Init::Zeros),
        ("randn", Init::Randn),
    ] {
        native.set(
            name,
            lua.create_function(move |_, (shape, d, dev): (Vec<i64>, String, String)| {
                Tensor::create(init, &shape, dtype(d)?, device(dev)?).map_err(Error::external)
            })?,
        )?;
    }
    native.set(
        "fromTable",
        lua.create_function(|_, (values, d, dev): (Vec<f64>, String, String)| {
            Tensor::from_values(&values, dtype(d)?, device(dev)?).map_err(Error::external)
        })?,
    )?;
    native.set(
        "cast",
        lua.create_function(|lua, (t, d): (T, String)| {
            t.cast(&*execution(lua)?, dtype(d)?)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "bind",
        lua.create_function(|lua, (source, d): (AnyUserData, String)| {
            let target = dtype(d)?;
            let tensor = source.borrow::<Tensor>()?;
            if tensor.dtype() == target {
                // Preserve the exact handle, including any deferred residency.
                return Ok(source.clone());
            }
            lua.create_userdata(tensor.rebind(target).map_err(Error::external)?)
        })?,
    )?;
    native.set(
        "prefetch",
        lua.create_function(|lua, handles: Vec<T>| {
            let ctx = execution(lua)?;
            for handle in handles {
                ctx.prefetch(&handle);
            }
            Ok(())
        })?,
    )?;
    native.set(
        "linear",
        lua.create_function(|lua, (x, w, b): (T, T, Option<T>)| {
            x.linear(&*execution(lua)?, &w, b.as_deref())
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "matmul",
        lua.create_function(|lua, (x, y): (T, T)| {
            x.binary(&*execution(lua)?, Binary::Matmul, &y)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "gelu",
        lua.create_function(|lua, x: T| x.gelu(&*execution(lua)?).map_err(Error::external))?,
    )?;
    native.set(
        "rmsNorm",
        lua.create_function(|lua, (x, w, eps): (T, T, f64)| {
            x.rms_norm(&*execution(lua)?, &w, eps)
                .map_err(Error::external)
        })?,
    )?;
    native.set(
        "attention",
        lua.create_function(|lua, (q, k, v, options): (T, T, T, Option<Table>)| {
            if options.is_some_and(|o| !o.is_empty()) {
                return Err(Error::runtime("unsupported attention options"));
            }
            q.attention(&*execution(lua)?, &k, &v)
                .map_err(Error::external)
        })?,
    )?;
    Ok(native)
}
