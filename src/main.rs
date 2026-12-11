use mlua::Lua;
use std::error::Error;
use tch::Tensor;

fn main() -> Result<(), Box<dyn Error>> {
    let lua = Lua::new();
    let sum = Tensor::f_from_slice(&[1_i64, 2, 3])?.f_sum(None)?;
    lua.globals().set("sum", sum.f_int64_value(&[])?)?;
    lua.load("print(`Hello, world! 1 + 2 + 3 = {sum}`)")
        .exec()?;
    Ok(())
}
