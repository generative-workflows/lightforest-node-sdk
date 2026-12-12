use std::{env, fs, path::Path};

use anyhow::{Context, Result};
use lightforest_runtime::{Program, ProgramContext};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let Some(script) = args.next() else {
        let program = Program::new(ProgramContext::builder().build()?)?;
        program.execute(include_str!("hello.luau"))?;
        return Ok(());
    };
    let path = Path::new(&script).canonicalize()?;
    let root = path.parent().context("expected a Luau script")?;
    let context = ProgramContext::builder().root(root).build()?;
    Program::new(context)?.execute(&fs::read_to_string(path)?)?;
    Ok(())
}
