//! Embed a Luau VM with the Lightforest inference standard library.
//!
//! Each program owns its context and module cache. File access is opt-in.
//!
//! ```no_run
//! use lightforest_runtime::{Program, ProgramContext};
//!
//! let context = ProgramContext::builder().build()?;
//! let program = Program::new(context)?;
//! program.execute("local tensor = require('@std/tensor')")?;
//! # Ok::<(), mlua::Error>(())
//! ```

mod bindings;
mod program;
mod resolver;
mod safetensors;
mod tensor;

pub use program::{Program, ProgramContext, ProgramContextBuilder};
