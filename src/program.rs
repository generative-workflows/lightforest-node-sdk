use std::fs::File;
use std::path::{Path, PathBuf};

use cap_std::{ambient_authority, fs::Dir};
use mlua::{Error, Lua, Result, chunk::ChunkMode};

use crate::{resolver, tensor::ExecutionContext};

#[derive(Default)]
pub struct ProgramContextBuilder {
    root: Option<PathBuf>,
}

impl ProgramContextBuilder {
    pub fn root(mut self, root: impl Into<PathBuf>) -> Self {
        self.root = Some(root.into());
        self
    }

    pub fn build(self) -> Result<ProgramContext> {
        let root = self
            .root
            .map(|path| Dir::open_ambient_dir(path, ambient_authority()))
            .transpose()?;
        Ok(ProgramContext { root })
    }
}

pub struct ProgramContext {
    root: Option<Dir>,
}

impl ProgramContext {
    pub fn builder() -> ProgramContextBuilder {
        ProgramContextBuilder::default()
    }
}

pub fn open(lua: &Lua, path: impl AsRef<Path>) -> Result<File> {
    let context = lua
        .app_data_ref::<ProgramContext>()
        .ok_or_else(|| Error::runtime("missing program context"))?;
    let dir = context
        .root
        .as_ref()
        .ok_or_else(|| Error::runtime("filesystem access disabled"))?;
    Ok(dir.open(path)?.into_std())
}

pub struct Program {
    lua: Lua,
}

impl Program {
    pub fn new(context: ProgramContext) -> Result<Self> {
        let lua = Lua::new();
        lua.set_app_data(context);
        lua.set_app_data(ExecutionContext::default());
        resolver::install(&lua)?;
        lua.sandbox(true)?;
        Ok(Self { lua })
    }

    pub fn execute(&self, source: &str) -> Result<()> {
        self.lua.load(source).set_mode(ChunkMode::Text).exec()
    }
}
