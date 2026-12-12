use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    for path in ["native", "src/tensor/aten.rs", "std"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let torch = env::var_os("LIBTORCH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".libtorch/libtorch"));
    let lib = torch
        .join("lib")
        .canonicalize()
        .expect("Run ./setup-libtorch.sh or set LIBTORCH to a LibTorch installation");
    cxx_build::bridge("src/tensor/aten.rs")
        .file("native/aten.cpp")
        .include(torch.join("include"))
        .std("c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .compile("lightforest-aten");
    println!("cargo:rustc-link-search=native={}", lib.display());
    for name in ["torch", "torch_cpu", "c10"] {
        println!("cargo:rustc-link-lib={name}");
    }
    let relative = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => "$ORIGIN/../lib",
        Ok("macos") => "@loader_path/../lib",
        _ => return,
    };
    println!("cargo:rustc-link-arg=-Wl,-rpath,{relative}");
    if env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
}
