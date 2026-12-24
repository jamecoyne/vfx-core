//! Lists the effect crates this crate depends on, for the catalog (`src/catalog.rs`), and names the
//! platforms whose input stays on the GPU.

use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("run by Cargo"));
    println!("cargo:rerun-if-changed=Cargo.toml");
    // `gpu_input`: the platforms whose video files and other apps' frames stay on the GPU.
    println!("cargo:rustc-check-cfg=cfg(gpu_input)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").expect("run by Cargo");
    if matches!(os.as_str(), "windows" | "macos") {
        println!("cargo:rustc-cfg=gpu_input");
    }
    let effects = vfx_build::effect_dependencies(&dir).unwrap_or_else(|e| panic!("{e}"));
    let entries: String = effects
        .iter()
        .map(|(name, _)| format!("        Entry::plugin(&{name}::VFX_PLUGIN),\n"))
        .collect();
    let code = format!("fn effect_crates() -> Vec<Entry> {{\n    vec![\n{entries}    ]\n}}\n");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("run by Cargo"));
    std::fs::write(out.join("effect_crates.rs"), code).expect("write effect_crates.rs");
}
