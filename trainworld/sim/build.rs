//! T-4199: a hash of the crate's sources and build settings, `TW_SIM_SRC_HASH`, which the market's
//! corridor file is keyed by (src/demand/intercity/corridor_file.rs): a file made by another build is
//! never read. Carriage returns are left out, so a checkout's line endings do not change it.
//!
//! T-5044: also `TW_SAVE_LEVEL`, the save level (src/track/save.rs `LEVEL`): save-levels/BASE plus one for each
//! `*.level` file there. A change that raises the level adds its own file, so two trees never edit the same line.
use std::fs;
use std::path::{Path, PathBuf};

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).expect("src") {
        let p = e.expect("src entry").path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// save-levels/BASE plus the number of `*.level` files beside it (vite.config.ts `saveLevel` counts the same way).
fn save_level(root: &Path) -> u32 {
    let dir = root.join("save-levels");
    let base: u32 = fs::read_to_string(dir.join("BASE")).expect("save-levels/BASE").trim().parse().expect("save-levels/BASE is a number");
    let files = fs::read_dir(&dir).expect("save-levels").filter_map(|e| e.ok()).filter(|e| e.path().extension().map_or(false, |x| x == "level"));
    base + files.count() as u32
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    // Build scripts run on the host, so check the target arch via CARGO_CFG_TARGET_ARCH, not cfg!(target_arch).
    // Only the demand WASM's corridor file outlives its process and needs a hash of all sources; native builds
    // take a fixed word so a track edit does not move demand's build key or rebuild native demand.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        let mut files = vec![];
        walk(&root.join("src"), &mut files);
        files.sort();
        files.extend(["build.rs", "Cargo.toml", "Cargo.lock", ".cargo/config.toml"].map(|f| root.join(f)));
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: u8| h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        for f in &files {
            let rel = f.strip_prefix(&root).unwrap_or(f).to_string_lossy().replace('\\', "/");
            rel.bytes().chain([0]).for_each(&mut eat);
            fs::read(f).unwrap_or_default().into_iter().filter(|&b| b != b'\r').chain([0]).for_each(&mut eat);
        }
        println!("cargo:rustc-env=TW_SIM_SRC_HASH={h:016x}");
        println!("cargo:rerun-if-changed=src");
    } else {
        println!("cargo:rustc-env=TW_SIM_SRC_HASH=native");
    }
    println!("cargo:rustc-env=TW_SAVE_LEVEL={}", save_level(&root));
    for f in ["save-levels", "build.rs", "Cargo.toml", "Cargo.lock", ".cargo/config.toml"] {
        println!("cargo:rerun-if-changed={f}");
    }
}
