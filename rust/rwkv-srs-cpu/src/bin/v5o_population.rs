//! Local-only raw full-user replay; no Torch dependency in the Rust runtime.
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    anyhow::ensure!(
        args.len() == 5
            || (args.len() == 7 && args[5] == "--diagnostic-reference-state"),
        "usage: v5o-population MODEL REQUEST MODE THREADS NEW_OUTPUT_JSON [--diagnostic-reference-state PREFIX]"
    );
    let output = PathBuf::from(&args[4]);
    anyhow::ensure!(!output.exists(), "population output must be new");
    let parent = std::path::absolute(&output)?
        .parent()
        .ok_or_else(|| anyhow::anyhow!("invalid output path"))?
        .canonicalize()?;
    for input in [&args[0], &args[1]] {
        let canonical = PathBuf::from(input).canonicalize()?;
        for ancestor in canonical.ancestors().skip(1) {
            if ancestor.join("manifests/LOCAL_HARDLINKS.json").is_file() {
                anyhow::ensure!(
                    !parent.starts_with(ancestor),
                    "output must be outside the sealed bundle"
                );
            }
        }
    }
    let reference_state = args.get(6).map(PathBuf::from);
    let report = _native::v5o::replay_population_user_with_reference_state(
        &PathBuf::from(&args[0]),
        &PathBuf::from(&args[1]),
        args[2]
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("mode is not UTF-8"))?,
        args[3]
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("thread count is not UTF-8"))?
            .parse()?,
        reference_state.as_deref(),
    )?;
    use std::io::Write;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?
        .write_all((serde_json::to_string(&report)? + "\n").as_bytes())?;
    Ok(())
}
