//! Local encoded V5o Oracle qualification; ordinary wheels omit this CLI.

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or_else(|| {
        anyhow::anyhow!(
            "usage: v5o-qualify [--gpu-only] BUNDLE_DIRECTORY [NEW_REPORT_JSON [CATALOG_JSON]]"
        )
    })?;
    let gpu_only = first == "--gpu-only";
    let bundle = PathBuf::from(if gpu_only {
        args.next()
            .ok_or_else(|| anyhow::anyhow!("GPU qualification requires a bundle directory"))?
    } else {
        first
    });
    let output = args.next().map(PathBuf::from);
    let catalogs = args.next().map(PathBuf::from);
    if args.next().is_some() {
        anyhow::bail!("too many arguments");
    }
    if output.as_ref().is_some_and(|path| path.exists()) {
        anyhow::bail!("output report must be new");
    }
    if let Some(output) = &output {
        let absolute = std::path::absolute(output)?;
        let parent = absolute
            .parent()
            .ok_or_else(|| anyhow::anyhow!("invalid output path"))?
            .canonicalize()?;
        if parent.starts_with(bundle.canonicalize()?) {
            anyhow::bail!("output must be outside the sealed bundle");
        }
    }
    if gpu_only && catalogs.is_some() {
        anyhow::bail!("encoded GPU qualification does not accept raw catalogs");
    }
    let mut report = if gpu_only {
        _native::v5o::qualify_gpu_bundle(&bundle)?
    } else {
        _native::v5o::qualify_bundle(&bundle)?
    };
    if let Some(catalogs) = catalogs {
        report["retained_summaries"] =
            _native::v5o::qualify_retained_summaries(&bundle, &catalogs)?;
        report["scope"] = serde_json::json!("raw retained features and transactional scalar/batch/state-only Oracle; public APIs/optimized execution pending");
    }
    let report = serde_json::to_string_pretty(&report)? + "\n";
    if let Some(output) = output {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)?
            .write_all(report.as_bytes())?;
    }
    print!("{report}");
    Ok(())
}
