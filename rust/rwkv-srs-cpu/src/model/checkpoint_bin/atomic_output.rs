//! Same-directory temporary output for validation-before-publication writers.
//!
//! This promises atomic replacement, not power-loss durability. It deliberately
//! does not add an fsync requirement to the existing checkpoint contract.

use std::{
    fs::{self, File, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use candle_core::{bail, Error, Result};

static NEXT_TEMPORARY: AtomicU64 = AtomicU64::new(0);

struct TemporaryOutput {
    path: PathBuf,
    file: Option<File>,
}

impl Drop for TemporaryOutput {
    fn drop(&mut self) {
        // Windows cannot unlink an open file. Also close it during unwinding
        // or a failed write/validation/rename before attempting cleanup.
        drop(self.file.take());
        let _ = fs::remove_file(&self.path);
    }
}

pub(super) fn write_atomic(
    destination: &Path,
    write: impl FnOnce(&mut File) -> Result<()>,
) -> Result<()> {
    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary = None;
    for _ in 0..128 {
        let index = NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(
            ".rwkv-srs-checkpoint-{}-{index}.tmp",
            std::process::id()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(file) => {
                temporary = Some(TemporaryOutput {
                    path,
                    file: Some(file),
                });
                break;
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(Error::msg(format!(
                    "cannot create checkpoint temporary beside {}: {error}",
                    destination.display()
                )));
            }
        }
    }
    let Some(mut temporary) = temporary else {
        bail!("cannot allocate a unique checkpoint temporary file");
    };
    write(temporary.file.as_mut().expect("new temporary has a file"))?;
    drop(temporary.file.take());
    // std::fs::rename replaces an existing file on supported native platforms.
    // The sibling location keeps source and destination on the same filesystem.
    fs::rename(&temporary.path, destination).map_err(|error| {
        Error::msg(format!(
            "cannot publish checkpoint {}: {error}",
            destination.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn directory() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "rwkv-srs-atomic-output-test-{}-{}",
            std::process::id(),
            NEXT_TEMPORARY.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn publishes_exact_bytes_and_replaces_existing_destination() {
        let directory = directory();
        let destination = directory.join("checkpoint.bin");
        for value in [b"first".as_slice(), b"replacement"] {
            write_atomic(&destination, |file| {
                file.write_all(value).map_err(Error::msg)
            })
            .unwrap();
            assert_eq!(fs::read(&destination).unwrap(), value);
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn write_validation_and_publication_failures_clean_up_without_replacement() {
        let directory = directory();
        let destination = directory.join("checkpoint.bin");
        fs::write(&destination, b"original").unwrap();
        let result = write_atomic(&destination, |file| {
            file.write_all(b"partial").map_err(Error::msg)?;
            bail!("injected validation/write failure");
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"original");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        let absent = directory.join("absent.bin");
        assert!(write_atomic(&absent, |_| bail!("injected failure")).is_err());
        assert!(!absent.exists());
        let blocked = directory.join("is-a-directory");
        fs::create_dir(&blocked).unwrap();
        assert!(write_atomic(&blocked, |file| {
            file.write_all(b"complete").map_err(Error::msg)
        })
        .is_err());
        assert!(blocked.is_dir());
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 2);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn unwinding_closes_and_removes_unpublished_output() {
        let directory = directory();
        let destination = directory.join("checkpoint.bin");
        fs::write(&destination, b"original").unwrap();
        let failure = std::panic::catch_unwind(|| {
            let _ = write_atomic(&destination, |file| {
                file.write_all(b"partial").unwrap();
                panic!("injected unwind");
            });
        });
        assert!(failure.is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"original");
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        fs::remove_dir_all(directory).unwrap();
    }
}
