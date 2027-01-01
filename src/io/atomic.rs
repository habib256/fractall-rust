//! Écriture transactionnelle de petits/grands artefacts persistants.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SERIAL: AtomicU64 = AtomicU64::new(0);

fn temp_path(path: &Path, serial: u64) -> Result<PathBuf, std::io::Error> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "path has no file name")
    })?;
    Ok(parent.join(format!(
        ".{}.tmp-{}-{serial}",
        name.to_string_lossy(),
        std::process::id()
    )))
}

/// Réserve un nom voisin par création exclusive. Certains encodeurs
/// choisissent leur format à partir de la dernière extension du chemin.
pub(crate) fn reserve_temp(
    path: &Path,
    preserve_extension: bool,
) -> std::io::Result<(File, PathBuf)> {
    let mut last_collision = None;
    for _ in 0..32 {
        let serial = TEMP_SERIAL.fetch_add(1, Ordering::Relaxed);
        let mut tmp = temp_path(path, serial)?;
        if preserve_extension {
            if let Some(ext) = path.extension() {
                tmp.as_mut_os_string().push(".");
                tmp.as_mut_os_string().push(ext);
            }
        }
        let opened = OpenOptions::new().write(true).create_new(true).open(&tmp);
        let file = match opened {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last_collision = Some(e);
                continue;
            }
            Err(e) => return Err(e),
        };
        return Ok((file, tmp));
    }
    Err(last_collision.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "temporary file name collision",
        )
    }))
}

/// Écrit dans un fichier temporaire du même dossier, synchronise, puis
/// remplace la cible par rename atomique. L'ancienne cible reste intacte si
/// l'écriture échoue avant le rename.
pub(crate) fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut File) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    write_atomic_if(path, true, write)
}

/// Début du calcul d'un processus à une seule image (`fractall-cli`).
static RUN_START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Déclare que ce processus rend une image puis s'arrête.
pub fn declare_single_run() {
    let _ = RUN_START.set(std::time::Instant::now());
}

/// Attendre que l'image soit sur le disque ? Le `fsync` coûte 0,1 à 0,3 s, plus
/// que bien des rendus : une image refaite en moins de temps qu'il n'en faut pour
/// s'en apercevoir s'en passe (une coupure de COURANT dans les secondes qui suivent
/// peut la perdre ; un arrêt du programme, jamais).
pub(crate) fn worth_syncing() -> bool {
    RUN_START.get().is_none_or(|t| t.elapsed().as_secs_f64() > 3.0)
}

/// [`write_atomic`], synchronisation facultative.
pub(crate) fn write_atomic_if(
    path: &Path,
    sync: bool,
    write: impl FnOnce(&mut File) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let (mut file, tmp) = reserve_temp(path, false)?;
    let result = write(&mut file)
        .and_then(|_| file.flush().map_err(Into::into))
        .and_then(|_| if sync { file.sync_all().map_err(Into::into) } else { Ok(()) });
    drop(file);
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_video_reservations_keep_distinct_paths_and_extensions() {
        let out = std::env::temp_dir().join("fractall_concurrent_reservations.mp4");
        let reservations: Vec<_> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| reserve_temp(&out, true).unwrap()))
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        let mut paths = std::collections::HashSet::new();
        for (file, path) in reservations {
            drop(file);
            assert_eq!(path.extension(), out.extension());
            assert_eq!(path.parent(), out.parent());
            assert!(paths.insert(path.clone()));
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn failed_atomic_write_preserves_existing_target() {
        let path = std::env::temp_dir().join(format!(
            "fractall_atomic_preserve_{}.txt",
            std::process::id()
        ));
        std::fs::write(&path, b"old").unwrap();
        let err = write_atomic(&path, |file| {
            file.write_all(b"new")?;
            Err("simulated failure".into())
        });
        assert!(err.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        let _ = std::fs::remove_file(path);
    }
}
