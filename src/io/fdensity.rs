//! Versioned CPU density checkpoints. PNG and legacy fmap files are not checkpoints.
use crate::fractal::density::DensitySession;
use std::{
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};
const MAGIC: &[u8; 12] = b"FDENSITY\0\x01\0\0";
const LIMIT: u64 = 2 * 1024 * 1024 * 1024;
const OFFSET: u64 = 0xcbf29ce484222325;

fn checksum(initial: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(initial, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

// Buffer before hashing so serde's small writes are processed in large blocks.
struct PayloadWriter<'a> {
    file: &'a mut std::fs::File,
    len: u64,
    hash: u64,
}

impl Write for PayloadWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() as u64 > LIMIT - self.len {
            return Err(std::io::Error::other(
                "density checkpoint exceeds size limit",
            ));
        }
        let n = self.file.write(buf)?;
        self.hash = checksum(self.hash, &buf[..n]);
        self.len += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

pub fn save(path: &Path, session: &DensitySession) -> Result<(), Box<dyn std::error::Error>> {
    save_snapshot(path, session, &session.params, session.resume_target)
}

pub(crate) fn save_snapshot(
    path: &Path,
    session: &DensitySession,
    params: &crate::fractal::FractalParams,
    target: Option<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    session.validate_snapshot(params)?;
    let snapshot = session.checkpoint(params, target);
    super::atomic::write_atomic(path, |file| {
        file.write_all(MAGIC)?;
        file.write_all(&[0; 16])?;
        let mut payload = PayloadWriter {
            file,
            len: 0,
            hash: OFFSET,
        };
        {
            let mut writer = BufWriter::with_capacity(128 * 1024, &mut payload);
            serde_json::to_writer(&mut writer, &snapshot)?;
            writer.flush()?;
        }
        payload.file.seek(SeekFrom::Start(MAGIC.len() as u64))?;
        payload.file.write_all(&payload.len.to_le_bytes())?;
        payload.file.write_all(&payload.hash.to_le_bytes())?;
        Ok(())
    })
}
pub fn load(path: &Path) -> Result<DensitySession, Box<dyn std::error::Error>> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0; 12];
    file.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err("unsupported or corrupt .fdensity version".into());
    }
    let mut n = [0; 8];
    file.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n);
    let mut sum = [0; 8];
    file.read_exact(&mut sum)?;
    if n > LIMIT || file.metadata()?.len() != n + 28 {
        return Err("truncated or oversized .fdensity checkpoint".into());
    }
    let mut bytes = vec![0; n as usize];
    file.read_exact(&mut bytes)?;
    if checksum(OFFSET, &bytes) != u64::from_le_bytes(sum) {
        return Err("corrupt .fdensity checksum".into());
    }
    let session: DensitySession = serde_json::from_slice(&bytes)?;
    session.validate()?;
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streamed_checkpoint_matches_v1_across_buffer_boundaries() {
        let p = crate::fractal::default_params_for_type(
            crate::fractal::FractalType::Nebulabrot,
            320,
            240,
        );
        let mut session = DensitySession::new(&p, false).unwrap();
        session.output.channels[2][2345] = u64::MAX;
        let path = std::env::temp_dir().join(format!("fdensity-stream-{}", std::process::id()));
        save(&path, &session).unwrap();
        let data = std::fs::read(&path).unwrap();
        let json = serde_json::to_vec(&session).unwrap();
        assert_eq!(&data[28..], json);
        assert_eq!(&data[12..20], &(json.len() as u64).to_le_bytes());
        assert_eq!(&data[20..28], &checksum(OFFSET, &json).to_le_bytes());
        assert_eq!(load(&path).unwrap().output, session.output);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn corrupt_truncated_and_incompatible_files_are_rejected() {
        let p =
            crate::fractal::default_params_for_type(crate::fractal::FractalType::Buddhabrot, 8, 6);
        let s = DensitySession::new(&p, false).unwrap();
        let path = std::env::temp_dir().join(format!("fdensity-corruption-{}", std::process::id()));
        save(&path, &s).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        for n in [0, 11, 27, bytes.len() - 1] {
            std::fs::write(&path, &bytes[..n]).unwrap();
            assert!(load(&path).is_err());
        }
        let mut bad = bytes.clone();
        bad[9] = 255;
        std::fs::write(&path, &bad).unwrap();
        assert!(load(&path).is_err());
        let mut bad = bytes.clone();
        *bad.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &bad).unwrap();
        assert!(load(&path).is_err());
        std::fs::write(&path, &bytes).unwrap();
        assert!(load(&path).is_ok());
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
mod metadata_tests {
    use super::*;
    #[test]
    fn density_png_and_fmap_round_trip_raw_settings_without_checkpoint_state() {
        let mut p =
            crate::fractal::default_params_for_type(crate::fractal::FractalType::Nebulabrot, 8, 6);
        p.density.seed = 7654321;
        p.density.nebula_thresholds = [8, 32, 80];
        p.density.filter = crate::fractal::density_params::DepositFilter::Bilinear;
        p.density_presentation.gamma = 2.2;
        p.density_presentation.exposure = -1.5;
        let mut s = DensitySession::new(&p, false).unwrap();
        s.accumulate(
            1024,
            None,
            &std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        )
        .unwrap();
        let png = std::env::temp_dir().join(format!("density-metadata-{}.png", std::process::id()));
        crate::io::png::save_png_rgb_with_metadata(
            &p,
            &s.output.colorize(&p).unwrap(),
            &png,
            "-0.5",
            "0",
            "4",
            "3",
        )
        .unwrap();
        let loaded = crate::io::png::load_png_metadata(&png).unwrap();
        assert_eq!(loaded.density, p.density);
        assert_eq!(loaded.density_presentation, p.density_presentation);
        assert!(!String::from_utf8_lossy(&std::fs::read(&png).unwrap()).contains("rngs"));
        std::fs::remove_file(png).unwrap();
        let path = std::env::temp_dir().join(format!("density-map-{}.fmap", std::process::id()));
        let map = crate::io::fmap::FractalMap {
            params: p.clone(),
            density: Some(s.output.clone()),
            iterations: Vec::new(),
            zs: Vec::new(),
            distances: None,
        };
        crate::io::fmap::save_fmap(&map, &path).unwrap();
        let restored = crate::io::fmap::load_fmap(&path).unwrap();
        assert_eq!(restored.density.as_ref().unwrap(), &s.output);
        assert_eq!(
            restored.density.unwrap().colorize(&p).unwrap(),
            s.output.colorize(&p).unwrap()
        );
        assert!(load(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
mod video_tests {
    #[test]
    fn density_video_keyframes_keep_raw_histograms_and_share_colorization() {
        let dir=std::env::temp_dir().join(format!("density-video-{}",std::process::id()));
        let mut m=crate::video::Manifest::default();m.image.width=8;m.image.height=6;m.image.supersample=3;
        m.location.zoom="1".into();m.fractal.r#type=24;m.fractal.density.budget=1024;m.fractal.density.nebula_thresholds=[8,32,80];
        m.fractal.density_presentation.gamma=1.8;
        let manifest=crate::video::plan_from_manifest(&m,&dir).unwrap();
        let (rendered,_)=crate::video::render_project(&dir).unwrap();assert!(rendered>0);
        let map=crate::io::fmap::load_fmap(&crate::video::keyframe_path(&dir,0)).unwrap();
        assert_eq!((map.params.width,map.params.height),(8,6));assert!(map.iterations.is_empty());
        let expected=map.density.as_ref().unwrap().colorize(&map.params).unwrap();
        let actual=crate::video::assemble::colorize_keyframe(&map,&manifest,0.0).unwrap();assert_eq!(actual,expected);
        let (_,skipped)=crate::video::render_project(&dir).unwrap();assert!(skipped>0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
