//! Format map persistant `.fmap` (G12 jalon 1) — sidecar calcul/rendu.
//!
//! Sépare le CALCUL (buffers bruts du dispatcher : itérations, z finaux,
//! distances) du RENDU (colorisation). Un `.fmap` permet de recoloriser une
//! vue sans la recalculer (`fractall-cli --from-map`), et sert de format
//! d'échange des keyframes du pipeline vidéo (G12 jalons 2-3).
//!
//! Inspiration : le `DrillMap` de DeepDrill (calcul une fois, colorise à
//! volonté). Contenu minimal ici : exactement les buffers que
//! `colorize_to_rgb` consomme (`io/png.rs:23`), en f64/u32 pleins — le
//! round-trip est **bit-identique**, c'est le verrou du format. Les canaux
//! sont compressés indépendamment (zlib via flate2).
//!
//! Layout binaire (little-endian) :
//! ```text
//! magic  b"FMAP"
//! u32    version (= 1)
//! u32    longueur du JSON params
//! bytes  JSON FractalParams (même sérialisation que le chunk tEXt PNG,
//!        coordonnées HP incluses)
//! u32    nombre de canaux
//! par canal :
//!   u8   id (0 = iterations u32, 1 = zs 2×f64, 2 = distances f64)
//!   u64  taille décompressée (octets)
//!   u64  taille compressée (octets)
//!   bytes flux zlib
//! ```
//!
//! Version 2 is reserved for density maps: a u64 JSON length follows the
//! version, then `(FractalParams, DensityOutput)` as JSON. It stores raw integer
//! histograms, but no resumable RNG/chain state (use `.fdensity` for that).
//!
//! En version 1, `iterations` et `zs` sont obligatoires ; `distances` est optionnel (rempli
//! seulement quand le rendu a produit une estimation de distance). L'AA
//! multi-sample est hors périmètre : sa sortie est une moyenne RGB, pas des
//! canaux itération.

use std::fs::File;
use std::io::{BufRead, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::{Decompress, FlushDecompress, Status};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use num_complex::Complex64;

use crate::fractal::FractalParams;
use crate::io::atomic::write_atomic;

const MAGIC: &[u8; 4] = b"FMAP";
const VERSION: u32 = 1;

const CHANNEL_ITERATIONS: u8 = 0;
const CHANNEL_ZS: u8 = 1;
const CHANNEL_DISTANCES: u8 = 2;

/// Map persistée : paramètres complets + buffers bruts du dispatcher.
pub struct FractalMap {
    pub density: Option<crate::fractal::density::DensityOutput>,
    /// Paramètres de la vue. Les coordonnées HP doivent être renseignées par
    /// l'appelant (comme pour le PNG : `center_x_hp` etc. remplies au save).
    pub params: FractalParams,
    /// Compte d'itérations par pixel (row-major, `width × height`).
    pub iterations: Vec<u32>,
    /// z final par pixel (à l'échappement).
    pub zs: Vec<Complex64>,
    /// Distances estimées (si le rendu les a produites — path perturbation
    /// avec `enable_distance_estimation`). `None` sinon.
    pub distances: Option<Vec<f64>>,
}

const BLOCK: usize = 64 * 1024;

/// Keep the v1 length prefix while streaming the data directly to the
/// temporary file. No channel-sized byte copy or compressed Vec is needed.
fn write_channel<T, const N: usize>(
    w: &mut (impl Write + Seek),
    id: u8,
    values: &[T],
    encode: impl Fn(&T) -> [u8; N],
) -> std::io::Result<()> {
    w.write_all(&[id])?;
    w.write_all(&(values.len() as u64 * N as u64).to_le_bytes())?;
    let size_pos = w.stream_position()?;
    w.write_all(&0u64.to_le_bytes())?;
    let mut enc = ZlibEncoder::new(&mut *w, Compression::fast());
    let mut block = Vec::with_capacity(BLOCK);
    for chunk in values.chunks(BLOCK / N) {
        block.clear();
        for value in chunk {
            block.extend_from_slice(&encode(value));
        }
        enc.write_all(&block)?;
    }
    enc.finish()?;
    let end = w.stream_position()?;
    w.seek(SeekFrom::Start(size_pos))?;
    w.write_all(&(end - size_pos - 8).to_le_bytes())?;
    w.seek(SeekFrom::Start(end))?;
    Ok(())
}

/// Decode to the final typed channel. A compressed block can finish partway
/// through a value, so carry the remaining bytes into the next iteration.
/// Require an actual zlib end marker, including its validated checksum.
fn read_channel<T, const N: usize>(
    reader: &mut impl BufRead,
    compressed: u64,
    count: usize,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>, Box<dyn std::error::Error>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count)
        .map_err(|e| format!("fmap: channel allocation failed: {e}"))?;
    let mut source = reader.take(compressed);
    let mut decoder = Decompress::new(true);
    let mut block = vec![0u8; BLOCK];
    let mut carry = 0;
    loop {
        let input = source.fill_buf()?;
        let (before_in, before_out) = (decoder.total_in(), decoder.total_out());
        let status = decoder.decompress(input, &mut block[carry..], FlushDecompress::None)?;
        let consumed = (decoder.total_in() - before_in) as usize;
        let produced = (decoder.total_out() - before_out) as usize;
        source.consume(consumed);
        let len = carry + produced;
        if len / N > count - values.len() {
            return Err("fmap: excessive decompressed channel data".into());
        }
        let (items, tail) = block[..len].as_chunks::<N>();
        values.extend(items.iter().copied().map(&decode));
        carry = tail.len();
        if status == Status::StreamEnd {
            if source.limit() != 0 || carry != 0 || values.len() != count {
                return Err("fmap: inconsistent channel length".into());
            }
            return Ok(values);
        }
        if consumed == 0 && produced == 0 {
            return Err("fmap: truncated compressed channel".into());
        }
        block.copy_within(len - carry..len, 0);
    }
}

fn encode_complex(z: &Complex64) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&z.re.to_le_bytes());
    bytes[8..].copy_from_slice(&z.im.to_le_bytes());
    bytes
}

fn decode_complex(bytes: [u8; 16]) -> Complex64 {
    let (re, im) = bytes.split_at(8);
    Complex64::new(
        f64::from_le_bytes(re.try_into().unwrap()),
        f64::from_le_bytes(im.try_into().unwrap()),
    )
}

/// Write a density map directly from a live calculation without cloning its planes.
pub fn save_density_map(
    params: &FractalParams,
    density: &crate::fractal::density::DensityOutput,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    density.validate()?;
    if (density.width, density.height) != (params.width, params.height) {
        return Err("fmap: density dimensions mismatch".into());
    }
    write_atomic(path, |file| {
        file.write_all(MAGIC)?;
        file.write_all(&2u32.to_le_bytes())?;
        file.write_all(&[0; 8])?;
        {
            let mut writer = BufWriter::with_capacity(128 * 1024, &mut *file);
            serde_json::to_writer(&mut writer, &(params, density))?;
            writer.flush()?;
        }
        let size = file.stream_position()? - 16;
        if size > 2 * 1024 * 1024 * 1024 {
            return Err("fmap: density payload exceeds size limit".into());
        }
        file.seek(SeekFrom::Start(8))?;
        file.write_all(&size.to_le_bytes())?;
        Ok(())
    })
}

/// Sauvegarde une map. Les buffers doivent être cohérents avec
/// `params.width × params.height` ; une incohérence retourne `Err` plutôt que
/// de faire paniquer un appelant de bibliothèque.
pub fn save_fmap(map: &FractalMap, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(density) = &map.density {
        return save_density_map(&map.params, density, path);
    }
    if map.params.width == 0 || map.params.height == 0 {
        return Err("fmap: zero dimensions".into());
    }
    let n = (map.params.width as usize)
        .checked_mul(map.params.height as usize)
        .ok_or("fmap: dimensions too large")?;
    if map.iterations.len() != n {
        return Err("fmap: invalid iterations size".into());
    }
    if map.zs.len() != n {
        return Err("fmap: invalid zs size".into());
    }
    if let Some(ref d) = map.distances {
        if d.len() != n {
            return Err("fmap: invalid distances size".into());
        }
    }

    let params_json = serde_json::to_vec(&map.params)?;
    let n_channels: u32 = 2 + map.distances.is_some() as u32;

    write_atomic(path, |file| {
        let mut w = std::io::BufWriter::new(file);
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(params_json.len() as u32).to_le_bytes())?;
        w.write_all(&params_json)?;
        w.write_all(&n_channels.to_le_bytes())?;
        write_channel(&mut w, CHANNEL_ITERATIONS, &map.iterations, |v| v.to_le_bytes())?;
        write_channel(&mut w, CHANNEL_ZS, &map.zs, encode_complex)?;
        if let Some(ref d) = map.distances {
            write_channel(&mut w, CHANNEL_DISTANCES, d, |v| v.to_le_bytes())?;
        }
        w.flush()?;
        Ok(())
    })
}

fn read_exact_vec(r: &mut impl Read, len: usize) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::OutOfMemory, format!("fmap allocation: {e}"))
    })?;
    buf.resize(len, 0);
    r.read_exact(&mut buf)?;
    Ok(buf)
}

/// Charge une map. Refus propre (Err) si le fichier n'est pas un `.fmap`
/// valide : magic/version inconnus, JSON illisible, canaux manquants ou de
/// taille incohérente avec `width × height`.
pub fn load_fmap(path: &Path) -> Result<FractalMap, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut r = std::io::BufReader::with_capacity(BLOCK, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(format!("{}: not an fmap file (invalid magic)", path.display()).into());
    }
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4)?;
    let version = u32::from_le_bytes(b4);
    if version == 2 {
        let mut size=[0;8]; r.read_exact(&mut size)?; let size=u64::from_le_bytes(size);
        if size > 2*1024*1024*1024 || size+16 != file_len { return Err("fmap: invalid density payload size".into()); }
        let bytes=read_exact_vec(&mut r,size as usize)?;
        let (params,density): (FractalParams,crate::fractal::density::DensityOutput)=serde_json::from_slice(&bytes)?;
        density.validate()?;
        if density.width != params.width || density.height != params.height {return Err("fmap: density dimensions mismatch".into());}
        return Ok(FractalMap {density:Some(density),params,iterations:Vec::new(),zs:Vec::new(),distances:None});
    }
    if version != VERSION {
        return Err(format!(
            "{}: unsupported fmap version {} (expected {})",
            path.display(),
            version,
            VERSION
        )
        .into());
    }
    r.read_exact(&mut b4)?;
    let json_len = u32::from_le_bytes(b4) as usize;
    if json_len as u64 > file_len {
        return Err("fmap: JSON length exceeds the file size".into());
    }
    let params_json = read_exact_vec(&mut r, json_len)?;
    let params: FractalParams = serde_json::from_slice(&params_json)?;
    if params.width == 0 || params.height == 0 {
        return Err("fmap: zero dimensions".into());
    }
    let n = (params.width as usize)
        .checked_mul(params.height as usize)
        .ok_or("fmap: dimensions too large")?;

    r.read_exact(&mut b4)?;
    let n_channels = u32::from_le_bytes(b4);
    if n_channels > 64 {
        return Err(format!("fmap: too many channels ({n_channels})").into());
    }

    let mut iterations: Option<Vec<u32>> = None;
    let mut zs: Option<Vec<Complex64>> = None;
    let mut distances: Option<Vec<f64>> = None;
    for _ in 0..n_channels {
        let mut id = [0u8; 1];
        r.read_exact(&mut id)?;
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let raw_len_u64 = u64::from_le_bytes(b8);
        r.read_exact(&mut b8)?;
        let comp_len_u64 = u64::from_le_bytes(b8);
        if comp_len_u64 > file_len {
            return Err("fmap: compressed channel larger than the file".into());
        }
        let expected = match id[0] {
            CHANNEL_ITERATIONS => Some(n.checked_mul(4).ok_or("fmap: iterations channel too large")?),
            CHANNEL_ZS => Some(n.checked_mul(16).ok_or("fmap: zs channel too large")?),
            CHANNEL_DISTANCES => Some(n.checked_mul(8).ok_or("fmap: distances channel too large")?),
            _ => None,
        };
        let Some(raw_len) = expected else {
            // Compatibilité future : ignorer le flux compressé inconnu sans
            // l'allouer ni le décompresser.
            let copied = std::io::copy(&mut r.by_ref().take(comp_len_u64), &mut std::io::sink())?;
            if copied != comp_len_u64 {
                return Err("fmap: truncated unknown channel".into());
            }
            continue;
        };
        if raw_len_u64 != raw_len as u64 {
            return Err(format!("fmap: invalid declared size for channel {}", id[0]).into());
        }
        match id[0] {
            CHANNEL_ITERATIONS => {
                if iterations.is_some() {
                    return Err("fmap: duplicate iterations channel".into());
                }
                iterations = Some(read_channel(&mut r, comp_len_u64, n, u32::from_le_bytes)?);
            }
            CHANNEL_ZS => {
                if zs.is_some() {
                    return Err("fmap: duplicate zs channel".into());
                }
                zs = Some(read_channel(&mut r, comp_len_u64, n, decode_complex)?);
            }
            CHANNEL_DISTANCES => {
                if distances.is_some() {
                    return Err("fmap: duplicate distances channel".into());
                }
                distances = Some(read_channel(&mut r, comp_len_u64, n, f64::from_le_bytes)?);
            }
            _ => unreachable!(),
        }
    }

    let iterations = iterations.ok_or("fmap: missing iterations channel")?;
    let zs = zs.ok_or("fmap: missing zs channel")?;
    Ok(FractalMap { density: None, params, iterations, zs, distances })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::definitions::default_params_for_type;
    use crate::fractal::FractalType;
    use crate::io::png::colorize_to_rgb;
    use crate::render::render_escape_time;

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("fractall_fmap_{}_{}.fmap", tag, std::process::id()))
    }

    /// Verrou jalon 1 : round-trip **bit-identique** de tous les canaux, params
    /// inclus (comparés via leur JSON, la même représentation que le fichier).
    #[test]
    fn decoder_handles_fragmented_complex_values_and_validates_the_trailer() {
        use std::io::{BufReader, Cursor};
        let values: Vec<_> = (0..10003u64).map(|i| {
            let bits = i.wrapping_mul(0x9e3779b97f4a7c15);
            Complex64::new(f64::from_bits(bits), f64::from_bits(!bits))
        }).collect();
        let mut writer = Cursor::new(Vec::new());
        write_channel(&mut writer, CHANNEL_ZS, &values, encode_complex).unwrap();
        let bytes = writer.into_inner();
        let payload = &bytes[17..];
        let read = |data: &[u8], n| {
            let mut reader = BufReader::with_capacity(73, Cursor::new(data));
            read_channel(&mut reader, data.len() as u64, n, decode_complex)
        };
        let decoded = read(payload, values.len()).unwrap();
        for (a, b) in decoded.iter().zip(&values) {
            assert_eq!(encode_complex(a), encode_complex(b));
        }
        for cut in [1, 4, 17] {
            assert!(read(&payload[..payload.len() - cut], values.len()).is_err());
        }
        let mut damaged = payload.to_owned();
        *damaged.last_mut().unwrap() ^= 1;
        assert!(read(&damaged, values.len()).is_err());
        assert!(read(payload, values.len() - 1).is_err());
        assert!(read(payload, values.len() + 1).is_err());
        let mut extra = payload.to_owned();
        extra.push(0);
        assert!(read(&extra, values.len()).is_err());
    }

    #[test]
    fn fmap_round_trip_bit_identical() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 17, 13);
        params.center_x_hp = Some("-0.5".into());
        params.center_y_hp = Some("0.0".into());
        let n = 17 * 13;
        // Buffers variés, avec NaN/infini dans distances (INFINITY = pas
        // d'estimation, cf. escape_time.rs) : le format doit les préserver.
        let iterations: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let zs: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(i as f64 * 0.37 - 3.0, -(i as f64) * 0.11))
            .collect();
        let mut distances: Vec<f64> = (0..n).map(|i| (i as f64).sqrt()).collect();
        distances[0] = f64::INFINITY;
        distances[1] = f64::NAN;

        let map = FractalMap {
            density: None,
            params: params.clone(),
            iterations: iterations.clone(),
            zs: zs.clone(),
            distances: Some(distances.clone()),
        };
        let path = tmp_path("roundtrip");
        save_fmap(&map, &path).expect("save");
        let loaded = load_fmap(&path).expect("load");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.iterations, iterations);
        // Comparaison par bits (NaN ≠ NaN en ==).
        let bits = |v: &[Complex64]| -> Vec<(u64, u64)> {
            v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
        };
        assert_eq!(bits(&loaded.zs), bits(&zs));
        let dbits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(dbits(loaded.distances.as_ref().expect("distances présentes")), dbits(&distances));
        assert_eq!(
            serde_json::to_string(&loaded.params).unwrap(),
            serde_json::to_string(&params).unwrap(),
            "params doivent survivre au round-trip"
        );
    }

    /// Verrou jalon 1 : recoloriser depuis une map rechargée == coloriser le
    /// rendu direct, **pixel-exact** (rendu réel 48×36, path f64 standard).
    #[test]
    fn fmap_recolor_matches_direct_render() {
        let params = default_params_for_type(FractalType::Mandelbrot, 48, 36);
        let out = render_escape_time(&params);
        let (iterations, zs) = (out.iterations, out.zs);
        let direct_rgb = colorize_to_rgb(&params, &iterations, &zs);

        let path = tmp_path("recolor");
        save_fmap(
            &FractalMap { density: None, params: params.clone(), iterations, zs, distances: None },
            &path,
        )
        .expect("save");
        let loaded = load_fmap(&path).expect("load");
        let _ = std::fs::remove_file(&path);

        // Recolorisation avec une AUTRE palette : les deux chemins doivent
        // rester d'accord (même buffers → mêmes pixels), y compris après
        // override couleur comme le fait `--from-map`.
        let mut recolor_params = loaded.params.clone();
        recolor_params.color.color_mode = (params.color.color_mode + 3) % 27;
        let mut direct_params = params.clone();
        direct_params.color.color_mode = recolor_params.color.color_mode;

        let from_map = colorize_to_rgb(&recolor_params, &loaded.iterations, &loaded.zs);
        let d2 = render_escape_time(&direct_params);
        let (it2, zs2) = (d2.iterations, d2.zs);
        let direct2 = colorize_to_rgb(&direct_params, &it2, &zs2);
        assert_eq!(from_map, direct2, "recolor from map doit être pixel-exact");

        // Et avec la palette d'origine : identique au premier rendu colorisé.
        let same = colorize_to_rgb(&loaded.params, &loaded.iterations, &loaded.zs);
        assert_eq!(same, direct_rgb);
    }

    /// Refus propre : fichier non-fmap et version inconnue.
    #[test]
    fn fmap_rejects_invalid_files() {
        let path = tmp_path("invalid");
        std::fs::write(&path, b"PNG\x0dnot a map at all").unwrap();
        assert!(load_fmap(&path).is_err(), "magic invalide doit être refusé");

        // Version future : magic OK, version 999.
        let mut bad = Vec::new();
        bad.extend_from_slice(MAGIC);
        bad.extend_from_slice(&999u32.to_le_bytes());
        bad.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, &bad).unwrap();
        let err = match load_fmap(&path) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("version inconnue doit être refusée"),
        };
        assert!(err.contains("version"), "erreur explicite attendue, eu : {err}");

        // Une map 0×0 a des canaux formellement cohérents mais ferait
        // sous-déborder l'échantillonnage des miniatures (`h - 1`).
        let params = default_params_for_type(FractalType::Mandelbrot, 0, 0);
        let params_json = serde_json::to_vec(&params).unwrap();
        let mut zero = Vec::new();
        zero.extend_from_slice(MAGIC);
        zero.extend_from_slice(&VERSION.to_le_bytes());
        zero.extend_from_slice(&(params_json.len() as u32).to_le_bytes());
        zero.extend_from_slice(&params_json);
        zero.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, zero).unwrap();
        assert!(load_fmap(&path).is_err(), "dimensions nulles refusées au chargement");

        // Une taille brute mensongère est refusée avant toute allocation ou
        // décompression du canal.
        let params = default_params_for_type(FractalType::Mandelbrot, 1, 1);
        let params_json = serde_json::to_vec(&params).unwrap();
        let mut huge = Vec::new();
        huge.extend_from_slice(MAGIC);
        huge.extend_from_slice(&VERSION.to_le_bytes());
        huge.extend_from_slice(&(params_json.len() as u32).to_le_bytes());
        huge.extend_from_slice(&params_json);
        huge.extend_from_slice(&1u32.to_le_bytes());
        huge.push(CHANNEL_ITERATIONS);
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        huge.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, huge).unwrap();
        assert!(load_fmap(&path).is_err(), "taille brute mensongère refusée");

        let bad_map = FractalMap {
            density: None,
            params,
            iterations: vec![],
            zs: vec![Complex64::new(0.0, 0.0)],
            distances: None,
        };
        assert!(save_fmap(&bad_map, &path).is_err(), "buffers incohérents: Err, pas panic");
        let _ = std::fs::remove_file(&path);
    }
}
