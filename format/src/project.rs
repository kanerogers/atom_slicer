use std::fs::File;
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const PLATE: &str = "Metadata/plate_1.gcode";
pub(crate) const TEMPLATE: &[u8] = include_bytes!("../assets/p1s-plate.zip");

pub struct Project {
    pub file: File,
    pub name: String,
}

impl Project {
    /// Wrap a `.gcode` file into a P1S `.gcode.3mf` archive, or pass through an already-sliced `.3mf`.
    pub fn wrap(path: &Path) -> Result<Self> {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("3mf"))
        {
            let mut input = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let meta = input.metadata()?;
            ensure!(
                meta.is_file() && meta.len() > 0,
                "expected a nonempty 3MF file"
            );
            // Verify it contains sliced G-code
            {
                let mut archive = ZipArchive::new(&input)
                    .with_context(|| format!("open 3MF {}", path.display()))?;
                ensure!(
                    archive.by_name(PLATE).is_ok(),
                    "{} is an unsliced 3MF (missing {PLATE})",
                    path.display()
                );
            }
            input.rewind()?;
            let mut temp = tempfile::tempfile()?;
            std::io::copy(&mut input, &mut temp)?;
            temp.rewind()?;
            return Ok(Self {
                file: temp,
                name: remote_filename(path)?,
            });
        }
        ensure!(
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gcode")),
            "expected a .gcode or sliced .3mf file"
        );
        let mut input = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let meta = input.metadata()?;
        ensure!(
            meta.is_file() && meta.len() > 0,
            "expected a nonempty G-code file"
        );
        let mut template = ZipArchive::new(Cursor::new(TEMPLATE))?;
        let mut out = ZipWriter::new(tempfile::tempfile()?);
        for i in 0..template.len() {
            out.raw_copy_file(template.by_index(i)?)?;
        }
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        out.start_file(PLATE, options.large_file(meta.len() >= u32::MAX as u64))?;
        let mut md5 = md5::Context::new();
        let mut buf = [0; 64 * 1024];
        loop {
            let n = input.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            md5.consume(&buf[..n]);
        }
        out.start_file(format!("{PLATE}.md5"), options)?;
        write!(out, "{:X}", md5.finalize())?;
        let mut file = out.finish()?;
        file.rewind()?;

        Ok(Self {
            file,
            name: remote_filename(path)?,
        })
    }

    /// Create a `Project` directly from an already-built in-memory `.gcode.3mf` file handle.
    pub fn from_3mf_file(mut file: File, stem: &str) -> Result<Self> {
        file.rewind()?;
        Ok(Self {
            file,
            name: remote_filename_from_stem(stem)?,
        })
    }
}

fn remote_filename(path: &Path) -> Result<String> {
    let raw = path
        .file_name()
        .context("missing filename")?
        .to_string_lossy();
    let stem = raw
        .strip_suffix(".gcode.3mf")
        .or_else(|| raw.strip_suffix(".3mf"))
        .or_else(|| raw.strip_suffix(".gcode"))
        .or_else(|| raw.strip_suffix(".stl"))
        .unwrap_or(&raw);
    remote_filename_from_stem(stem)
}

fn remote_filename_from_stem(raw_stem: &str) -> Result<String> {
    let stem: String = raw_stem
        .chars()
        .take(48)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem = if stem.is_empty() { "print" } else { &stem };
    Ok(format!("{stem}-{:016x}.gcode.3mf", getrandom::u64()?))
}
