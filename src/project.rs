use std::fs::File;
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const PLATE: &str = "Metadata/plate_1.gcode";
const TEMPLATE: &[u8] = include_bytes!("../assets/p1s-plate.zip");

pub struct Project {
    pub file: File,
    pub name: String,
}

impl Project {
    pub fn wrap(path: &Path) -> Result<Self> {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("stl"))
        {
            anyhow::bail!(
                "cannot print an unsliced .stl yet — inspect it with `atom_slicer preview`, or slice it to .gcode first"
            );
        }
        ensure!(
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gcode")),
            "expected a .gcode file"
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

        // The remote filename doubles as the identity in subsequent reports.
        // Two submissions of the same local file must have distinct names.
        Ok(Self {
            file,
            name: remote_filename(path)?,
        })
    }
}

fn remote_filename(path: &Path) -> Result<String> {
    let stem: String = path
        .file_stem()
        .context("missing filename")?
        .to_string_lossy()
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
    Ok(format!("{stem}-{:016x}.gcode.3mf", getrandom::u64()?))
}
