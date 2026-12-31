use std::io::Write;

use anyhow::{Result, ensure};
use flate2::Compression;
use flate2::write::ZlibEncoder;

/// Encode tightly-packed 8-bit RGBA pixels (`width * height * 4` bytes) into a valid PNG byte buffer.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    ensure!(width > 0 && height > 0, "PNG dimensions must be non-zero");
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("PNG dimensions overflow"))?;
    ensure!(
        rgba.len() == expected,
        "PNG buffer size mismatch (got {}, expected {expected})",
        rgba.len()
    );

    let mut out = Vec::with_capacity(expected / 4 + 128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type: RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_chunk(&mut out, b"IHDR", &ihdr);

    // Filter type 1 (Sub) compresses smooth 3D renders much better than None.
    let stride = (width as usize) * 4;
    let mut raw = Vec::with_capacity((stride + 1) * (height as usize));
    for row in rgba.chunks_exact(stride) {
        raw.push(1); // Sub filter
        for i in 0..stride {
            let left = if i >= 4 { row[i - 4] } else { 0 };
            raw.push(row[i].wrapping_sub(left));
        }
    }

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&raw)?;
    let compressed = encoder.finish()?;
    write_chunk(&mut out, b"IDAT", &compressed);
    write_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Downsample an RGBA image by simple box filter (e.g. 512x512 -> 128x128 thumbnail).
pub fn resize_rgba_box(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut dst = vec![0u8; (dw as usize) * (dh as usize) * 4];
    for dy in 0..dh {
        let sy0 = (u64::from(dy) * u64::from(sh) / u64::from(dh)) as u32;
        let sy1 = ((u64::from(dy + 1) * u64::from(sh)).div_ceil(u64::from(dh)) as u32)
            .max(sy0 + 1)
            .min(sh);
        for dx in 0..dw {
            let sx0 = (u64::from(dx) * u64::from(sw) / u64::from(dw)) as u32;
            let sx1 = ((u64::from(dx + 1) * u64::from(sw)).div_ceil(u64::from(dw)) as u32)
                .max(sx0 + 1)
                .min(sw);
            let mut acc = [0u64; 4];
            let mut count = 0u64;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let i = ((sy * sw + sx) * 4) as usize;
                    for c in 0..4 {
                        acc[c] += u64::from(src[i + c]);
                    }
                    count += 1;
                }
            }
            let out_i = ((dy * dw + dx) * 4) as usize;
            for c in 0..4 {
                dst[out_i + c] = (acc[c] / count.max(1)) as u8;
            }
        }
    }
    dst
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, kind);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_png_header_ihdr_idat_iend() {
        let rgba = vec![
            255, 0, 128, 255, 0, 255, 64, 255, 10, 20, 30, 255, 40, 50, 60, 255,
        ];
        let png = encode_rgba_png(2, 2, &rgba).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(&png[12..16], b"IHDR");
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }
}
