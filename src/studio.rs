use std::{env, fs, net::IpAddr, path::PathBuf};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

fn config_path() -> Result<PathBuf> {
    #[cfg(target_os = "macos")]
    let dir = env::home_dir()
        .context("cannot locate the home directory")?
        .join("Library/Application Support");
    #[cfg(windows)]
    let dir =
        PathBuf::from(env::var_os("APPDATA").context("cannot locate Windows application data")?);
    #[cfg(not(any(target_os = "macos", windows)))]
    let dir = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join(".config")))
        .context("cannot locate the user config directory")?;
    Ok(dir.join("BambuStudio").join("BambuStudio.conf"))
}

pub fn selected_printer() -> Result<(IpAddr, String, String)> {
    let path = config_path()?;
    let file = fs::File::open(&path).with_context(|| {
        format!(
            "open Bambu Studio and select your P1S; could not read {}",
            path.display()
        )
    })?;
    let config: Value =
        serde_json::from_reader(file).context("could not read Bambu Studio settings")?;
    let app = &config["app"];
    let serial = app["user_last_selected_machine"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("select your P1S in Bambu Studio first")?;
    // C12 is the P1S. Studio's C12 profile identifies it by serial prefix 01P.
    ensure!(
        serial.starts_with("01P"),
        "select your P1S in Bambu Studio; another printer is selected"
    );
    let saved = |section: &str| config[section][serial].as_str().filter(|v| !v.is_empty());
    let address = saved("user_access_dev_ip")
        .or_else(|| saved("access_dev_ip"))
        .context("connect to the selected P1S over LAN in Bambu Studio to save its address")?;
    let code = saved("user_access_code")
        .or_else(|| saved("access_code"))
        .context("connect to the selected P1S over LAN in Bambu Studio to save its access code")?;
    let ip = studio_ip(address, app["slicer_uuid"].as_str().unwrap_or_default())
        .context("could not read the saved printer IP; reconnect to your P1S in Bambu Studio")?;
    Ok((ip, serial.to_owned(), code.to_owned()))
}

fn studio_ip(address: &str, uuid: &str) -> Result<IpAddr> {
    if let Ok(ip) = address.parse() {
        return Ok(ip);
    }
    ensure!(
        !uuid.is_empty()
            && (2..=90).contains(&address.len())
            && address.len().is_multiple_of(2)
            && address.bytes().all(|c| c.is_ascii_hexdigit()),
        "invalid Studio IP record"
    );

    // Studio's Encode_DevIp stores hex. Each address byte is XORed with
    // the low byte of std::mt19937 seeded by the FNV-1a hash of slicer_uuid.
    let mut state = [0u32; 624];
    state[0] = uuid.bytes().fold(2_166_136_261u32, |hash, b| {
        (hash ^ u32::from(b)).wrapping_mul(16_777_619)
    });
    for i in 1..state.len() {
        let prev = state[i - 1];
        state[i] = (prev ^ (prev >> 30))
            .wrapping_mul(1_812_433_253)
            .wrapping_add(i as u32);
    }

    let mut plain = Vec::with_capacity(address.len() / 2);
    for (i, offset) in (0..address.len()).step_by(2).enumerate() {
        // An IP string consumes at most the first 45 outputs of the first
        // twist, so both neighbouring words still come from the seeded state.
        let pair = (state[i] & 0x80000000) | (state[i + 1] & 0x7fffffff);
        let mut word = state[i + 397] ^ (pair >> 1);
        if pair & 1 != 0 {
            word ^= 0x9908b0df;
        }
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c5680;
        word ^= (word << 15) & 0xefc60000;
        word ^= word >> 18;
        plain.push(u8::from_str_radix(&address[offset..offset + 2], 16)? ^ word as u8);
    }
    Ok(std::str::from_utf8(&plain)?.parse()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_the_address_saved_by_studio() {
        // Reference vector from C++ std::mt19937 with a synthetic Studio UUID.
        let ip = studio_ip("5bb91f5e7789bace7f4e", "local-test-install").unwrap();
        assert_eq!(ip, IpAddr::from([192, 0, 2, 42]));
        assert_eq!(studio_ip("192.0.2.42", "").unwrap(), ip);
    }
}
