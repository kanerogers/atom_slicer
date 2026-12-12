use ratatui::style::Color;

pub const PANEL: Color = Color::Rgb(20, 26, 34);
pub const BORDER: Color = Color::Rgb(57, 74, 91);
pub const TEXT: Color = Color::Rgb(226, 235, 244);
pub const MUTED: Color = Color::Rgb(148, 168, 190);
pub const DIM: Color = Color::Rgb(92, 110, 130);
pub const CYAN: Color = Color::Rgb(102, 230, 252);
pub const MINT: Color = Color::Rgb(115, 236, 178);
pub const AMBER: Color = Color::Rgb(255, 208, 119);
pub const CORAL: Color = Color::Rgb(255, 162, 112);
pub const RED: Color = Color::Rgb(255, 135, 139);

pub const ATOM_GLYPH: &str = "⚛";

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const ORBIT: &[&str] = &["◐", "◓", "◑", "◒"];
const PULSE: &[&str] = &["●", "◉", "○", "◉"];

pub fn spinner(tick: u64) -> &'static str {
    SPINNER[(tick as usize) % SPINNER.len()]
}

pub fn orbit(tick: u64) -> &'static str {
    ORBIT[((tick / 2) as usize) % ORBIT.len()]
}

pub fn pulse(tick: u64) -> &'static str {
    PULSE[((tick / 4) as usize) % PULSE.len()]
}

pub fn format_bytes(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MiB", n as f64 / f64::from(1 << 20))
    } else if n >= 1 << 10 {
        format!("{:.1} KiB", n as f64 / f64::from(1 << 10))
    } else {
        format!("{n} B")
    }
}

pub fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}
