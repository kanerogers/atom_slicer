use std::io::{self, Stdout};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyModifiers};
use ratatui::crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, LineGauge, Padding};
use ratatui::{Frame, Terminal, TerminalOptions, Viewport};

use crate::theme::{
    AMBER, ATOM_GLYPH, BORDER, CORAL, CYAN, DIM, MINT, MUTED, PANEL, RED, TEXT, format_bytes,
    orbit, pulse, spinner,
};
use crate::{Status, Update, run_job};

struct RawMode;

impl Drop for RawMode {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}

enum Message {
    Update(Update),
    Done(Result<()>),
}

pub fn run(file: Option<PathBuf>) -> Result<ExitCode> {
    enable_raw_mode()?;
    let _raw = RawMode;
    let mut screen = Screen::new(file.as_deref());
    // An inline viewport keeps the final job state in the terminal after exit.
    let mut terminal = Terminal::with_options(
        CrosstermBackend::new(io::stdout()),
        TerminalOptions {
            viewport: Viewport::Inline(if file.is_some() { 11 } else { 10 }),
        },
    )?;
    terminal.draw(|frame| screen.draw(frame))?;

    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("printer".into())
        .spawn(move || {
            let result = run_job(file.as_deref(), &mut |update| {
                tx.send(Message::Update(update))
                    .context("terminal detached")
            });
            let _ = tx.send(Message::Done(result));
        })?;
    let result = screen.run(&mut terminal, &rx);
    // A worker blocked on printer I/O cannot delay detaching. Closing its
    // event receiver also stops the workflow at its next update.
    drop(rx);
    screen.outcome = match &result {
        Ok(Some(())) => Outcome::Done,
        Ok(None) => Outcome::Detached,
        Err(_) => Outcome::Failed,
    };
    let drawn = terminal.draw(|frame| screen.draw(frame));
    let completed = result?;
    drawn?;
    Ok(if completed.is_some() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(130)
    })
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Phase {
    Package,
    Connect,
    Upload,
    Start,
    Follow,
}

#[derive(PartialEq)]
enum Outcome {
    Pending,
    Done,
    Failed,
    Detached,
}

struct Screen {
    file: Option<String>,
    phase: Phase,
    status: Status,
    transfer: Option<(u64, u64)>,
    reconnecting: Option<String>,
    outcome: Outcome,
    tick: u64,
}

impl Screen {
    fn new(file: Option<&Path>) -> Self {
        Self {
            file: file.map(|path| {
                path.file_name()
                    .unwrap_or(path.as_os_str())
                    .to_string_lossy()
                    .into_owned()
            }),
            phase: if file.is_some() {
                Phase::Package
            } else {
                Phase::Connect
            },
            status: Status::default(),
            transfer: None,
            reconnecting: None,
            outcome: Outcome::Pending,
            tick: 0,
        }
    }

    fn run(
        &mut self,
        terminal: &mut Terminal<CrosstermBackend<Stdout>>,
        rx: &Receiver<Message>,
    ) -> Result<Option<()>> {
        loop {
            let mut redraw = false;
            loop {
                match rx.try_recv() {
                    Ok(Message::Update(update)) => {
                        self.update(update);
                        redraw = true;
                    }
                    Ok(Message::Done(result)) => return result.map(Some),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => bail!("printer worker stopped unexpectedly"),
                }
            }
            if event::poll(Duration::from_millis(75))? {
                match event::read()? {
                    Event::Key(key)
                        if key.is_press()
                            && key.modifiers.contains(KeyModifiers::CONTROL)
                            && key.code == KeyCode::Char('c') =>
                    {
                        return Ok(None);
                    }
                    Event::Resize(_, _) => {
                        redraw = true;
                    }
                    _ => (),
                }
            } else {
                self.tick = self.tick.wrapping_add(1);
                redraw = true;
            }
            if redraw {
                terminal.draw(|frame| self.draw(frame))?;
            }
        }
    }

    fn update(&mut self, update: Update) {
        match update {
            Update::Packaging => self.phase = Phase::Package,
            Update::Connecting => self.phase = Phase::Connect,
            Update::Uploading(_) => self.phase = Phase::Upload,
            Update::Transfer { sent, total } => self.transfer = Some((sent, total)),
            Update::Starting(_) => self.phase = Phase::Start,
            Update::Reconnecting(message) => self.reconnecting = Some(message),
            Update::Reconnected => self.reconnecting = None,
            Update::Status(status) => {
                self.phase = Phase::Follow;
                self.status = status;
            }
        }
    }

    fn is_live(&self) -> bool {
        self.outcome == Outcome::Pending && self.status.state != "IDLE"
    }

    fn state(&self) -> (&str, Color) {
        if self.outcome == Outcome::Detached {
            return ("DETACHED", MUTED);
        }
        if self.outcome == Outcome::Failed {
            return if self.status.state == "FAILED" {
                ("PRINT FAILED", RED)
            } else {
                ("COMMAND ERROR", RED)
            };
        }
        if self.reconnecting.is_some() {
            return ("RECONNECTING", AMBER);
        }
        match self.phase {
            Phase::Package => ("PACKAGING", CYAN),
            Phase::Connect => ("CONNECTING", CYAN),
            Phase::Upload => ("UPLOADING", CYAN),
            Phase::Start => ("WAITING FOR START", AMBER),
            Phase::Follow => match self.status.state.as_str() {
                "IDLE" => ("IDLE", MUTED),
                "PREPARE" => ("PREPARING", CYAN),
                "RUNNING" => ("PRINTING", CYAN),
                "PAUSE" => ("PAUSED", AMBER),
                "FINISH" => ("COMPLETE", MINT),
                "FAILED" => ("FAILED", RED),
                state => (state, TEXT),
            },
        }
    }

    fn border_color(&self, state_color: Color) -> Color {
        if self.outcome == Outcome::Done && self.status.state == "FINISH" {
            MINT
        } else if self.outcome == Outcome::Failed {
            RED
        } else if self.reconnecting.is_some() || self.status.state == "PAUSE" {
            AMBER
        } else if self.outcome == Outcome::Detached {
            DIM
        } else {
            let _ = state_color;
            BORDER
        }
    }

    fn draw(&self, frame: &mut Frame<'_>) {
        let mut area = frame.area();
        if area.is_empty() {
            return;
        }
        // Reserve the last row for the shell prompt or the full error message.
        area.height -= 1;
        if self.outcome != Outcome::Pending {
            frame.set_cursor_position((area.x, area.bottom()));
        }
        area.width = area.width.min(100);
        let (state, color) = self.state();
        let mode = if self.file.is_some() {
            "print"
        } else {
            "watch"
        };
        let glyph = if self.is_live() {
            orbit(self.tick)
        } else {
            ATOM_GLYPH
        };
        let brand = format!(" {glyph} atom_slicer · {mode} ");
        let job = self.file.as_deref().unwrap_or_else(|| self.status.job());
        let job = if self.status.state == "IDLE" { "" } else { job };
        if area.height < 9 || area.width < 36 {
            frame.render_widget(
                Line::from(vec![brand.fg(CYAN).bold(), state.fg(color).bold()]),
                area,
            );
            if area.height >= 2 {
                let area = Rect::new(area.x, area.y + 1, area.width, 1);
                frame.render_widget(Line::from(job), area);
            }
            if area.height >= 3 {
                self.draw_progress(frame, Rect::new(area.x, area.y + 2, area.width, 1), color);
            }
            return;
        }

        let mut card = Block::bordered()
            .border_type(BorderType::Rounded)
            .border_style(self.border_color(color))
            .style(Style::new().fg(TEXT).bg(PANEL))
            .title(brand.fg(CYAN).bold())
            .padding(Padding::horizontal(2));
        if area.width >= 44 {
            let (dot, dot_color) = match self.outcome {
                Outcome::Done if self.status.state == "IDLE" => ("○", MUTED),
                Outcome::Done => ("✦", MINT),
                Outcome::Failed => ("✕", RED),
                Outcome::Detached => ("◌", MUTED),
                Outcome::Pending if self.reconnecting.is_some() => (pulse(self.tick), AMBER),
                Outcome::Pending => (pulse(self.tick), color),
            };
            card = card.title(
                Line::from(vec![
                    " Bambu Lab P1S ".fg(MUTED),
                    format!("{dot} ").fg(dot_color),
                ])
                .right_aligned(),
            );
        }
        let body = card.inner(area);
        frame.render_widget(card, area);

        let [job_row, _, gauge, metrics, steps, detail, foot] =
            Layout::vertical([Constraint::Length(1); 7]).areas(body);
        let badge = if self.is_live() {
            format!(" {} {state} ", spinner(self.tick))
        } else if self.outcome == Outcome::Done && self.status.state == "FINISH" {
            format!(" ✦ {state} ")
        } else {
            format!(" {state} ")
        };
        let badge_width = badge.chars().count().min(24) as u16;
        let [job_area, badge_area] =
            Layout::horizontal([Constraint::Min(0), Constraint::Length(badge_width)])
                .areas(job_row);
        let job_line = if job.is_empty() && self.status.state == "IDLE" {
            Line::from("No active print".fg(MUTED))
        } else {
            Line::from(job.bold())
        };
        frame.render_widget(job_line, job_area);
        frame.render_widget(Line::from(badge.fg(PANEL).bg(color).bold()), badge_area);

        self.draw_progress(frame, gauge, color);
        frame.render_widget(Line::from(self.metrics()), metrics);
        if self.file.is_some() {
            frame.render_widget(self.steps(color), steps);
        } else if self.status.state == "IDLE" {
            frame.render_widget(Line::from("CONJURE ATOMS FROM BYTES".fg(DIM)), steps);
        }

        let (hint_text, hint_color) = self.detail_message();
        frame.render_widget(Line::from(hint_text.fg(hint_color)), detail);

        if self.outcome == Outcome::Pending {
            frame.render_widget(
                Line::from(vec!["Ctrl-C".fg(CYAN), "  detach".fg(MUTED)]).right_aligned(),
                foot,
            );
        }
    }

    fn detail_message(&self) -> (&str, Color) {
        if let Some(msg) = self.reconnecting.as_deref() {
            return (msg, AMBER);
        }
        match self.outcome {
            Outcome::Detached => return ("Detached — the P1S keeps humming on its own.", MUTED),
            Outcome::Done if self.status.state == "FINISH" => {
                return ("✦ Atoms conjured successfully!", MINT);
            }
            Outcome::Done if self.status.state == "IDLE" => {
                return (
                    "Plate is cool and quiet. Ready to conjure something new.",
                    MUTED,
                );
            }
            Outcome::Failed => return ("", RED),
            Outcome::Done => return ("", MUTED),
            Outcome::Pending => (),
        }
        let msg = match self.phase {
            Phase::Package => "Sealing toolpaths into a P1S-ready 3MF…",
            Phase::Connect if self.file.is_some() => "Knocking on the P1S & checking the plate…",
            Phase::Connect => "Tuning into the P1S telemetry stream…",
            Phase::Upload
                if self
                    .transfer
                    .is_some_and(|(sent, total)| total > 0 && sent == total) =>
            {
                "Verifying upload & build plate clearance…"
            }
            Phase::Upload => "Beaming bytes across FTPS…",
            Phase::Start => "Handing the baton to the P1S…",
            Phase::Follow => match self.status.state.as_str() {
                "PREPARE" => "Heating up & probing the plate — atoms imminent…",
                "PAUSE" => "Holding the nozzle — awaiting your signal",
                "RUNNING" => match (self.status.layer, self.status.percent) {
                    (Some(0..=1), _) => "First layer — hold your breath…",
                    (_, Some(p)) if p >= 85 => "Home stretch — almost solid matter",
                    (_, Some(p)) if p >= 25 => "Steadily turning filament into matter…",
                    _ => "Conjuring atoms from bytes…",
                },
                "IDLE" => "Plate is cool and quiet. Ready to conjure something new.",
                _ => "",
            },
        };
        (msg, MUTED)
    }

    fn draw_progress(&self, frame: &mut Frame<'_>, area: Rect, color: Color) {
        if let Some((amount, total)) = self.progress() {
            let label = if self.phase == Phase::Upload {
                format!("{} / {}", format_bytes(amount), format_bytes(total))
            } else {
                format!("{amount:>3}%")
            };
            frame.render_widget(
                LineGauge::default()
                    .label(label.fg(color).bold())
                    .ratio(amount.min(total) as f64 / total as f64)
                    .filled_symbol("━")
                    .unfilled_symbol("┄")
                    .filled_style(color)
                    .unfilled_style(BORDER),
                area,
            );
            return;
        }
        if self.is_live() && area.width >= 10 {
            self.draw_activity_bar(frame, area, color);
        }
    }

    fn draw_activity_bar(&self, frame: &mut Frame<'_>, area: Rect, color: Color) {
        let width = area.width as usize;
        let pulse_len = (width / 5).clamp(4, 10);
        let travel = width.saturating_sub(pulse_len).max(1);
        let period = travel * 2;
        let pos = (self.tick as usize) % period;
        let start = if pos <= travel { pos } else { period - pos };
        let end = (start + pulse_len).min(width);
        let spans = vec![
            "┄".repeat(start).fg(BORDER),
            "━".repeat(end.saturating_sub(start)).fg(color),
            "┄".repeat(width.saturating_sub(end)).fg(BORDER),
        ];
        frame.render_widget(Line::from(spans), area);
    }

    fn progress(&self) -> Option<(u64, u64)> {
        match self.phase {
            Phase::Upload => self.transfer.filter(|(_, total)| *total > 0),
            Phase::Follow if self.status.state != "IDLE" => {
                self.status.percent.map(|p| (p.min(100), 100))
            }
            _ => None,
        }
    }

    fn metrics(&self) -> Vec<Span<'static>> {
        let mut metrics = Vec::new();
        if self.status.state != "IDLE" {
            if let Some(layer) = self.status.layer {
                metrics.push("Layer ".fg(MUTED));
                let layer = match self.status.layers {
                    Some(total) => format!("{layer}/{total}"),
                    None => layer.to_string(),
                };
                metrics.push(layer.into());
            }
            if let Some(minutes) = self.status.remaining {
                if !metrics.is_empty() {
                    metrics.push("   ·   ".fg(MUTED));
                }
                let time = if minutes < 60 {
                    format!("{minutes}m")
                } else {
                    format!("{}h {:02}m", minutes / 60, minutes % 60)
                };
                metrics.extend([time.into(), " left".fg(MUTED)]);
            }
            if let Some(noz) = self.status.nozzle_temp {
                if !metrics.is_empty() {
                    metrics.push("   ·   ".fg(MUTED));
                }
                metrics.push("Noz ".fg(MUTED));
                let temp_color = if noz >= 150 { CORAL } else { TEXT };
                let label = match self.status.nozzle_target.filter(|&t| t > 0) {
                    Some(t) => format!("{noz}°/{t}°"),
                    None => format!("{noz}°"),
                };
                metrics.push(label.fg(temp_color));
            }
            if let Some(bed) = self.status.bed_temp {
                if !metrics.is_empty() {
                    metrics.push("  ".into());
                }
                metrics.push("Bed ".fg(MUTED));
                let temp_color = if bed >= 45 { AMBER } else { TEXT };
                let label = match self.status.bed_target.filter(|&t| t > 0) {
                    Some(t) => format!("{bed}°/{t}°"),
                    None => format!("{bed}°"),
                };
                metrics.push(label.fg(temp_color));
            }
            if let Some(error) = self.status.error.filter(|n| *n != 0) {
                if !metrics.is_empty() {
                    metrics.push("   ·   ".fg(MUTED));
                }
                metrics.push(format!("Error {error:#010x}").fg(RED));
            }
        }
        metrics
    }

    fn steps(&self, color: Color) -> Line<'static> {
        let mut spans = Vec::new();
        let current = if self.phase == Phase::Connect {
            Phase::Package
        } else {
            self.phase
        };
        for (phase, name) in [
            (Phase::Package, "Package"),
            (Phase::Upload, "Upload"),
            (Phase::Start, "Start"),
            (Phase::Follow, "Print"),
        ] {
            if !spans.is_empty() {
                spans.push(" ── ".fg(BORDER));
            }
            if phase < current || self.outcome == Outcome::Done {
                spans.push("✓ ".fg(MINT));
                spans.push(name.fg(MINT));
            } else if phase == current {
                let icon = if self.outcome == Outcome::Pending {
                    spinner(self.tick)
                } else if self.outcome == Outcome::Failed {
                    "✕"
                } else {
                    "◌"
                };
                spans.push(format!("{icon} ").fg(color).bold());
                spans.push(name.fg(color).bold());
            } else {
                spans.push("○ ".fg(DIM));
                spans.push(name.fg(MUTED));
            }
        }
        Line::from(spans)
    }
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use serde_json::json;

    use super::*;

    #[test]
    fn inline_tui_renders_all_phases_and_narrow_viewports() {
        let mut screen = Screen::new(Some(Path::new("benchy.gcode")));
        for (w, h) in [(100, 11), (60, 11), (32, 4)] {
            let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
            term.draw(|f| screen.draw(f)).unwrap();
        }

        let mut status = Status::default();
        status.update(&json!({
            "gcode_state": "RUNNING",
            "subtask_name": "benchy",
            "mc_percent": 42,
            "layer_num": 12,
            "total_layer_num": 60,
            "mc_remaining_time": 18,
            "nozzle_temper": 219.6,
            "nozzle_target_temper": 220.0,
            "bed_temper": 55.1,
            "bed_target_temper": 55.0
        }));
        screen.update(Update::Status(status));
        screen.tick = 5;

        let mut term = Terminal::new(TestBackend::new(96, 11)).unwrap();
        term.draw(|f| screen.draw(f)).unwrap();
        let text: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(text.contains("atom_slicer"));
        assert!(text.contains("PRINTING"));
        assert!(text.contains("Noz 220°/220°"));
        assert!(text.contains("Bed 55°/55°"));
        assert!(text.contains("12/60"));

        screen.status.state = "FINISH".into();
        screen.outcome = Outcome::Done;
        term.draw(|f| screen.draw(f)).unwrap();
        let done_text: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(done_text.contains("COMPLETE"));
        assert!(done_text.contains("Atoms conjured successfully"));
    }
}
