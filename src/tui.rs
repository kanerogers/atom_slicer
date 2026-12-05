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

use crate::{Status, Update, run_job};

const PANEL: Color = Color::Rgb(20, 26, 34);
const BORDER: Color = Color::Rgb(57, 74, 91);
const TEXT: Color = Color::Rgb(226, 235, 244);
const MUTED: Color = Color::Rgb(148, 168, 190);
const CYAN: Color = Color::Rgb(102, 230, 252);
const MINT: Color = Color::Rgb(115, 236, 178);
const AMBER: Color = Color::Rgb(255, 208, 119);
const RED: Color = Color::Rgb(255, 135, 139);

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
            if redraw {
                terminal.draw(|frame| self.draw(frame))?;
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
                        terminal.draw(|frame| self.draw(frame))?;
                    }
                    _ => (),
                }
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
        let brand = format!(" atom_slicer / {mode} ");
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
            .border_style(BORDER)
            .style(Style::new().fg(TEXT).bg(PANEL))
            .title(brand.fg(CYAN).bold())
            .padding(Padding::horizontal(2));
        if area.width >= 44 {
            card = card.title(Line::from(" Bambu Lab P1S ".fg(MUTED)).right_aligned());
        }
        let body = card.inner(area);
        frame.render_widget(card, area);

        let [job_row, _, gauge, metrics, steps, detail, foot] =
            Layout::vertical([Constraint::Length(1); 7]).areas(body);
        let badge = format!(" {state} ");
        let [job_area, badge_area] = Layout::horizontal([
            Constraint::Min(0),
            Constraint::Length(badge.len().min(22) as u16),
        ])
        .areas(job_row);
        frame.render_widget(Line::from(job.bold()), job_area);
        frame.render_widget(Line::from(badge.fg(PANEL).bg(color).bold()), badge_area);

        self.draw_progress(frame, gauge, color);
        frame.render_widget(Line::from(self.metrics()), metrics);
        if self.file.is_some() {
            frame.render_widget(self.steps(color), steps);
        }
        let hint = match (self.phase, self.outcome == Outcome::Pending) {
            (Phase::Connect, true) if self.file.is_some() => "Checking printer availability",
            (Phase::Connect, true) => "Requesting the current job",
            (Phase::Start, true) => "Waiting for the printer to report this job",
            (Phase::Upload, true) if self.transfer.is_some_and(|(sent, total)| sent == total) => {
                "Verifying the upload and checking printer availability"
            }
            _ => "",
        };
        frame.render_widget(
            Line::from(self.reconnecting.as_deref().unwrap_or(hint).fg(MUTED)),
            detail,
        );
        if self.outcome == Outcome::Pending {
            frame.render_widget(Line::from("Ctrl-C  detach".fg(MUTED)).right_aligned(), foot);
        }
    }

    fn draw_progress(&self, frame: &mut Frame<'_>, area: Rect, color: Color) {
        let Some((amount, total)) = self.progress() else {
            return;
        };
        let label = if self.phase == Phase::Upload {
            format!("{} / {}", bytes(amount), bytes(total))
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
                spans.push(" ─ ".fg(BORDER));
            }
            spans.push(if phase < current || self.outcome == Outcome::Done {
                name.fg(MINT)
            } else if phase == current {
                name.fg(color).bold()
            } else {
                name.fg(MUTED)
            });
        }
        Line::from(spans)
    }
}

fn bytes(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MiB", n as f64 / f64::from(1 << 20))
    } else if n >= 1 << 10 {
        format!("{:.1} KiB", n as f64 / f64::from(1 << 10))
    } else {
        format!("{n} B")
    }
}
