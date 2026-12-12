use std::fmt::{self, Display};

use serde_json::Value;

#[derive(Clone, Default, PartialEq, Eq)]
pub struct Status {
    pub state: String,
    name: String,
    file: String,
    pub percent: Option<u64>,
    pub layer: Option<u64>,
    pub layers: Option<u64>,
    pub remaining: Option<u64>,
    pub error: Option<u64>,
    pub nozzle_temp: Option<i32>,
    pub nozzle_target: Option<i32>,
    pub bed_temp: Option<i32>,
    pub bed_target: Option<i32>,
}

impl Status {
    pub fn update(&mut self, print: &Value) {
        let previous_job = self.job().to_owned();
        for (key, field) in [
            ("subtask_name", &mut self.name),
            ("gcode_file", &mut self.file),
        ] {
            if let Some(value) = print[key].as_str() {
                value.clone_into(field);
            }
        }
        if let Some(state) = print["gcode_state"].as_str() {
            state.clone_into(&mut self.state);
        } else if self.job() != previous_job && self.available() {
            // The next job's name can arrive while the last FINISH is still
            // cached. Only a fresh state can give the new job an outcome.
            self.state.clear();
        }
        for (key, field) in [
            ("mc_percent", &mut self.percent),
            ("layer_num", &mut self.layer),
            ("total_layer_num", &mut self.layers),
            ("mc_remaining_time", &mut self.remaining),
            ("print_error", &mut self.error),
        ] {
            if let Some(value) = print.get(key) {
                *field = value.as_u64().or_else(|| value.as_str()?.parse().ok());
            }
        }
        for (key, field) in [
            ("nozzle_temper", &mut self.nozzle_temp),
            ("nozzle_target_temper", &mut self.nozzle_target),
            ("bed_temper", &mut self.bed_temp),
            ("bed_target_temper", &mut self.bed_target),
        ] {
            if let Some(value) = print.get(key) {
                *field = value
                    .as_f64()
                    .or_else(|| value.as_str()?.parse::<f64>().ok())
                    .filter(|t| t.is_finite())
                    .map(|t| t.round() as i32);
            }
        }
    }

    pub fn job(&self) -> &str {
        if self.name.is_empty() {
            self.file.rsplit('/').next().unwrap_or_default()
        } else {
            &self.name
        }
    }

    pub fn matches(&self, expected: &str) -> bool {
        fn stem(s: &str) -> &str {
            s.strip_suffix(".gcode.3mf").unwrap_or(s)
        }
        !expected.is_empty() && stem(self.job()) == stem(expected)
    }

    pub fn available(&self) -> bool {
        matches!(self.state.as_str(), "IDLE" | "FINISH" | "FAILED")
    }

    pub fn active(&self) -> bool {
        matches!(
            self.state.as_str(),
            "PREPARE" | "SLICING" | "RUNNING" | "PAUSE"
        )
    }

    pub fn terminal(&self) -> bool {
        matches!(self.state.as_str(), "FINISH" | "FAILED")
    }
}

impl Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.state)?;
        if !self.job().is_empty() {
            write!(f, "  {}", self.job())?;
        }
        if let Some(n) = self.percent {
            write!(f, "  {n}%")?;
        }
        if let Some(n) = self.layer {
            write!(f, "  layer {n}")?;
            if let Some(total) = self.layers {
                write!(f, "/{total}")?;
            }
        }
        if let Some(n) = self.remaining {
            write!(f, "  {n} min left")?;
        }
        if let Some(n) = self.error.filter(|n| *n != 0) {
            write!(f, "  error {n:#010x}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn partial_reports_preserve_job_and_progress() {
        let mut status = Status::default();
        status.update(&json!({"gcode_state":"RUNNING", "gcode_file":"/sdcard/part.gcode.3mf", "mc_percent":19}));
        status.update(&json!({"layer_num":"7", "total_layer_num":32}));
        assert!(status.matches("part.gcode.3mf"));
        assert!(status.active());
        assert_eq!(
            status.to_string(),
            "RUNNING  part.gcode.3mf  19%  layer 7/32"
        );
    }

    #[test]
    fn new_job_does_not_inherit_the_previous_finish_or_filename() {
        let mut status = Status::default();
        status.update(&json!({"gcode_state":"FINISH", "gcode_file":"old.gcode.3mf"}));
        status.update(&json!({"subtask_name":"new"}));
        assert!(status.matches("new.gcode.3mf"));
        assert!(!status.matches("old.gcode.3mf"));
        assert!(!status.terminal());
        status.update(&json!({"gcode_state":"FAILED"}));
        assert!(status.terminal());
    }
}
