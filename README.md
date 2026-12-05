# hackerprinter

Upload P1S-ready G-code to the printer's SD card, start the print, and follow its progress from the terminal.

## Run

Select your LAN-connected P1S in Bambu Studio. Each command reads the selected printer's address and access code from Studio's saved settings. Printing requires an SD card and Developer Mode on firmware that provides it. Install with `cargo install --path . --locked` using Rust and the OpenSSL development libraries.

```sh
hackerprinter watch
hackerprinter print part.gcode
```

`print` expects a file already sliced for the P1S with its start and end G-code. This version uses a single plate and the external spool. It sends the bed-leveling option with the start request.

`watch` attaches to the current job and prints state, progress, layer, and remaining time as the printer reports them. It exits immediately on an idle printer. Ctrl-C detaches and the printer continues. A failed print or an uncertain outcome exits with a nonzero status.

## How a job reaches the printer

The CLI streams the input into `Metadata/plate_1.gcode` inside a temporary sliced project and writes the uppercase MD5 alongside it. The bundled template comes from a small block sliced with Bambu Studio 02.09.02.62 for a 0.4 mm P1S. Its thumbnail and static slicer estimates describe that block. The terminal displays the printer's live reports.

The CLI checks the printer state, uploads the archive under a unique name over implicit FTPS on port 990, and verifies the byte count with `SIZE`. It checks availability again before sending one MQTT `project_file` request on port 8883. Both TLS connections verify the printer serial against its certificate. The binary includes the public printer CA bundle from Bambu Studio.

The remote filename identifies the submitted job across incremental reports and reconnects. If the start request loses its connection, the CLI subscribes again and checks the printer. The uploaded project stays on the SD card. [P1S LAN protocol notes](https://github.com/mklod/bambu-bridge/blob/main/docs/protocol.md)
