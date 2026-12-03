# Operating the Python API Server Control Panel

## First start
1. Install (or unzip the portable package) and open **Python API Server**.
2. **Settings -> API Keys...** -> generate a key for each caller. It is copied to the clipboard once,
   stored in a restricted file under `%ProgramData%\PythonAPIServer\config\secrets\`, and never shown or logged
   again. Without a key a service answers **503** to everything (by design).
3. Provision models (see BUILD.md "What is NOT bundled"), then **Start All** on the *Services* tab.

## What the colours mean
Green = process alive **and** the API's health check answers. Yellow = starting. Blue = restarting.
Red = error or alive-but-unhealthy. Grey = stopped. The panel never trusts a PID alone.

## Modes
- **Manual** (default): the panel starts/stops the service. Closing the window keeps the panel in the tray;
  *Quit* asks whether to stop what it started.
- **Windows Service**: Settings -> *Windows Service mode* -> Install. One UAC prompt per action; the panel
  itself never runs elevated. The service runs without sign-in and restarts after a crash. Manual start is
  refused while the service runs (same instance lock), and the reverse.

## Network exposure
Default host is `127.0.0.1`. Choosing another host shows a warning: Windows Firewall must allow the port
explicitly (the panel never edits it), and traffic is plain HTTP, so put a TLS reverse proxy (see `deploy/nginx`)
in front outside a trusted LAN. Authentication is never disabled by the panel.

## Files
`logs\<service>\{app,error,access,startup,stderr}.log` rotate at 10 MB x 5. Credentials are masked before
they reach any file. `config\services.json` holds the (non-secret) configuration; a new service is a new entry
there (a bundled `role`, or your own `command` argument list) - no code change.

## Known limitations (Windows)
- OCR runs PDFium **in-process** (`FSA_OCR_PDF_ISOLATION=off`): the isolated PDF child polls pipes with
  `selectors`, which Windows does not support. A crashing PDF can therefore take the OCR service down;
  auto-restart recovers it. `RLIMIT_*` limits do not exist on Windows.
- WinSW repeats its last `onfailure` action: "max restart attempts" is not enforced in Windows Service mode.
- The panel cannot stop a service it did not start unless that service recorded itself (it does, via its state file).
