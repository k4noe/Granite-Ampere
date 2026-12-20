//! Granite-Basalt TUI — Rust port (Phase A2).

mod app;
mod config;
mod tools;

use app::{App, CliArgs};
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use std::io;
use std::time::Duration;

const HELP: &str = "usage: granite-basalt-tui [-h] [--theme THEME] [--base-url BASE_URL]\n\
                         [--api-key API_KEY] [--model MODEL] [--engine ENGINE] [--fresh]\n\
                         [--version] [model_path]\n\
\n\
positional arguments:\n\
  model_path           optional local .basalt model to launch\n\
\n\
options:\n\
  -h, --help           show this help message and exit\n\
  --theme THEME        theme name or random\n\
  --base-url BASE_URL  initial OpenAI-compatible base URL\n\
  --api-key API_KEY    API key for --base-url\n\
  --model MODEL        initial model id\n\
  --engine ENGINE      path to basalt.exe\n\
  --fresh              start with a clean window (always on; kept for compatibility)\n\
  --version            show program's version number and exit\n";

fn parse_args(argv: &[String]) -> Result<CliArgs, String> {
    let mut out = CliArgs {
        model_path: None, theme: None, base_url: None, api_key: String::new(),
        model: None, engine: None,
    };
    let mut i = 0usize;
    while i < argv.len() {
        let a = &argv[i];
        let val = |i: &mut usize, name: &str| -> Result<String, String> {
            if *i + 1 >= argv.len() {
                return Err(format!("argument {name}: expected one argument"));
            }
            *i += 1;
            Ok(argv[*i].clone())
        };
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--version" => {
                println!("{} {}", config::APP_NAME, config::APP_VERSION);
                std::process::exit(0);
            }
            "--theme" => out.theme = Some(val(&mut i, "--theme")?),
            "--base-url" => out.base_url = Some(val(&mut i, "--base-url")?),
            "--api-key" => out.api_key = val(&mut i, "--api-key")?,
            "--model" => out.model = Some(val(&mut i, "--model")?),
            "--engine" => out.engine = Some(val(&mut i, "--engine")?),
            "--fresh" => {}
            s if s.starts_with("--theme=") => out.theme = Some(s[8..].to_string()),
            s if s.starts_with("--base-url=") => out.base_url = Some(s[11..].to_string()),
            s if s.starts_with("--api-key=") => out.api_key = s[10..].to_string(),
            s if s.starts_with("--model=") => out.model = Some(s[8..].to_string()),
            s if s.starts_with("--engine=") => out.engine = Some(s[9..].to_string()),
            s if s.starts_with('-') => return Err(format!("unrecognized arguments: {s}")),
            _ => {
                if out.model_path.is_some() {
                    return Err(format!("unrecognized arguments: {a}"));
                }
                out.model_path = Some(a.clone());
            }
        }
        i += 1;
    }
    Ok(out)
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("granite-basalt-tui: error: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("granite-basalt-tui: {e}");
        std::process::exit(1);
    }
}

fn run(args: CliArgs) -> io::Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut app = App::new(args);
    app.start();
    let result = (|| -> io::Result<()> {
        loop {
            app.drain_events();
            app.tick();
            terminal.draw(|f| app.render(f))?;
            if event::poll(Duration::from_millis(25))? {
                let ev = event::read()?;
                match ev {
                    Event::Key(k) if k.kind == KeyEventKind::Press || k.kind == KeyEventKind::Repeat => {
                        app.handle_key(k);
                    }
                    Event::Resize(_, _) => {}
                    _ => {}
                }
            }
            if !app.running {
                break;
            }
        }
        Ok(())
    })();
    app.shutdown();
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    result
}
