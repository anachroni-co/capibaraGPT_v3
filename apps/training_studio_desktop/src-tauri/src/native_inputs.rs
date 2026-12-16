//! Native menu actions only. No WebView IPC or arbitrary command execution.
use std::{io::Write, path::PathBuf, process::{Command, Stdio}};

pub fn select(kind: &'static str) -> Result<(), String> {
    let paths = match kind {
        "document" => rfd::FileDialog::new().add_filter("UTF-8 text", &["txt"]).pick_files(),
        "model" => rfd::FileDialog::new().add_filter("SentencePiece", &["model"]).pick_file().map(|p|vec![p]),
        "wheelhouse" | "source" => rfd::FileDialog::new().pick_folder().map(|p|vec![p]),
        _ => return Err("Invalid selection".into()),
    };
    let Some(paths)=paths else { return Ok(()) };
    let python=PathBuf::from(std::env::var_os("CAPIBARA_DESKTOP_PYTHON").ok_or("Missing Python configuration")?);
    let repo=PathBuf::from(std::env::var_os("CAPIBARA_DESKTOP_REPO").ok_or("Missing repository configuration")?);
    if !python.is_absolute() || !python.is_file() || !repo.is_absolute() || !repo.is_dir() {
        return Err("Invalid trusted desktop configuration".into());
    }
    let names: Vec<&str>=paths.iter().map(|p|p.to_str().ok_or("Non-UTF8 path")).collect::<Result<_,_>>()?;
    let payload=serde_json::to_vec(&serde_json::json!({"kind":kind,"paths":names})).map_err(|_|"Invalid selection")?;
    let mut child=Command::new(python).current_dir(repo).args(["-m","services.training.native_input_cli"])
        .env_remove("CAPIBARA_TRAINING_TOKEN").env_remove("TRAINING_API_TOKEN")
        .env_remove("STUDIO_PASSWORD").env_remove("SECRET_KEY_BASE")
        .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null())
        .spawn().map_err(|_|"Registration could not start")?;
    let result=child.stdin.take().ok_or("Missing input pipe").and_then(|mut pipe|pipe.write_all(&payload).map_err(|_|"Registration input failed"));
    let status=child.wait().map_err(|_|"Registration failed")?;
    result?;
    if !status.success() { return Err("Selected files could not be registered".into()); }
    Ok(())
}
