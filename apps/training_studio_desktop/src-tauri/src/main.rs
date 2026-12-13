#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::{WebviewUrl, WebviewWindowBuilder};

const STUDIO_URL: &str = "http://127.0.0.1:4001/";

fn permitted_navigation(url: &tauri::Url) -> bool {
    url.scheme() == "http"
        && url.host_str() == Some("127.0.0.1")
        && url.port_or_known_default() == Some(4001)
        && url.username().is_empty()
        && url.password().is_none()
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let url = STUDIO_URL.parse()?;
            WebviewWindowBuilder::new(app, "studio", WebviewUrl::External(url))
                .title("Capibara Training Studio")
                .inner_size(1280.0, 850.0)
                .min_inner_size(800.0, 600.0)
                .on_navigation(permitted_navigation)
                .on_new_window(|_, _| tauri::webview::NewWindowResponse::Deny)
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("Training Studio desktop failed");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loopback_only() {
        for url in [
            "https://127.0.0.1:4001/",
            "http://127.0.0.1:8890/",
            "http://localhost:4001/",
            "http://127.0.0.1.evil.example:4001/",
            "http://user:pass@127.0.0.1:4001/",
            "http://192.168.1.2:4001/",
            "file:///etc/passwd",
            "https://example.com/",
        ] {
            assert!(!permitted_navigation(&url.parse().unwrap()), "{url}");
        }
        assert!(permitted_navigation(&STUDIO_URL.parse().unwrap()));
        assert!(permitted_navigation(&"http://127.0.0.1:4001/?view=cpu".parse().unwrap()));
    }
}
