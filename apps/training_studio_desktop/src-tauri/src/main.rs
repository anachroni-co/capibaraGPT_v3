#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod supervisor;
mod credentials;
mod native_inputs;
use std::sync::Mutex;
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

const STUDIO_URL: &str = "http://127.0.0.1:4001/";

fn permitted_navigation(url: &tauri::Url) -> bool {
    url.scheme() == "http"
        && url.host_str() == Some("127.0.0.1")
        && url.port_or_known_default() == Some(4001)
        && url.username().is_empty()
        && url.password().is_none()
}

fn main() {
    let supervised = std::env::var("CAPIBARA_DESKTOP_SUPERVISED").as_deref() == Ok("1");
    let services = if supervised { Some(supervisor::Services::start().expect("Local services failed to start")) } else { None };
    tauri::Builder::default()
        .manage(Mutex::new(services))
        .setup(move |app| {
            if supervised {
                let documents=tauri::menu::MenuItem::with_id(app,"import_documents","Importar documentos TXT",true,None::<&str>)?;
                let model=tauri::menu::MenuItem::with_id(app,"import_model","Importar SentencePiece",true,None::<&str>)?;
                let submenu=tauri::menu::Submenu::with_items(app,"Datasets",true,&[&documents,&model])?;
                let wheelhouse=tauri::menu::MenuItem::with_id(app,"import_wheelhouse","Seleccionar wheelhouse",true,None::<&str>)?;
                let source=tauri::menu::MenuItem::with_id(app,"import_source","Seleccionar repositorio Git",true,None::<&str>)?;
                let runtime=tauri::menu::Submenu::with_items(app,"Runtime y código",true,&[&wheelhouse,&source])?;
                app.set_menu(tauri::menu::Menu::with_items(app,&[&submenu,&runtime])?)?;
            }
            let url = STUDIO_URL.parse()?;
            WebviewWindowBuilder::new(app, "studio", WebviewUrl::External(url))
                .title("Capibara Training Studio")
                .inner_size(1280.0, 850.0)
                .min_inner_size(800.0, 600.0)
                .on_navigation(permitted_navigation)
                .on_new_window(|_, _| tauri::webview::NewWindowResponse::Deny)
                .build()?;
            let handle=app.handle().clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let state=handle.state::<Mutex<Option<supervisor::Services>>>();
                match state.lock() {
                    Ok(mut guard) => match guard.as_mut() {
                        Some(services) => services.poll_worker(),
                        None => break,
                    },
                    Err(_) => break,
                };
            });
            Ok(())
        })
        .on_menu_event(|app,event| {
            let kind=match event.id().as_ref() {
                "import_documents"=>"document",
                "import_model"=>"model",
                "import_wheelhouse"=>"wheelhouse",
                "import_source"=>"source",
                _=>return,
            };
            // Native menu is the authorization boundary, not the remote WebView.
            let state=app.state::<Mutex<Option<supervisor::Services>>>();
            if !matches!(state.lock().as_deref(),Ok(Some(_))) { return; }
            std::thread::spawn(move || {
                let message=match native_inputs::select(kind) {
                    Ok(())=>"Selección finalizada. Actualiza entradas autorizadas en Phoenix.".to_string(),
                    Err(e)=>e,
                };
                rfd::MessageDialog::new().set_title("Training Studio").set_description(&message).show();
            });
        })
        .on_window_event(|window,event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let state=window.state::<Mutex<Option<supervisor::Services>>>();
                match state.lock() {
                    Ok(mut guard) => {
                        if let Some(services)=guard.as_mut() {
                            if !services.can_exit() { api.prevent_close(); }
                        }
                    }
                    Err(_) => api.prevent_close(),
                };
            }
        })
        .build(tauri::generate_context!())
        .expect("Training Studio desktop failed")
        .run(|app, event| {
            if let tauri::RunEvent::ExitRequested { api, .. } = &event {
                if let Ok(mut state)=app.state::<Mutex<Option<supervisor::Services>>>().lock() {
                    if let Some(services)=state.as_mut() {
                        if !services.can_exit() { api.prevent_exit(); }
                    }
                } else { api.prevent_exit(); }
            }
            if let tauri::RunEvent::Exit = event {
                if let Ok(mut services) = app.state::<Mutex<Option<supervisor::Services>>>().lock() {
                    services.take();
                }
            }
        });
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
