//! Development supervisor. Only starts explicitly configured trusted local programs.
use std::{
    env, io, net::TcpListener, path::PathBuf,
    process::{Child, Command, Stdio}, thread, time::{Duration, Instant},
};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn trusted_path(name: &str, directory: bool) -> io::Result<PathBuf> {
    let path = PathBuf::from(env::var_os(name).ok_or_else(|| invalid("Missing supervisor configuration"))?);
    if !path.is_absolute() || (if directory { !path.is_dir() } else { !path.is_file() }) {
        return Err(invalid("Expected an absolute trusted local path"));
    }
    if directory { path.canonicalize() } else { Ok(path) }
}

fn require_free(port: u16) -> io::Result<()> {
    let _listener = TcpListener::bind(("127.0.0.1", port))?;
    Ok(())
}

pub struct Services {
    children: Vec<Child>,
    _instance: Option<std::fs::File>,
    worker: Option<Child>,
    worker_config: Option<(PathBuf,PathBuf,PathBuf)>,
    worker_paused: bool,
    next_poll: Instant,
}

impl Services {
    pub fn start() -> io::Result<Self> {
        let repo = trusted_path("CAPIBARA_DESKTOP_REPO", true)?;
        let python = trusted_path("CAPIBARA_DESKTOP_PYTHON", false)?;
        let release_mode=env::var("CAPIBARA_DESKTOP_RELEASE").as_deref()==Ok("1");
        let launcher=trusted_path(if release_mode {"CAPIBARA_DESKTOP_PHOENIX"} else {"CAPIBARA_DESKTOP_MIX"},false)?;
        let profile = trusted_path("CAPIBARA_TRAINING_PROFILE", false)?;
        let credentials=crate::credentials::Credentials::load()?;
        // Use the canonical trusted deployment profile's directory for the lock.
        let lock_path = profile.parent().ok_or_else(|| invalid("Invalid profile directory"))?.join(".training-studio-desktop.lock");
        let mut options = std::fs::OpenOptions::new();
        options.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        let lock = options.open(lock_path)?;
        fs2::FileExt::try_lock_exclusive(&lock).map_err(|_| invalid("Desktop instance already active"))?;
        let mut random = [0u8;32];
        getrandom::fill(&mut random).map_err(|_| invalid("System random unavailable"))?;
        let nonce: String = random.iter().map(|b| format!("{b:02x}")).collect();
        let client = reqwest::blocking::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(2)).build().map_err(|_| invalid("Cannot initialize local HTTP client"))?;
        let password=credentials.operator_password;
        let mut services = Self { children: Vec::new(), _instance: Some(lock), worker: None,
            worker_config: if env::var("CAPIBARA_DESKTOP_WORKERS").as_deref()==Ok("1") { Some((python.clone(),repo.clone(),profile.clone())) } else { None },
            worker_paused: false, next_poll: Instant::now() };
        require_free(8890)?;
        require_free(4001)?;
        let token=credentials.api_token;
        let mut api = Command::new(python);
        api.current_dir(&repo).args(["-m","uvicorn","services.training.app:app_factory","--factory","--host","127.0.0.1","--port","8890","--workers","1"])
            .env("CAPIBARA_TRAINING_PROFILE",profile)
            .env("CAPIBARA_TRAINING_TOKEN",&token)
            .env_remove("TRAINING_API_TOKEN")
            .env("CAPIBARA_DESKTOP_NONCE",&nonce)
            .env_remove("STUDIO_PASSWORD").env_remove("SECRET_KEY_BASE");
        services.spawn(api)?;
        services.wait_ready(&client,8890,&token,false,&nonce)?;
        let mut phoenix = Command::new(launcher);
        if release_mode {
            phoenix.current_dir(&repo).arg("start").env_remove("MIX_ENV");
        } else {
            phoenix.current_dir(repo.join("apps/training_studio")).arg("phx.server").env("MIX_ENV","dev");
        }
        phoenix.env("PHX_SERVER","true")
            .env("TRAINING_API_TOKEN",token)
            .env("STUDIO_PASSWORD",&password)
            .env("SECRET_KEY_BASE",credentials.session_key)
            .env("CAPIBARA_DESKTOP_NONCE",&nonce)
            .env("TRAINING_API_URL","http://127.0.0.1:8890")
            .env_remove("CAPIBARA_TRAINING_TOKEN");
        services.spawn(phoenix)?;
        services.wait_ready(&client,4001,&password,true,&nonce)?;
        Ok(services)
    }

    fn spawn(&mut self, mut command: Command) -> io::Result<()> {
        self.children.push(command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?);
        Ok(())
    }

    fn wait_ready(&mut self, client: &reqwest::blocking::Client, port: u16, credential: &str, phoenix: bool, nonce: &str) -> io::Result<()> {
        let expected = format!("capibara-{}:{nonce}", if phoenix {"phoenix"} else {"api"});
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            for child in &mut self.children {
                if child.try_wait()?.is_some() {
                    return Err(io::Error::other("Local service exited during startup"));
                }
            }
            let request = client.get(format!("http://127.0.0.1:{port}/desktop/ready"));
            let request = if phoenix { request.basic_auth("operator",Some(credential)) } else { request.bearer_auth(credential) };
            if let Ok(response) = request.send() {
                if response.status().as_u16()==200 && response.content_length()==Some(expected.len() as u64) {
                    if response.text().ok().as_deref()==Some(expected.as_str()) {
                        return Ok(());
                    }
                }
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(io::ErrorKind::TimedOut,"Local service readiness timeout"));
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn poll_worker(&mut self) {
        if let Some(worker)=self.worker.as_mut() {
            match worker.try_wait() {
                Ok(Some(status)) => {
                    self.worker.take();
                    if !status.success() { self.worker_paused=true; }
                    self.next_poll=Instant::now()+Duration::from_secs(3);
                }
                Ok(None) => return,
                Err(_) => { self.worker_paused=true; return; }
            }
        }
        if self.worker_paused || Instant::now()<self.next_poll { return; }
        if self.children.iter_mut().any(|c| !matches!(c.try_wait(),Ok(None))) {
            self.worker_paused=true;
            return;
        }
        if let Some((python,repo,profile))=&self.worker_config {
            match Command::new(python).current_dir(repo)
                .args(["-m","services.training.local_dispatcher"])
                .env("CAPIBARA_TRAINING_PROFILE",profile)
                .env_remove("CAPIBARA_TRAINING_TOKEN").env_remove("TRAINING_API_TOKEN")
                .env_remove("STUDIO_PASSWORD").env_remove("SECRET_KEY_BASE")
                .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
                Ok(child) => self.worker=Some(child),
                Err(_) => self.worker_paused=true,
            }
        }
    }

    pub fn can_exit(&mut self) -> bool {
        self.worker_paused=true;
        match self.worker.as_mut().map(|w| w.try_wait()) {
            None | Some(Ok(Some(_))) => { self.worker.take(); true }
            _ => false,
        }
    }

    pub fn stop(&mut self) {
        for child in self.children.iter_mut().rev() {
            if matches!(child.try_wait(), Ok(None)) {
                #[cfg(unix)]
                {
                    // Only signal our unreaped direct child, never a scheduler job.
                    unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM); }
                    let deadline = Instant::now()+Duration::from_secs(5);
                    while Instant::now()<deadline {
                        if !matches!(child.try_wait(),Ok(None)) { break; }
                        thread::sleep(Duration::from_millis(100));
                    }
                }
                if matches!(child.try_wait(),Ok(None)) { let _=child.kill(); }
            }
            let _ = child.wait();
        }
        self.children.clear();
    }
}

impl Drop for Services {
    fn drop(&mut self) { self.stop(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_occupied_port() {
        let listener=TcpListener::bind(("127.0.0.1",0)).unwrap();
        assert!(require_free(listener.local_addr().unwrap().port()).is_err());
    }
    #[test]
    fn empty_supervisor_stop_is_idempotent() {
        let mut supervisor=Services { children: Vec::new(), _instance: None, worker: None, worker_config: None, worker_paused: false, next_poll: Instant::now() };
        supervisor.stop();
        supervisor.stop();
    }
}
