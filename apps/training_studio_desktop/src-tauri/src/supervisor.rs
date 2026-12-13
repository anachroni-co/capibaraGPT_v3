//! Development supervisor. Only starts explicitly configured trusted local programs.
use std::{
    env, io, net::{TcpListener, TcpStream}, path::PathBuf,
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
    path.canonicalize()
}

fn require_free(port: u16) -> io::Result<()> {
    let _listener = TcpListener::bind(("127.0.0.1", port))?;
    Ok(())
}

pub struct Services {
    children: Vec<Child>,
}

impl Services {
    pub fn start() -> io::Result<Self> {
        let repo = trusted_path("CAPIBARA_DESKTOP_REPO", true)?;
        let python = trusted_path("CAPIBARA_DESKTOP_PYTHON", false)?;
        let mix = trusted_path("CAPIBARA_DESKTOP_MIX", false)?;
        let profile = trusted_path("CAPIBARA_TRAINING_PROFILE", false)?;
        for (name, minimum) in [("CAPIBARA_TRAINING_TOKEN",32), ("STUDIO_PASSWORD",32), ("SECRET_KEY_BASE",64)] {
            if env::var(name).map(|v| v.len() < minimum).unwrap_or(true) {
                return Err(invalid("Local service credentials are missing or too short"));
            }
        }
        let mut services = Self { children: Vec::new() };
        require_free(8890)?;
        require_free(4001)?;
        let token = env::var("CAPIBARA_TRAINING_TOKEN").map_err(|_| invalid("Missing API credential"))?;
        let mut api = Command::new(python);
        api.current_dir(&repo).args(["-m","uvicorn","services.training.app:app_factory","--factory","--host","127.0.0.1","--port","8890","--workers","1"])
            .env("CAPIBARA_TRAINING_PROFILE",profile)
            .env_remove("STUDIO_PASSWORD").env_remove("SECRET_KEY_BASE");
        services.spawn(api)?;
        services.wait_listener(8890)?;
        let mut phoenix = Command::new(mix);
        phoenix.current_dir(repo.join("apps/training_studio")).args(["phx.server"])
            .env("MIX_ENV","dev").env("PHX_SERVER","true")
            .env("TRAINING_API_TOKEN",token)
            .env("TRAINING_API_URL","http://127.0.0.1:8890")
            .env_remove("CAPIBARA_TRAINING_TOKEN");
        services.spawn(phoenix)?;
        services.wait_listener(4001)?;
        Ok(services)
    }

    fn spawn(&mut self, mut command: Command) -> io::Result<()> {
        self.children.push(command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?);
        Ok(())
    }

    fn wait_listener(&mut self, port: u16) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            for child in &mut self.children {
                if child.try_wait()?.is_some() {
                    return Err(io::Error::other("Local service exited during startup"));
                }
            }
            if TcpStream::connect_timeout(&([127,0,0,1],port).into(),Duration::from_millis(200)).is_ok() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(io::ErrorKind::TimedOut,"Local service readiness timeout"));
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn stop(&mut self) {
        for child in self.children.iter_mut().rev() {
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill();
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
        let mut supervisor=Services { children: Vec::new() };
        supervisor.stop();
        supervisor.stop();
    }
}
