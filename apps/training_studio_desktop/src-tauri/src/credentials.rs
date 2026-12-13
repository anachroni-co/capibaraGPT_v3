//! Linux desktop credentials: ephemeral service keys, persistent operator password in Secret Service.
use std::{io,process::{Command,Stdio}};

fn error(message:&str)->io::Error { io::Error::other(message) }

pub fn random_hex(bytes:usize)->io::Result<String> {
    let mut random=vec![0u8;bytes];
    getrandom::fill(&mut random).map_err(|_|error("System random unavailable"))?;
    Ok(random.iter().map(|b|format!("{b:02x}")).collect())
}

pub struct Credentials {
    pub api_token:String,
    pub operator_password:String,
    pub session_key:String,
}

impl Credentials {
    pub fn load()->io::Result<Self> {
        let operator_password=match std::env::var("CAPIBARA_DESKTOP_CREDENTIALS").as_deref() {
            Ok("secret-service") => linux_password()?,
            Ok("environment") => {
                let password=std::env::var("STUDIO_PASSWORD").map_err(|_|error("Missing operator password"))?;
                validate_password(&password)?;
                password
            }
            _=>return Err(error("Select secret-service or environment credentials explicitly")),
        };
        Ok(Self {api_token:random_hex(32)?,operator_password,session_key:random_hex(64)?})
    }
}

fn validate_password(value:&str)->io::Result<()> {
    if value.len()<32 || value.len()>256 || !value.bytes().all(|b|b.is_ascii_graphic()) {
        return Err(error("Invalid operator credential"));
    }
    Ok(())
}

#[cfg(target_os="linux")]
fn linux_password()->io::Result<String> {
    // Fixed system executable, no shell and no secret in arguments.
    let binary="/usr/bin/secret-tool";
    let attributes=["application","io.anachroni.trainingstudio","credential","operator-v1"];
    let result=Command::new(binary).arg("lookup").args(attributes)
        .stdin(Stdio::null()).stderr(Stdio::null()).output()?;
    if result.status.success() {
        let password=String::from_utf8(result.stdout).map_err(|_|error("Invalid keyring response"))?;
        let password=password.trim_end_matches('\n').to_string();
        validate_password(&password)?;
        return Ok(password);
    }
    // A failed lookup is ambiguous (locked or missing). Never overwrite automatically.
    Err(error("Operator password unavailable in Secret Service; provision or unlock the keyring"))
}

#[cfg(not(target_os="linux"))]
fn linux_password()->io::Result<String> { Err(error("Secret Service mode requires Linux")) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ephemeral_keys_are_distinct() {
        let a=random_hex(32).unwrap();
        let b=random_hex(32).unwrap();
        assert_eq!(a.len(),64);
        assert_ne!(a,b);
        assert!(a.bytes().all(|b|b.is_ascii_hexdigit()));
    }
    #[test]
    fn invalid_password_rejected() {
        assert!(validate_password("short").is_err());
        assert!(validate_password(&("x".repeat(32)+"\n")).is_err());
        assert!(validate_password(&"x".repeat(32)).is_ok());
    }
}
