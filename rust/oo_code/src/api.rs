//! The server's API, behind a trait so a session is checked without a server.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

pub type Answer = Result<Value, String>;

pub trait Api {
    fn get(&self, path: &str) -> Answer;
    fn post(&self, path: &str, body: Value) -> Answer;
    fn delete(&self, path: &str) -> Answer;
    /// The agent's events from now on, until the receiver is dropped.
    fn events(&self) -> Receiver<Value>;
}

pub struct Http {
    base: String,
    agent: ureq::Agent,
}

impl Http {
    pub fn new(base: &str, timeout: Duration) -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .max_redirects(0)
            .build();
        Self { base: base.trim_end_matches('/').to_string(), agent: config.into() }
    }

    fn read(&self, sent: Result<ureq::http::Response<ureq::Body>, ureq::Error>) -> Answer {
        let mut answer = sent.map_err(|why| match why {
            ureq::Error::Io(ref io) if io.kind() == std::io::ErrorKind::ConnectionRefused => format!(
                "Opti-Oignon is not started: nothing answers at {}. Open it from its icon or with scripts/launch.sh, \
                 type its passphrase if it asks for one, and try again once the page has opened.",
                self.base
            ),
            why => format!("cannot reach {}: {why}", self.base),
        })?;
        let status = answer.status().as_u16();
        let text = answer.body_mut().read_to_string().map_err(|why| why.to_string())?;
        let value: Value = serde_json::from_str(&text).unwrap_or(Value::String(text));
        if (200..300).contains(&status) {
            return Ok(value);
        }
        let detail = value.get("detail").cloned().unwrap_or(value);
        let said = detail.as_str().map_or_else(|| detail.to_string(), str::to_owned);
        Err(format!("HTTP {status}: {said}"))
    }
}

impl Api for Http {
    fn get(&self, path: &str) -> Answer {
        self.read(self.agent.get(format!("{}{path}", self.base)).call())
    }

    fn post(&self, path: &str, body: Value) -> Answer {
        self.read(self.agent.post(format!("{}{path}", self.base)).send_json(body))
    }

    fn delete(&self, path: &str) -> Answer {
        self.read(self.agent.delete(format!("{}{path}", self.base)).call())
    }

    fn events(&self) -> Receiver<Value> {
        let (send, receive) = channel();
        // Plain sockets alone: over https the steps are not followed live, and the run's state still is.
        let Some(place) = self.base.strip_prefix("http://").map(str::to_owned) else { return receive };
        let open = Arc::new(AtomicBool::new(false));
        let opened = open.clone();
        std::thread::spawn(move || {
            let address = if place.contains(':') { place.clone() } else { format!("{place}:80") };
            let joined = std::net::TcpStream::connect(&address).ok().and_then(|stream| {
                stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
                let url = format!("ws://{place}/api/agent/stream");
                let (socket, _) = tungstenite::client(url, stream).ok()?;
                socket.get_ref().set_read_timeout(None).ok()?;
                Some(socket)
            });
            opened.store(true, Ordering::Release);
            let Some(mut socket) = joined else { return };
            while let Ok(message) = socket.read() {
                let Some(event) = message.to_text().ok().and_then(event) else { continue };
                if send.send(event).is_err() {
                    return;
                }
            }
        });
        for _ in 0..500 {
            if open.load(Ordering::Acquire) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        receive
    }
}

/// An agent event as the server sends it, or None for a frame that is none.
pub fn event(raw: &str) -> Option<Value> {
    serde_json::from_str::<Value>(raw).ok().filter(|value| value.get("kind").is_some_and(Value::is_string))
}

/// `text` as one part of a url's path: every byte but the plain ones escaped, a slash kept.
pub fn in_path(text: &str) -> String {
    text.bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => (byte as char).to_string(),
            _ => format!("%{byte:02X}"),
        })
        .collect()
}
