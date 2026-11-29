use std::sync::OnceLock;

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STRATA_NET_DEBUG") {
        Ok(v) => matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"),
        Err(_) => false,
    })
}

macro_rules! net_dbg {
    ($($arg:tt)*) => {
        if $crate::net::debug::enabled() {
            $crate::say!("net: {}", format!($($arg)*));
        }
    };
}

pub(crate) use net_dbg;
