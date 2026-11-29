macro_rules! net_dbg {
    ($($arg:tt)*) => {
        ::tracing::debug!(target: "strata::net", "{}", format!($($arg)*))
    };
}

pub(crate) use net_dbg;

pub fn enabled() -> bool {
    ::tracing::enabled!(target: "strata::net", ::tracing::Level::DEBUG)
}
