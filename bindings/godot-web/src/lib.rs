//! The Q-Core Godot extension as a WebAssembly side module.
//!
//! All classes and the entry point come from `qcore-godot`; this crate only links them with
//! the settings a Godot web export needs (`Cargo.toml`, `.cargo/config.toml` and
//! `rust-toolchain.toml` beside it).

#![forbid(unsafe_code)]

extern crate qcore_godot;
