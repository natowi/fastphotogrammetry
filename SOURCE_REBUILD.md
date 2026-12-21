# Rebuilding the release

This source archive corresponds to the binary archives from the same release. It includes the
locked Cargo dependencies in `vendor/` and a Cargo configuration that uses those sources offline.
The `rust-toolchain.toml` identifies the Rust toolchain used for the release. Install that
toolchain and the normal C toolchain for your platform, then run:

    cargo build --offline --locked --release --bin fast_incrementalSfM

The resulting executable is in `target/release/` (with an `.exe` extension on Windows). The
other two executables can be rebuilt in the same way using their binary names.

## Rebuilding with a modified rawloader

`fast_incrementalSfM` uses rawloader under the LGPL 2.1; its source and license are in the
`vendor/rawloader-<version>/` directory. To replace it with a modified copy, from the extracted
archive root:

1. Copy `vendor/rawloader-<version>` to `modified-rawloader` and edit the copy.
2. Add the following to the root `Cargo.toml`:

       [patch.crates-io]
       rawloader = { path = "modified-rawloader" }

3. Run `cargo update --offline -p rawloader` to update the lockfile for the local copy, then
   run `cargo build --offline --locked --release --bin fast_incrementalSfM`.

The rebuilt executable incorporates your modified rawloader. You may modify the work for your
own use and reverse engineer it to debug those modifications, subject to the applicable licenses.
