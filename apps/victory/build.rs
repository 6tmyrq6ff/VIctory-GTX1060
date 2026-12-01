fn main() {
    if std::env::var_os("CARGO_FEATURE_AGILITY").is_some()
        && std::env::var("TARGET").as_deref() == Ok("x86_64-pc-windows-msvc")
    {
        println!("cargo::rustc-link-arg-bin=victory=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo::rustc-link-arg-bin=victory=/EXPORT:D3D12SDKPath,DATA");
    }
}
