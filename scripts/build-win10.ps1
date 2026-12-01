# Build a portable x64 runner with the matching DirectX 12 Agility runtime.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$triple = 'x86_64-pc-windows-msvc'
$sdk = Join-Path $root "target\$triple\win10\D3D12"
$version = '1.615.1'
$package = "microsoft.direct3d.d3d12.$version.nupkg"

Push-Location -LiteralPath $root
try {
    if (!(Test-Path -LiteralPath "$sdk\D3D12Core.dll" -PathType Leaf)) {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $download = [IO.Path]::GetTempFileName()
        try {
            Write-Host "Fetching Microsoft Direct3D 12 Agility SDK $version..."
            $uri = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/$version/$package"
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $download
            $archive = [IO.Compression.ZipFile]::OpenRead($download)
            try {
                [IO.Directory]::CreateDirectory($sdk) | Out-Null
                foreach ($name in 'd3d12SDKLayers.dll', 'D3D12Core.dll') {
                    $entry = $archive.Entries | Where-Object FullName -eq "build/native/bin/x64/$name"
                    if (!$entry) { throw "The SDK package is missing $name." }
                    $staged = Join-Path $sdk ([Guid]::NewGuid().ToString())
                    try {
                        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $staged)
                        Move-Item -LiteralPath $staged -Destination "$sdk\$name" -Force
                    } finally {
                        if (Test-Path -LiteralPath $staged) { Remove-Item -LiteralPath $staged }
                    }
                }
            } finally { $archive.Dispose() }
        } finally { Remove-Item -LiteralPath $download }
    }
    if ((Get-Item -LiteralPath "$sdk\D3D12Core.dll").VersionInfo.FileMinorPart -ne 615) {
        throw "The Windows 10 runner requires the x64 Agility SDK 615 D3D12Core.dll in $sdk."
    }
    cargo build --locked -p victory --profile win10 --features agility --target $triple --target-dir target
    if ($LASTEXITCODE -ne 0) { throw "Building the Windows 10 runner failed (cargo exit $LASTEXITCODE)." }
} finally { Pop-Location }
