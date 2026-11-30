<#
.SYNOPSIS
  Installs the latest weight-surgeon release on Windows x64.

.DESCRIPTION
  Downloads the portable ZIP and SHA256SUMS from GitHub, checks the ZIP's SHA-256, copies
  surgeon.exe, surgeon-gui.exe and the license files to %LOCALAPPDATA%\Programs\weight-surgeon
  and adds that folder to the user PATH. No administrator rights.

  $env:WS_VERSION = "0.2.0" installs that version instead of the latest; $env:WS_INSTALL_DIR
  changes the folder.

.EXAMPLE
  irm https://raw.githubusercontent.com/truekiwwy/LLM-Surgeon/main/install.ps1 | iex
#>
# A script block, so that `irm | iex` leaves no variable or preference in the caller's session.
& {
  $ErrorActionPreference = "Stop"
  # The progress bar makes Invoke-WebRequest several times slower on Windows PowerShell 5.1.
  $ProgressPreference = "SilentlyContinue"
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

  $repo = "truekiwwy/LLM-Surgeon"
  $dir = if ($env:WS_INSTALL_DIR) { $env:WS_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Programs\weight-surgeon" }
  if (-not [Environment]::Is64BitOperatingSystem) { throw "install.ps1: weight-surgeon ships Windows x64 binaries only" }

  if ($env:WS_VERSION) {
    $tag = "v" + $env:WS_VERSION.TrimStart("v")
  } else {
    # Drafts and pre-releases are not "latest": only a published release installs.
    $tag = (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest").tag_name
    if (-not $tag) { throw "install.ps1: no published release found for $repo" }
  }
  $version = $tag.TrimStart("v")
  $name = "weight-surgeon-$version-windows-x64"
  $url = "https://github.com/$repo/releases/download/$tag"

  $tmp = Join-Path ([IO.Path]::GetTempPath()) ("weight-surgeon-" + [Guid]::NewGuid())
  New-Item -ItemType Directory $tmp | Out-Null
  try {
    $zip = Join-Path $tmp "$name.zip"
    Write-Host "downloading $name.zip"
    Invoke-WebRequest "$url/$name.zip" -OutFile $zip -UseBasicParsing
    Invoke-WebRequest "$url/SHA256SUMS" -OutFile (Join-Path $tmp "SHA256SUMS") -UseBasicParsing

    $line = Get-Content (Join-Path $tmp "SHA256SUMS") | Where-Object { ($_ -split "\s+")[1] -in "$name.zip", "*$name.zip" }
    if (-not $line) { throw "install.ps1: $name.zip is not listed in SHA256SUMS" }
    $expected = ($line -split "\s+")[0].ToLowerInvariant()
    $actual = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) { throw "install.ps1: SHA-256 mismatch for $name.zip (expected $expected, got $actual)" }
    Write-Host "SHA-256 verified: $actual"

    Expand-Archive $zip -DestinationPath $tmp
    $src = Join-Path $tmp $name
    New-Item -ItemType Directory -Force (Join-Path $dir "licenses") | Out-Null
    # Not portable.txt: it would keep the app's data next to the executables, while an
    # installed copy keeps it in %LOCALAPPDATA%\weight-surgeon, as the installer does.
    Copy-Item (Join-Path $src "*.exe"), (Join-Path $src "*.txt"), (Join-Path $src "LICENSE"), (Join-Path $src "NOTICE") $dir -Exclude "portable.txt" -Force
    Copy-Item (Join-Path $src "licenses\*") (Join-Path $dir "licenses") -Force
  } finally {
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
  }

  # The user PATH, read and written unexpanded (REG_EXPAND_SZ) so that entries such as
  # %USERPROFILE%\bin stay as they are.
  $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
  try {
    $path = [string]$key.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    if (($path -split ";") -notcontains $dir) {
      $key.SetValue("Path", ((@($path.TrimEnd(";"), $dir) | Where-Object { $_ }) -join ";"), [Microsoft.Win32.RegistryValueKind]::ExpandString)
      # Setting a user variable broadcasts WM_SETTINGCHANGE, so new terminals see the new PATH.
      [Environment]::SetEnvironmentVariable("WEIGHT_SURGEON_INSTALL", "1", "User")
      [Environment]::SetEnvironmentVariable("WEIGHT_SURGEON_INSTALL", $null, "User")
      Write-Host "added $dir to the user PATH (new terminals will see it)"
    }
  } finally {
    $key.Close()
  }
  if (($env:Path -split ";") -notcontains $dir) { $env:Path = $env:Path.TrimEnd(";") + ";" + $dir }

  Write-Host "installed surgeon.exe and surgeon-gui.exe $version in $dir"
  & (Join-Path $dir "surgeon.exe") --version
}
