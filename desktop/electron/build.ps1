$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    & "$PSScriptRoot\..\build-icon.ps1"
    if(!(Test-Path 'node_modules/electron/dist/electron.exe')){
        npm ci --no-audit --no-fund
        if($LASTEXITCODE){throw "Could not restore Electron"}
        node -p "require('electron')"
        if($LASTEXITCODE){throw "Electron install failed"}
    }
    $compiler="$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    $options=@('/nologo','/target:winexe','/platform:x64','/optimize+','/r:System.Windows.Forms.dll')
    if(Test-Path '..\build\Wizza.ico'){$options+='/win32icon:..\build\Wizza.ico'}
    & $compiler @options '/define:ROOT' '/out:..\..\Wizza Desktop.exe' Launch.cs
    if($LASTEXITCODE){throw 'Root desktop launcher build failed'}
    & $compiler @options '/out:Wizza Desktop.exe' Launch.cs
    if($LASTEXITCODE){throw 'Desktop build failed'}
    & $compiler @options '/define:DEV' '/out:Wizza Dev Preview.exe' Launch.cs
    if($LASTEXITCODE){throw 'Preview build failed'}
}finally{Pop-Location}