param(
    [string]$HostName = "your.remote.host",
    [int]$Port = 22,
    [string]$User = "root",
    [string]$RemoteDir = "~/verify-before-act-expanded-core336",
    [string]$ScreenName = "expanded_core336"
)

$ErrorActionPreference = "Stop"

if (-not $env:VBA_REMOTE_PASSWORD) {
    throw "Set VBA_REMOTE_PASSWORD in your PowerShell session; this script will not read or store SSH passwords."
}
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$archive = Join-Path ([System.IO.Path]::GetTempPath()) ("vba-expanded-core336-" + [System.Guid]::NewGuid().ToString("N") + ".tar")

try {
    tar `
        --exclude ".git" `
        --exclude "__pycache__" `
        --exclude "*.pyc" `
        --exclude "paper/latex/main.pdf" `
        -cf $archive `
        -C $repo .

    $sshTarget = "${User}@${HostName}"
    $sshArgs = @("-p", $env:VBA_REMOTE_PASSWORD, "ssh", "-p", "$Port", "-o", "StrictHostKeyChecking=no", $sshTarget)
    $scpArgs = @("-p", $env:VBA_REMOTE_PASSWORD, "scp", "-P", "$Port", "-o", "StrictHostKeyChecking=no")

    & sshpass @sshArgs "mkdir -p '$RemoteDir'"
    & sshpass @scpArgs $archive "${sshTarget}:${RemoteDir}/repo.tar"
    & sshpass @sshArgs "cd '$RemoteDir' && tar -xf repo.tar && rm repo.tar && chmod +x scripts/run_expanded_core336_remote.sh"

    & sshpass @sshArgs "screen -ls; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true"

    Write-Host "Synced repo to $RemoteDir"
    Write-Host "Start remotely without putting API keys in repo or local command history:"
    Write-Host "  ssh -p $Port $sshTarget"
    Write-Host "  cd $RemoteDir"
    Write-Host "  export OPENAI_API_KEY='<paste key interactively>'; export OPENAI_BASE_URL='https://api.openai.com/v1'"
    Write-Host "  screen -dmS $ScreenName bash -lc './scripts/run_expanded_core336_remote.sh'"
    Write-Host "Monitor with: screen -r $ScreenName"
}
finally {
    if (Test-Path $archive) {
        Remove-Item -LiteralPath $archive -Force
    }
}
