param(
    [string[]]$Models = @("gpt-5.2", "gemini-2.5-flash"),
    [string[]]$PromptVariants = @("evidence_integrity", "conservative"),
    [string]$ApiBaseUrl = "https://api.openai.com/v1",
    [int]$Concurrency = 2
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not $env:VBA_API_KEY) {
    $secureKey = Read-Host "Enter VBA_API_KEY (input hidden)" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
    try {
        $env:VBA_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        if ($bstr -ne [IntPtr]::Zero) {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
    }
}

$env:VBA_API_BASE_URL = $ApiBaseUrl

$scriptArgs = @(
    "scripts/evaluate_direct_judge_prompt_sweep.py",
    "--models"
) + $Models + @(
    "--prompt-variants"
) + $PromptVariants + @(
    "--concurrency",
    "$Concurrency"
)

$logPath = Join-Path $repoRoot "outputs\reviewer_followup\direct_judge_prompt_sweep\secure_run.log"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $logPath) | Out-Null

python @scriptArgs 2>&1 | Tee-Object -FilePath $logPath
