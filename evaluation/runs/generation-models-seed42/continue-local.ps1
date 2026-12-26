$ErrorActionPreference = 'Stop'
$run = $PSScriptRoot
Set-Location (Join-Path $run '../../..')
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
$docker = (Get-Command docker.exe).Source
$openRouter = 'https://openrouter.ai/api/v1'
$masks = @(
    '--mask-model-name', 'Qwen', '--mask-model-name', 'Qwen2.5-1.5B-Instruct',
    '--mask-model-name', 'Qwen3-4B-Instruct-2507', '--mask-model-name', 'GPT-5 Nano',
    '--mask-model-name', 'gpt-5-nano', '--mask-model-name', 'Gemini 3 Flash',
    '--mask-model-name', 'gemini-3-flash-preview', '--mask-model-name', 'Gemini',
    '--mask-model-name', 'ChatGPT'
)

function Wait-Model($Container, $Model, $Port) {
    $deadline = (Get-Date).AddHours(24)
    while ((Get-Date) -lt $deadline) {
        $state = & $docker --context desktop-linux inspect --format '{{.State.Status}}' $Container
        if ($LASTEXITCODE -ne 0 -or $state -ne 'running') {
            & $docker --context desktop-linux logs --tail 20 $Container
            throw "$Container is not running"
        }
        try {
            $available = Invoke-RestMethod "http://127.0.0.1:$Port/v1/models" -TimeoutSec 5
            if ($available.data.id -contains $Model) { return }
        } catch {
            Start-Sleep -Seconds 30
        }
    }
    throw "Timed out waiting for $Model"
}

foreach ($candidate in @(
    @{ Slug='qwen15'; Model='Qwen/Qwen2.5-1.5B-Instruct'; Container='urusov-eval-qwen15' },
    @{ Slug='qwen4'; Model='Qwen/Qwen3-4B-Instruct-2507'; Container='urusov-eval-qwen4' }
)) {
    if ($candidate.Slug -eq 'qwen4') {
        $status = & $docker --context desktop-linux wait urusov-eval-qwen4-weights
        if ($LASTEXITCODE -ne 0 -or $status -ne '0') { throw 'Qwen3-4B download failed' }
        & $docker --context desktop-linux run -d --name $candidate.Container --gpus all `
            -p '127.0.0.1:8011:8000' -v 'urusov-eval-hf:/root/.cache/huggingface' `
            vllm/vllm-openai:v0.20.0 --model $candidate.Model --max-model-len 8192 `
            --gpu-memory-utilization 0.73 --enforce-eager
        if ($LASTEXITCODE -ne 0) { throw 'Qwen3-4B container start failed' }
    }
    Write-Output "Waiting for $($candidate.Model)"
    Wait-Model $candidate.Container $candidate.Model 8011
    $env:MAIN_MODEL = $candidate.Model
    $env:BASE_URL = 'http://127.0.0.1:8011/v1'
    $env:API_KEY = 'local'
    $out = Join-Path $run $candidate.Slug
    $responses = Join-Path $out 'responses.jsonl'
    foreach ($limit in @(10, 100)) {
        & $python -m evaluation.collect_generation $responses --dataset "$run/sample.jsonl" `
            --limit $limit --workers 3 --request-options '{\"max_tokens\":2048}'
        if ($LASTEXITCODE -ne 0) { throw "Generation failed for $($candidate.Model)" }
    }
    & $docker --context desktop-linux stop $candidate.Container
    if ($LASTEXITCODE -ne 0) { throw "Could not stop $($candidate.Container)" }
    Remove-Item Env:API_KEY
    $env:BASE_URL = $openRouter
    foreach ($limit in @(10, 100)) {
        & $python -m evaluation.run_evaluation generation "$out/judge" --dataset "$run/sample.jsonl" `
            --responses $responses --require-saved-responses --judge openai/gpt-4.1-mini `
            --limit $limit --concurrency 5 --usage-output "$out/judge/usage.jsonl" @masks
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $($candidate.Model)" }
    }
}

& $python -m evaluation.generation_report "$run/sample.jsonl" `
    "$run/nano/judge" "$run/gemini/judge" "$run/qwen15/judge" "$run/qwen4/judge" |
    Set-Content -Encoding utf8 "$run/comparison.json"
if ($LASTEXITCODE -ne 0) { throw 'Comparison failed' }
