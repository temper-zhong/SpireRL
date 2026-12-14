param(
    [Parameter(Mandatory)][string]$Directory,
    [Parameter(Mandatory)][string]$Recipient,
    [string]$CompletionDirectory
)

$ErrorActionPreference = 'Stop'
$directoryPath = (Resolve-Path -LiteralPath $Directory).Path
$repo = Split-Path -Parent (Split-Path -Parent $directoryPath)
$codex = (Get-Command codex -ErrorAction Stop).Source
$runName = Split-Path -Leaf $directoryPath
$milestones = Join-Path $directoryPath 'milestones'
$status = Join-Path $directoryPath 'notifications.json'
$names = @{
    IRONCLAD_A = '铁甲战士 A'; THE_SILENT_A = '静默猎手 A'
    DEFECT_A = '故障机器人 A'; DEFECT_B = '故障机器人 B'
    WATCHER_A = '观者 A'; WATCHER_B = '观者 B'
}

function Read-SharedJson([string]$Path) {
    try {
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $reader = [IO.StreamReader]::new([IO.File]::Open($Path, 'Open', 'Read', $share))
        try { $reader.ReadToEnd() | ConvertFrom-Json }
        finally { $reader.Dispose() }
    } catch [IO.IOException] {
        $null
    }
}

function Write-Json([string]$Path, [hashtable]$Value) {
    $temporary = $Path + '.tmp'
    [IO.File]::WriteAllText($temporary, ($Value | ConvertTo-Json -Depth 5), [Text.UTF8Encoding]::new($false))
    for ($attempt = 1; $attempt -le 10; $attempt++) {
        try {
            [IO.File]::Move($temporary, $Path, $true)
            return
        } catch [IO.IOException] {
            if ($attempt -eq 10) { throw }
            Start-Sleep -Milliseconds 100
        }
    }
}

function Read-GmailEvents([string]$Path) {
    $receipt = $null
    if (Test-Path -LiteralPath $Path) {
        foreach ($line in [IO.File]::ReadLines($Path)) {
            try { $event = $line | ConvertFrom-Json }
            catch { continue }
            $item = $event.item
            if ($item.type -ne 'mcp_tool_call' -or $item.server -ne 'codex_apps' -or
                $item.tool -ne 'gmail.send_email') { continue }
            if ($event.type -eq 'item.completed' -and $item.status -eq 'completed') {
                $data = $item.result.structured_content
                if ($data.id -and $data.label_ids -contains 'SENT') { $receipt = $data.id }
            }
        }
    }
    @{ message_id = $receipt }
}

function Send-TrainingMail([string]$subject, [string]$body, [string]$events, [string]$receiptPath, [hashtable]$details) {
    $details = $details + @{ provider = 'Gmail'; recipient = $Recipient }
    $previous = Read-SharedJson $receiptPath
    if ($previous.phase -in @('sent', 'send_unverified')) { return $previous.phase }
    $delivery = Read-GmailEvents $events
    if ($delivery.message_id) {
        Write-Json $receiptPath ($details + @{
            phase = 'sent'
            message_id = $delivery.message_id; sent_at = [DateTimeOffset]::UtcNow.ToString('o')
        })
        return 'sent'
    }
    # Even a legacy retry or an incomplete event log can represent a delivered email.
    if ((Test-Path -LiteralPath $receiptPath) -or (Test-Path -LiteralPath $events)) {
        Write-Json $receiptPath ($details + @{
            phase = 'send_unverified'; detail = 'Gmail submission has no verified receipt.'
        })
        return 'send_unverified'
    }

    $mail = @{
        to = $Recipient
        subject = $subject
        payload = @{ mime_type = 'text/plain'; charset = 'UTF-8'; body = @{ content = $body } }
        response_fields = @('id', 'label_ids')
    } | ConvertTo-Json -Depth 6 -Compress
    $prompt = @"
The user authorized one Gmail notification to the recipient below for this training report.
Its local completion checks have passed. Use the connected Gmail send-email connector
at most once with the JSON arguments below. Never retry, even on a timeout or missing receipt.
Use no other mail service, open no files,
and take no other actions. Return the Gmail send result or error.
$mail
"@
    # Claim the single attempt before invoking the sender, while holding the run's lock.
    Write-Json $receiptPath ($details + @{ phase = 'submitting' })
    $prompt | & $codex exec --ephemeral --sandbox read-only --json --color never -C $repo - |
        Set-Content -LiteralPath $events -Encoding utf8
    $exit = $LASTEXITCODE
    $delivery = Read-GmailEvents $events
    if ($delivery.message_id) {
        Write-Json $receiptPath ($details + @{
            phase = 'sent'
            message_id = $delivery.message_id; sent_at = [DateTimeOffset]::UtcNow.ToString('o')
        })
        return 'sent'
    }
    Write-Json $receiptPath ($details + @{
        phase = 'send_unverified'; detail = "Gmail receipt unavailable. No retry. Codex exit code: $exit."
    })
    return 'send_unverified'
}

function Send-Milestone($milestone, [string]$number) {
    $events = Join-Path $milestones ($number + '_gmail.events.jsonl')
    $receiptPath = Join-Path $milestones ($number + '_gmail.json')
    $total = 0
    $lines = foreach ($arm in @('IRONCLAD_A', 'THE_SILENT_A', 'DEFECT_A', 'DEFECT_B', 'WATCHER_A', 'WATCHER_B')) {
        $row = $milestone.arms.$arm
        if ($null -eq $row) { continue }
        $total += $row.new_results.attempted
        '{0} 累计 {1:N0} 局。本段新增 {2:N0} 局，通关 {3:N0} 局，截断 {4:N0} 局。' -f
            $names[$arm], $row.counts.attempted, $row.new_results.attempted, $row.new_results.wins, $row.new_results.truncated
    }
    $subject = '《杀戮尖塔》续训第 {0} 个五万局节点 · {1}' -f $milestone.milestone, $runName.Replace('headless_continuous_', '')
    $body = @(
        ('第 {0} 个五万局节点已完成，共 {1} 路。' -f $milestone.milestone, @($lines).Count)
        ''
        $lines
        ''
        ('本段已核对 {0:N0} 条种子及终局记录。' -f $total)
        ('报告目录 ' + $runName)
    ) -join [Environment]::NewLine
    Send-TrainingMail $subject $body $events $receiptPath @{ milestone = $milestone.milestone }
}

function Get-CompletionGroup([string]$run, [int]$size, [int]$goal) {
    $manifest = Read-SharedJson (Join-Path $run 'manifest.json')
    $arms = @($manifest.arms.PSObject.Properties.Name)
    if ($arms.Count -ne $size) { throw "Expected $size arms in $run" }
    foreach ($name in $arms) {
        if ($manifest.final_attempt_targets.$name -ne $goal) { throw "Expected $goal attempts for $name in $run" }
    }
    @{ directory = $run; arms = $arms; goal = $goal }
}

function Get-CompletionRows($group) {
    $summary = Read-SharedJson (Join-Path $group.directory 'summary.json')
    foreach ($name in $group.arms) {
        $done = Read-SharedJson (Join-Path $group.directory "$name/target_complete.json")
        $ready = $false
        if ($done.phase -eq 'complete' -and $done.final_target_attempted -eq $group.goal -and
            $done.attempted -ge $group.goal -and $done.saved_attempted -eq $done.attempted -and $done.checkpoint) {
            $stage = '{0:D6}' -f [int]$done.completed_milestones
            $record = Read-SharedJson (Join-Path $group.directory "$name/$stage/complete.json")
            $ready = ($record.phase -eq 'complete' -and $record.counts.attempted -eq $done.attempted -and
                      $record.checkpoint -eq $done.checkpoint -and $record.update -eq $done.end_updates -and
                      (Test-Path -LiteralPath (Join-Path $group.directory $record.checkpoint) -PathType Leaf))
        }
        $label = if ($names.ContainsKey($name)) { $names[$name] } else { '故障机器人学习率 ' + $name.Replace('lr_', '') }
        $row = if ($ready) { $done } else { $summary.arms.$name }
        @{
            arm = $name; label = $label; ready = $ready; target = $group.goal
            attempted = $row.attempted; wins = $row.wins; truncated = $row.truncated
        }
    }
}

if ($CompletionDirectory) {
    $additional = (Resolve-Path -LiteralPath $CompletionDirectory).Path
    $primary = Get-CompletionGroup $directoryPath 6 1000000
    $secondary = Get-CompletionGroup $additional 3 500000
    $tag = Split-Path -Leaf (Split-Path -Parent $additional)
    $prefix = Join-Path $directoryPath ("completion_" + $tag)
    $receiptPath = $prefix + '_gmail.json'
    $events = $prefix + '_gmail.events.jsonl'
    $lock = [IO.File]::Open(($prefix + '.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    try {
        if ((Read-SharedJson $receiptPath).phase -in @('sent', 'send_unverified')) { return }
        while ($true) {
            $rows = @(Get-CompletionRows $primary) + @(Get-CompletionRows $secondary)
            $finished = @($rows | Where-Object { $_.ready }).Count
            $phase = 'watching'
            if ($finished -eq $rows.Count) {
                $subject = "《杀戮尖塔》九路训练已完成 · $tag"
                $lines = foreach ($row in $rows) {
                    '{0} 累计 {1:N0} 局，通关 {2:N0} 局，截断 {3:N0} 局。' -f
                        $row.label, $row.attempted, $row.wins, $row.truncated
                }
                $body = (@('六路续训各达到 100 万局，三路学习率实验各达到 50 万局。九路的最终检查点都已保存。', '') + $lines) -join [Environment]::NewLine
                $phase = Send-TrainingMail $subject $body $events $receiptPath @{ report = 'joint_completion' }
            }
            Write-Json ($prefix + '.json') @{
                phase = $phase; provider = 'Gmail'; recipient = $Recipient; pid = $PID
                primary = $directoryPath; additional = $additional; finished_arms = $finished; arms = $rows
                updated_at = [DateTimeOffset]::UtcNow.ToString('o')
            }
            if ($phase -in @('sent', 'send_unverified')) { return }
            Start-Sleep -Seconds 120
        }
    } finally {
        $lock.Dispose()
    }
}

$lock = [IO.File]::Open((Join-Path $directoryPath 'notifications.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $next = 1
    $lastSent = 0
    while ($true) {
        $number = '{0:D6}' -f $next
        $receipt = Read-SharedJson (Join-Path $milestones ($number + '_gmail.json'))
        if ($receipt.phase -eq 'sent') { $lastSent = $next; $next++; continue }
        if ($receipt.phase -eq 'send_unverified') { $next++; continue }
        $milestone = Read-SharedJson (Join-Path $milestones ($number + '.json'))
        $phase = 'watching'
        if ($milestone.phase -eq 'complete' -and @($milestone.arms.PSObject.Properties).Count -gt 0) {
            $phase = Send-Milestone $milestone $number
            if ($phase -eq 'sent') { $lastSent = $next }
            $next++
            continue
        }
        if ($phase -eq 'watching' -and (Test-Path -LiteralPath (Join-Path $directoryPath 'stop'))) {
            $phase = 'stopped'
        }
        if ($phase -eq 'watching') {
            $summary = Read-SharedJson (Join-Path $directoryPath 'summary.json')
            if ($summary.phase -eq 'complete' -and $next -gt $summary.completed_milestones) {
                $phase = 'complete'
            }
        }
        Write-Json $status @{
            phase = $phase; provider = 'Gmail'; recipient = $Recipient; last_sent_milestone = $lastSent
            next_milestone = $next; updated_at = [DateTimeOffset]::UtcNow.ToString('o'); pid = $PID
        }
        if ($phase -in @('stopped', 'complete')) { return }
        Start-Sleep -Seconds 30
    }
} finally {
    $lock.Dispose()
}
