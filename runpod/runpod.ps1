<#
Train on one RunPod H100 (80 GB) with one command per step.

    .\runpod\runpod.ps1 -Login      paste your keys: RunPod, Weights & Biases, Hugging Face (hidden; stored encrypted for your
                                    Windows user only). Just Enter keeps a key that is already saved.
    .\runpod\runpod.ps1 -Check      H100 prices and availability, and what is running now (free, changes nothing)
    .\runpod\runpod.ps1 -Create     rent the pod (asks first: billing starts here). Tries H100 SXM, then PCIe, then NVL
    .\runpod\runpod.ps1 -Train      upload the code and start training; it then runs without this computer. With -AutoKill the
                                    pod deletes itself after a verified final backup to Hugging Face (the RunPod key is then
                                    also stored on the pod, root only). With -FromHub it continues the run saved on Hugging Face
    .\runpod\runpod.ps1 -Live       live scrolling log: loss, weights, speed, GPU, tests, benchmarks, time and dollars
    .\runpod\runpod.ps1 -Dashboard  the same on one screen that refreshes
    .\runpod\runpod.ps1 -Logs       the raw training log, live
    .\runpod\runpod.ps1 -Update     upload changed code without stopping anything (used from the next stage or restart on)
    .\runpod\runpod.ps1 -Status     progress, hours and dollars used
    .\runpod\runpod.ps1 -Pull       download the checkpoint, samples and logs to runpod_out\
    .\runpod\runpod.ps1 -Watch      -Pull every 3 hours; when training is done, download everything
                                    (add -AutoDestroy to also delete the pod after a verified download)
    .\runpod\runpod.ps1 -Destroy    delete the pod: this is the only thing that stops the billing (a stopped pod still pays for
                                    its disk)
    .\runpod\runpod.ps1 -Ssh        open a shell on the pod

Keys (delete them on these sites when the project is done):
    RunPod           console.runpod.io/user/settings -> API Keys (read and write)
    Weights & Biases wandb.ai/authorize
    Hugging Face     huggingface.co/settings/tokens -> Write token (private checkpoint backups)
The W&B and Hugging Face keys are copied to the pod (root only) by -Train; the RunPod key only with -AutoKill.
#>
param(
    [switch]$Login, [switch]$Check, [switch]$Create, [switch]$Train, [switch]$Status, [switch]$Pull,
    [switch]$Watch, [switch]$AutoDestroy, [switch]$AutoKill, [switch]$FromHub, [switch]$Live, [switch]$Dashboard, [switch]$Logs,
    [switch]$Update, [switch]$Destroy, [switch]$Ssh, [switch]$Yes,
    [double]$BudgetHours = 24, [double]$MaxDollars = 0, [double]$VaeHours = 1.0,
    [int]$Batch = 64, [int]$BatchFine = 16, [double]$HoursFine = -1, [double]$Lr = 1.5e-4, [double]$LrFine = 1e-4, [double]$Focus = 8,
    [string]$Vae = "", [string]$Resume = "", [string[]]$Gpu = @("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe", "NVIDIA H100 NVL"),
    [ValidateSet("SECURE", "COMMUNITY")][string]$Cloud = "SECURE", [string]$Image = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
    [int]$DiskGB = 40, [int]$VolumeGB = 80, [int]$EveryMinutes = 30
)
$ErrorActionPreference = "Stop"
$sys = Join-Path $env:SystemRoot "System32"                   # Windows own tools, whatever else is in PATH
$sshExe, $scpExe, $tarExe = (Join-Path $sys "OpenSSH\ssh.exe"), (Join-Path $sys "OpenSSH\scp.exe"), (Join-Path $sys "tar.exe")
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$dir = Join-Path $env:USERPROFILE ".meloryn"     # not AppData: apps can see their own private copy of that
$stateFile = Join-Path $dir "runpod_pod.json"
$sshKey = Join-Path $dir "runpod_ed25519"
$hosts = Join-Path $dir "runpod_known_hosts"
$Root = Split-Path $PSScriptRoot -Parent                       # the project folder (this script lives in runpod\)
$out = Join-Path $Root "runpod_out"
$api = "https://api.runpod.io/v2"
$home_ = "/workspace/meloryn"                    # on the pod's volume: survives a restart of the pod
New-Item -ItemType Directory -Force $dir | Out-Null

function Protect-Key {                               # Windows ssh refuses a key that other accounts could read
    if (Test-Path $sshKey) {
        $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
        & (Join-Path $sys "icacls.exe") $sshKey /inheritance:r /grant:r "*$($sid):F" | Out-Null
    }
}
function Get-Token([string]$Name = "runpod") {
    $f = Join-Path $dir "$($Name)_token.txt"
    if (-not (Test-Path $f)) { if ($Name -eq "runpod") { throw "No RunPod key saved yet. Run  .\runpod\runpod.ps1 -Login" } else { return "" } }
    $s = Get-Content $f | ConvertTo-SecureString
    [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))
}
function Get-Code($err) { try { [int]$err.Exception.Response.StatusCode } catch { 0 } }
function Invoke-Api([string]$Method, [string]$Path, $Body = $null) {
    $a = @{ Method = $Method; Uri = "$api$Path"; Headers = @{ Authorization = "Bearer $(Get-Token)" }; ContentType = "application/json"; TimeoutSec = 60 }
    if ($Body) { $a.Body = ($Body | ConvertTo-Json -Depth 8) }
    for ($try = 1; ; $try++) {
        try { return Invoke-RestMethod @a }
        catch {
            $code = Get-Code $_
            if ($code -eq 429 -and $try -lt 5) { Start-Sleep (10 * $try); continue }      # rate limit: wait and try again
            $d = if ($_.ErrorDetails.Message) { $_.ErrorDetails.Message } else { $_.Exception.Message }
            $e = [Exception]::new("API $Method $Path failed ($code): $d"); $e.Data["code"] = $code; throw $e
        }
    }
}
function Get-List($r, [string]$Field) { if ($null -eq $r) { @() } elseif ($r.$Field) { @($r.$Field) } elseif ($r.data) { @($r.data) } else { @($r) } }
function Get-Offer {
    $all = Get-List (Invoke-Api GET "/catalog/gpus?include=AVAILABILITY&product=POD") "gpus"
    foreach ($g in $Gpu) {
        $x = @($all | Where-Object { $_.id -eq $g })[0]
        $p = if ($x -and $x.price) { if ($Cloud -eq "SECURE") { $x.price.secure } else { $x.price.community } } else { $null }
        [pscustomobject]@{ Id = $g; Price = $p; Availability = $(if ($x) { $x.availability } else { "not offered" }) }
    }
}
function Get-Pod([string]$Id) { Invoke-Api GET "/pods/$Id" }
function Get-Server {
    if (-not (Test-Path $stateFile)) { throw "No pod on record. Run  .\runpod\runpod.ps1 -Create  (or -Check to see what is running)" }
    $s = Get-Content $stateFile -Raw | ConvertFrom-Json
    if (-not $s.host) {                          # -Create was interrupted before the address was known
        $p = Get-Pod $s.id
        if ($p.ssh -and $p.ssh.direct) { $s.host = $p.ssh.direct.host; $s.port = [int]$p.ssh.direct.port; $s | ConvertTo-Json | Set-Content $stateFile }
    }
    $s
}
function Get-Used($s) { [math]::Max(0.0, ((Get-Date).ToUniversalTime() - [datetime]::Parse($s.created, $null, "AdjustToUniversal,AssumeUniversal")).TotalHours) }
Protect-Key
$sshOpt = @("-i", $sshKey, "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=$hosts", "-o", "ServerAliveInterval=20", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR")
function Invoke-Remote([string]$Cmd, [switch]$Quiet, [string]$InputText = "") {
    $s = Get-Server
    $ErrorActionPreference = "Continue"          # PowerShell 5 turns anything ssh prints to stderr into an error
    for ($try = 1; $try -le 4; $try++) {
        if ($InputText) { $o = $InputText | & $sshExe @sshOpt -p $s.port "root@$($s.host)" $Cmd 2>$null }
        else { $o = & $sshExe -n @sshOpt -p $s.port "root@$($s.host)" $Cmd 2>$null }
        if ($LASTEXITCODE -ne 255) { break }      # 255 = the connection failed, not the command
        if ($try -lt 4) { Start-Sleep 33 }
    }
    if ($LASTEXITCODE -ne 0 -and -not $Quiet) { throw "remote command failed (exit $LASTEXITCODE)" }
    $o
}
function Copy-File([string]$From, [string]$To) {
    $s = Get-Server
    $ErrorActionPreference = "Continue"
    for ($try = 1; $try -le 4; $try++) {
        $msg = $null | & $scpExe -q @sshOpt -P $s.port $From $To 2>&1      # uncaptured output makes Windows scp hang
        if ($LASTEXITCODE -eq 0) { return $true }
        if ($try -lt 4) { Start-Sleep 33 }
    }
    Write-Host "copy failed: $msg"
    $false
}
function Copy-From([string]$Remote, [string]$Local) {
    New-Item -ItemType Directory -Force (Split-Path $Local) | Out-Null
    if (-not (Copy-File "root@$((Get-Server).host):$Remote" "$Local.part")) { Remove-Item "$Local.part" -ErrorAction SilentlyContinue; return $false }
    Move-Item -Force "$Local.part" $Local
    $true
}
function Copy-To([string]$Local, [string]$Remote) { if (-not (Copy-File $Local "root@$((Get-Server).host):$Remote")) { throw "upload of $Local failed" } }
function Receive-Small {
    $ok = Invoke-Remote "cd $home_/runs && cp -f ../run.log . 2>/dev/null; tar czf /workspace/small.tgz vae/vae.pt vae/log.jsonl vae/samples base/log.jsonl base/ema_fp16.pt base/samples base/eval sharp/log.jsonl sharp/ema_fp16.pt sharp/samples sharp/eval run.log system.log backup.log packages.txt 2>/dev/null; test -s /workspace/small.tgz && echo yes" -Quiet
    if ("$ok" -match "yes" -and (Copy-From "/workspace/small.tgz" (Join-Path $out "small.tgz"))) {
        & $tarExe -xzf (Join-Path $out "small.tgz") -C $out
        Remove-Item (Join-Path $out "small.tgz")
    }
}
function Receive-Checkpoint {
    # a hard link keeps this exact file while the trainer replaces latest.pt
    $run = if ((Invoke-Remote "test -f $home_/runs/sharp/latest.pt && echo yes" -Quiet) -match "yes") { "sharp" } else { "base" }
    $h = Invoke-Remote "cd $home_/runs/$run && test -f latest.pt && ln -f latest.pt pull.pt && sha256sum pull.pt | cut -c1-64" -Quiet
    if (-not $h) { Write-Host "no checkpoint yet"; return $false }
    $file = Join-Path $out "$run\latest.pt"
    Write-Host "downloading the checkpoint (~2.9 GB)..."
    if (-not (Copy-From "$home_/runs/$run/pull.pt" $file)) { return $false }
    if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLower() -ne "$h".Trim()) { Write-Host "checksum differs: download again"; return $false }
    Write-Host "checkpoint verified: $file"
    $true
}
function Show-Cost {
    $s = Get-Server; $u = Get-Used $s
    Write-Host ("pod {0} ({1}, {2})  {3:n1} h used of {4}  =  `${5:n2} at `${6}/h" -f $s.name, $s.id, $s.gpu, $u, $s.budget, ($u * $s.price), $s.price)
}
function Remove-Server {
    $s = Get-Server
    try { [void](Invoke-Api DELETE "/pods/$($s.id)") }
    catch { if ($_.Exception.Data["code"] -ne 404) { throw } }
    Start-Sleep 5
    try { $p = Get-Pod $s.id; Write-Host "Still listed as '$($p.status)'. Check again in a minute with  .\runpod\runpod.ps1 -Check" }
    catch {
        if ($_.Exception.Data["code"] -eq 404) { Write-Host "Pod deleted. Billing for it has stopped."; Remove-Item $stateFile }
        else { throw }
    }
}

if ($Login) {
    Write-Host "Paste each key and press Enter (right-click pastes; nothing is shown). Just Enter keeps what is saved or skips."
    $t = Read-Host "1/3  RunPod API key (console.runpod.io/user/settings -> API Keys)" -AsSecureString
    if ($t.Length) { $t | ConvertFrom-SecureString | Set-Content (Join-Path $dir "runpod_token.txt") }
    $w = Read-Host "2/3  Weights & Biases key (wandb.ai/authorize)" -AsSecureString
    if ($w.Length) { $w | ConvertFrom-SecureString | Set-Content (Join-Path $dir "wandb_token.txt") }
    $h = Read-Host "3/3  Hugging Face write token (huggingface.co/settings/tokens)" -AsSecureString
    if ($h.Length) { $h | ConvertFrom-SecureString | Set-Content (Join-Path $dir "hf_token.txt") }
    try { [void](Invoke-Api GET "/pods"); Write-Host "RunPod: works" }
    catch { Write-Host "RunPod key was NOT accepted: $($_.Exception.Message)" }
    if (Get-Token hf) {
        try { $me = Invoke-RestMethod "https://huggingface.co/api/whoami-v2" -Headers @{ Authorization = "Bearer $(Get-Token hf)" } -TimeoutSec 30; Write-Host "Hugging Face: works (account $($me.name), token type $($me.auth.accessToken.role))" }
        catch { Write-Host "Hugging Face token was NOT accepted: $($_.Exception.Message)" }
    }
    if (Get-Token wandb) {
        $pair = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("api:$(Get-Token wandb)"))
        try { $v = Invoke-RestMethod "https://api.wandb.ai/graphql" -Method POST -ContentType "application/json" -Headers @{ Authorization = "Basic $pair" } -Body '{"query":"{viewer{username}}"}' -TimeoutSec 30
              if ($v.data.viewer.username) { Write-Host "Weights & Biases: works (account $($v.data.viewer.username))" } else { Write-Host "Weights & Biases key was NOT accepted" } }
        catch { Write-Host "Weights & Biases key was NOT accepted: $($_.Exception.Message)" }
    }
    Write-Host "Saved (encrypted for this Windows user). You can close this window."
}
elseif ($Check) {
    foreach ($o in Get-Offer) {
        $p = if ($null -ne $o.Price) { "`${0}/h ({1}) -> {2} h = `${3:n2}" -f $o.Price, $Cloud.ToLower(), $BudgetHours, ($BudgetHours * [double]$o.Price) } else { "no price listed" }
        Write-Host ("GPU        {0,-24} {1}   availability {2}" -f $o.Id, $p, $o.Availability)
    }
    $pods = @(Get-List (Invoke-Api GET "/pods") "pods" | Where-Object { $_ -and $_.id })
    if ($pods.Count) { $pods | ForEach-Object { Write-Host "POD        $($_.name) id $($_.id) $($_.status) `$$($_.cost)/h: it is being billed (a stopped pod still pays for its disk)" } }
    else { Write-Host "running    nothing (no billing)" }
}
elseif ($Create) {
    if (Test-Path $stateFile) { throw "A pod is already on record ($((Get-Server).name)). Use -Status, or -Destroy first." }
    $offers = @(Get-Offer | Where-Object { $_.Availability -ne "NONE" -and $_.Availability -ne "not offered" })
    if (-not $offers.Count) { throw "No H100 is available right now ($Cloud cloud). Try again later or with -Cloud COMMUNITY." }
    $top = $offers[0]
    $price = [double]$top.Price
    $b = $BudgetHours
    if ($MaxDollars -gt 0 -and $price -gt 0) { $b = [math]::Min($b, [math]::Floor($MaxDollars / $price * 10) / 10) }
    $end = (Get-Date).AddHours($b)
    Write-Host "Pod: 1x $($top.Id) ($Cloud cloud), image $Image, $VolumeGB GB volume"
    Write-Host ("Price: `${0}/h. Training budget {1} h = `${2:n2}. Ends about {3:ddd d MMM HH:mm}." -f $price, $b, ($b * $price), $end)
    Write-Host "If that H100 is taken, the next one in the list is tried: $(@($offers.Id) -join ', ')."
    Write-Host "Billing starts now and goes on until you run  .\runpod\runpod.ps1 -Destroy  (or the pod deletes itself with -Train -AutoKill)."
    if (-not $Yes -and (Read-Host "Type YES to create it") -ne "YES") { Write-Host "Nothing created."; return }
    if (-not (Test-Path $sshKey)) { cmd /c "ssh-keygen -q -t ed25519 -N `"`" -C meloryn -f `"$sshKey`"" }
    Protect-Key
    $pub = (Get-Content "$sshKey.pub" -Raw).Trim()
    $p = $null
    foreach ($o in $offers) {
        $body = @{ name = "meloryn-train"; image = $Image; gpu = @{ id = $o.Id; count = 1 }; cloud = $Cloud; disk = $DiskGB
                   mounts = @{ persistent = @{ size = $VolumeGB; path = "/workspace" } }; ports = @("22/tcp"); startSsh = $true
                   env = @{ PUBLIC_KEY = $pub; SSH_PUBLIC_KEY = $pub } }
        try { $p = Invoke-Api POST "/pods" $body; $top = $o; break }
        catch {
            $code = $_.Exception.Data["code"]
            if ($code -eq 402) { throw "Not enough balance on the RunPod account: add credit at console.runpod.io/user/billing" }
            if ($code -eq 400) { Write-Host "$($o.Id): none free right now, trying the next"; continue }
            throw
        }
    }
    if (-not $p) { throw "No H100 could be created right now. Nothing is billed. Try again later or with -Cloud COMMUNITY." }
    $st = [ordered]@{ id = $p.id; name = $p.name; gpu = $top.Id; host = ""; port = 0; price = $(if ($p.cost) { [double]$p.cost } else { $price })
                      budget = $b; created = (Get-Date).ToUniversalTime().ToString("o") }
    $st | ConvertTo-Json | Set-Content $stateFile
    Write-Host "created (id $($p.id)); waiting for it to start..."
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep 10
        $x = Get-Pod $p.id
        if ($x.status -in "ERROR", "TERMINATED") { throw "The pod went to $($x.status). Look at it on console.runpod.io, then  .\runpod\runpod.ps1 -Destroy" }
        if ($x.status -eq "RUNNING" -and $x.ssh -and $x.ssh.direct -and $x.ssh.direct.host) { break }
    }
    if (-not ($x.ssh -and $x.ssh.direct -and $x.ssh.direct.host)) { throw "It has no SSH address after 15 minutes. Look at it on console.runpod.io, or run  .\runpod\runpod.ps1 -Destroy" }
    $st.host = $x.ssh.direct.host; $st.port = [int]$x.ssh.direct.port
    if ($x.cost) { $st.price = [double]$x.cost }
    $st | ConvertTo-Json | Set-Content $stateFile
    Remove-Item $hosts -ErrorAction SilentlyContinue
    for ($i = 0; $i -lt 60; $i++) { if ((Invoke-Remote "echo ready" -Quiet) -eq "ready") { break }; Start-Sleep 10 }
    Show-Cost
    Write-Host "Next:  .\runpod\runpod.ps1 -Train -AutoKill   (add -FromHub to continue the run saved on Hugging Face)"
}
elseif ($Train) {
    $s = Get-Server
    $tgz = Join-Path $env:TEMP "meloryn-code.tgz"
    $epoch = [int64]([datetime]::Parse($s.created, $null, "AdjustToUniversal,AssumeUniversal") - [datetime]"1970-01-01").TotalSeconds
    $c = [Globalization.CultureInfo]::InvariantCulture
    $fine = if ($HoursFine -ge 0) { $HoursFine } else { [math]::Round(0.8 * [double]$s.budget, 2) }       # most of the time goes to the fine model
    if ($FromHub) { $fine = [math]::Max(0.5, [double]$s.budget - 1.0) }                                    # the coarse phase is already done
    $envText = "START=$epoch`nBUDGET_H=$(([double]$s.budget).ToString($c))`nPRICE=$(([double]$s.price).ToString($c))`nVAE_H=$($VaeHours.ToString($c))`nBATCH=$Batch`nBATCH_B=$BatchFine`nHOURS_B=$(([double]$fine).ToString($c))`nLR=$($Lr.ToString($c))`nLR_B=$($LrFine.ToString($c))`nFOCUS=$($Focus.ToString($c))`nFROM_HUB=$([int][bool]$FromHub)`nAUTOKILL=$([int][bool]$AutoKill)`n"
    $stage = Join-Path $env:TEMP "meloryn-stage"
    New-Item -ItemType Directory -Force $stage | Out-Null
    [IO.File]::WriteAllText((Join-Path $stage "settings.env"), $envText)
    & $tarExe -czf $tgz -C $Root --exclude "__pycache__" --exclude "runpod.ps1" game wm runpod -C $stage settings.env
    if ($LASTEXITCODE -ne 0) { throw "could not pack the code" }
    $secrets = "# keys for this training run`n"
    if (Get-Token wandb) { $secrets += "export WANDB_API_KEY=$(Get-Token wandb)`n" } else { Write-Host "no W&B key saved: training will not be tracked there" }
    if (Get-Token hf) { $secrets += "export HF_TOKEN=$(Get-Token hf)`n" } else { Write-Host "no Hugging Face token saved: no off-site backups; keep -Watch running" }
    if ($FromHub -and -not (Get-Token hf)) { throw "-FromHub needs a Hugging Face token (.\runpod\runpod.ps1 -Login)" }
    if ($AutoKill) {
        if (-not (Get-Token hf)) { throw "-AutoKill needs a Hugging Face token: without a verified backup the pod must not delete itself" }
        $secrets += "export RUNPOD_TOKEN=$(Get-Token)`n"
    }
    Write-Host "uploading the code..."
    [void](Invoke-Remote "mkdir -p $home_/runs/vae $home_/runs/base")
    Copy-To $tgz "/workspace/code.tgz"
    if ($Vae) { Write-Host "uploading the tokenizer"; Copy-To $Vae "$home_/runs/vae/vae.pt" }
    if ($Resume) { Write-Host "uploading the checkpoint (large)"; Copy-To $Resume "$home_/runs/base/latest.pt" }
    Write-Host "starting..."
    # stop an earlier training loop (its whole process group), unpack, start the loop in its own session so it outlives ssh
    $start = "umask 077; tr -d '\r' > /workspace/secrets.env; cd $home_ && " +
             "if [ -f runs/keep.pid ]; then kill -- -`$(cat runs/keep.pid) 2>/dev/null; sleep 3; rm -f runs/keep.pid; fi; " +
             "tar xzf /workspace/code.tgz && mv -f settings.env runpod/settings.env && sed -i 's/\r`$//' runpod/*.sh runpod/settings.env && rm -f runs/FAILED && " +
             "(setsid nohup bash runpod/keep.sh > /dev/null 2>&1 < /dev/null &) ; sleep 3; test -f runs/keep.pid && echo started"
    $o = Invoke-Remote -InputText $secrets $start
    if ("$o" -notmatch "started") { throw "the training loop did not start: $o" }
    Write-Host "Training started. It no longer needs this computer. Watch it live:  .\runpod\runpod.ps1 -Live"
    if (-not $AutoKill) { Write-Host "Without -AutoKill the pod keeps billing after training: download with -Pull, then -Destroy." }
}
elseif ($Update) {                                # new code without restarting: the next stage or restart uses it
    $tgz = Join-Path $env:TEMP "meloryn-code.tgz"
    & $tarExe -czf $tgz -C $Root --exclude "__pycache__" --exclude "runpod.ps1" game wm runpod
    Copy-To $tgz "/workspace/code.tgz"
    Invoke-Remote "cd $home_ && cp -f runpod/settings.env /tmp/settings.env && tar xzf /workspace/code.tgz && mv -f /tmp/settings.env runpod/settings.env && sed -i 's/\r`$//' runpod/*.sh && echo updated"
}
elseif ($Status) {
    Show-Cost
    Invoke-Remote "cd $home_; if [ -f runs/keep.pid ] && kill -0 `$(cat runs/keep.pid) 2>/dev/null; then echo 'training loop: running'; elif [ -f runs/DONE ]; then echo 'training loop: finished'; else echo 'training loop: NOT RUNNING (start it again with -Train)'; fi; tail -n 14 run.log | cut -c1-230; echo; ls -la --time-style=+%H:%M runs/base runs/sharp 2>/dev/null | grep -v '^total' | awk '{print `$5, `$6, `$7}'; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null" -Quiet
}
elseif ($Pull) { Show-Cost; Receive-Small; [void](Receive-Checkpoint); Write-Host "saved in $out" }
elseif ($Watch) {
    $last = [datetime]::MinValue
    while ($true) {
        try {
            $state = Invoke-Remote "cd $home_/runs; if [ -f DONE ]; then echo DONE; elif [ -f FAILED ]; then echo FAILED; elif [ -f keep.pid ] && kill -0 `$(cat keep.pid) 2>/dev/null; then echo RUNNING; else echo STOPPED; fi" -Quiet
            Show-Cost
            Write-Host "$(Get-Date -Format 'ddd HH:mm')  $state  $(Invoke-Remote "grep -h dyn_eval $home_/run.log | tail -n 1 | cut -c1-200" -Quiet)"
            if ($state -eq "FAILED") { [console]::Beep(800, 800); Write-Host "Training stopped with an error: look at runpod_out\run.log, fix it, run -Train again, or -Destroy."; Receive-Small }
            if ($state -eq "STOPPED") { [console]::Beep(800, 800); Write-Host "The training loop is not running (did the pod restart?). Start it again with  .\runpod\runpod.ps1 -Train  (it resumes)." }
            if ($state -eq "DONE") {
                Receive-Small
                if (Receive-Checkpoint) {
                    if ($AutoDestroy) { Remove-Server } else { Write-Host "Finished and downloaded. Stop the billing now:  .\runpod\runpod.ps1 -Destroy" }
                    return
                }
            }
            elseif (((Get-Date) - $last).TotalHours -ge 3) { Receive-Small; if (Receive-Checkpoint) { $last = Get-Date } }
            $s = Get-Server
            if ((Get-Used $s) -gt [double]$s.budget + 0.5) { [console]::Beep(800, 800); Write-Host "OVER BUDGET: download and destroy the pod now." }
        }
        catch {
            if ($_.Exception.Message -match "remote command failed|255") { Write-Host "$(Get-Date -Format HH:mm)  pod unreachable; if it deleted itself after training, check with  .\runpod\runpod.ps1 -Check" }
            else { Write-Host "$(Get-Date -Format HH:mm)  $_  (trying again)" }
        }
        Start-Sleep (60 * $EveryMinutes)
    }
}
elseif ($Destroy) {
    Show-Cost
    Write-Host "This deletes the pod and everything on it that is not downloaded or backed up. It cannot be undone."
    if (-not $Yes -and (Read-Host "Type DESTROY to continue") -ne "DESTROY") { Write-Host "Nothing destroyed."; return }
    Remove-Server
}
elseif ($Live -or $Logs -or $Dashboard) {
    $s = Get-Server
    [Console]::OutputEncoding = [Text.Encoding]::UTF8
    $off = [TimeZoneInfo]::Local.GetUtcOffset((Get-Date))      # the pod runs on UTC: show this PC's time
    $tz = "TZ=LOC{0}{1:00}:{2:00}" -f $(if ($off.Ticks -ge 0) { "-" } else { "+" }), [math]::Abs($off.Hours), [math]::Abs($off.Minutes)
    $cmd = if ($Live) { "$tz PYTHONIOENCODING=utf-8 python3 -u $home_/runpod/live.py" } elseif ($Dashboard) { "$tz PYTHONIOENCODING=utf-8 python3 $home_/runpod/live.py --dashboard" } else { "tail -n 60 -F $home_/run.log" }
    while ($true) {
        & $sshExe -t @sshOpt -p $s.port "root@$($s.host)" $cmd
        if ($LASTEXITCODE -in 0, 130) { break }
        Write-Host "connection lost, reconnecting in 10 s (training goes on). If the pod has finished it is gone: .\runpod\runpod.ps1 -Check"
        Start-Sleep 10
    }
}
elseif ($Ssh) { $s = Get-Server; & $sshExe -i $sshKey -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$hosts" -p $s.port "root@$($s.host)" }
else { foreach ($l in (Get-Content $PSCommandPath | Select-Object -Skip 1)) { if ($l -eq "#>") { break }; Write-Host $l } }      # no option: show the instructions above
