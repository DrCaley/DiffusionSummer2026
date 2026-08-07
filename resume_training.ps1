
# resume_training.ps1
# Waits 1 hour, then checks remote training status and resumes any stopped jobs.

$SSH    = "C:\WINDOWS\System32\OpenSSH\ssh.exe"
$SCP    = "C:\WINDOWS\System32\OpenSSH\scp.exe"
$KEY    = "C:\Users\Josep\.ssh\vastai_new_key"
$IP     = "74.48.140.178"
$PORT   = "29628"
$RHOST  = "root@${IP}"
$DIR    = "/root/autoencoder_train"
$PICKLE = "/root/ocean_ddpm/data.pickle"
$LOG    = "C:\Users\Josep\Documents\GitHub\DiffusionSummer2026\resume_training.log"

function Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $LOG -Value $line
}

function SSH-Run($cmd) {
    & $SSH -i $KEY -p $PORT -o StrictHostKeyChecking=no -o ConnectTimeout=15 $RHOST $cmd 2>&1
}

# ── Wait 1 hour ───────────────────────────────────────────────────────────────
Log "Sleeping 1 hour before checking training status..."
Start-Sleep -Seconds 3600

# ── Test connectivity (retry up to 10 times, 30s apart) ───────────────────────
Log "Attempting SSH connection..."
$connected = $false
for ($i = 1; $i -le 10; $i++) {
    $result = SSH-Run "echo ok" 2>&1
    if ($result -match "ok") {
        $connected = $true
        Log "SSH connection successful."
        break
    }
    Log "Attempt $i failed ($result). Retrying in 30s..."
    Start-Sleep -Seconds 30
}

if (-not $connected) {
    Log "ERROR: Could not connect after 10 attempts. Check Vast.ai console for new IP/port."
    exit 1
}

# ── Read all log tails ────────────────────────────────────────────────────────
Log "=== AE LOG (last 5) ==="
SSH-Run "tail -5 $DIR/train.log 2>/dev/null || echo NO_AE_LOG" | ForEach-Object { Log $_ }

Log "=== SEQUENTIAL LOG ==="
SSH-Run "cat $DIR/train_sequential.log 2>/dev/null || echo NO_SEQ_LOG" | ForEach-Object { Log $_ }

Log "=== PHYSICS LOG (last 5) ==="
SSH-Run "tail -5 $DIR/train_physics.log 2>/dev/null || echo NO_PHYSICS_LOG" | ForEach-Object { Log $_ }

Log "=== ATMODIST LOG (last 5) ==="
SSH-Run "tail -5 $DIR/train_atmodist.log 2>/dev/null || echo NO_ATMODIST_LOG" | ForEach-Object { Log $_ }

# ── Check running processes ───────────────────────────────────────────────────
$ae_running      = (SSH-Run "pgrep -f train_autoencoder.py  | head -1") -match '\d+'
$seq_running     = (SSH-Run "pgrep -f train_sequential.sh   | head -1") -match '\d+'
$physics_running = (SSH-Run "pgrep -f train_physics_informed.py | head -1") -match '\d+'
$atm_running     = (SSH-Run "pgrep -f train_atmodist.py     | head -1") -match '\d+'

Log "AE running:      $ae_running"
Log "Seq running:     $seq_running"
Log "Physics running: $physics_running"
Log "AtmoDist running:$atm_running"

# ── Check completion markers in logs ─────────────────────────────────────────
$ae_done      = (SSH-Run "grep -c 'Training complete\|Early stopping' $DIR/train.log 2>/dev/null || echo 0") -match '^[1-9]'
$physics_done = (SSH-Run "grep -c 'Training complete\|Early stopping' $DIR/train_physics.log 2>/dev/null || echo 0") -match '^[1-9]'
$atm_done     = (SSH-Run "grep -c 'Training complete\|Early stopping' $DIR/train_atmodist.log 2>/dev/null || echo 0") -match '^[1-9]'

Log "AE done:      $ae_done"
Log "Physics done: $physics_done"
Log "AtmoDist done:$atm_done"

# ── Resume logic ──────────────────────────────────────────────────────────────

# Case 1: AE still running but sequential orchestrator died — restart it
if ($ae_running -and -not $seq_running -and -not $physics_running) {
    Log "AE running but orchestrator dead — restarting sequential orchestrator..."
    SSH-Run "cd $DIR && nohup bash train_sequential.sh > train_sequential.log 2>&1 &"
    Log "Orchestrator restarted."
}

# Case 2: AE done, sequential died, physics not started — start physics directly
if ($ae_done -and -not $seq_running -and -not $physics_running -and -not $physics_done) {
    Log "AE done, physics not started — launching physics training..."
    SSH-Run "cd $DIR && nohup python3 -u train_physics_informed.py --pickle $PICKLE --schedule linear --epochs 2000 --batch 32 --patience 50 --save_dir $DIR/checkpoints_physics > $DIR/train_physics.log 2>&1 &"
    Log "Physics training launched."
}

# Case 3: Physics done, AtmoDist not started and not running
if ($physics_done -and -not $atm_running -and -not $atm_done) {
    Log "Physics done, AtmoDist not started — launching AtmoDist training..."
    SSH-Run "cd $DIR && nohup python3 -u train_atmodist.py --pickle $PICKLE --epochs 1000 --batch 64 --patience 50 --save_dir $DIR/checkpoints_atmodist > $DIR/train_atmodist.log 2>&1 &"
    Log "AtmoDist training launched."
}

# Case 4: Everything already done
if ($ae_done -and $physics_done -and $atm_done) {
    Log "All three models finished training. Nothing to resume."
}

# Case 5: Everything still running fine
if (($ae_running -or $seq_running -or $physics_running -or $atm_running) -and -not ($ae_done -and $physics_done -and $atm_done)) {
    Log "Jobs still running normally. No intervention needed."
}

Log "Done. Check resume_training.log for full output."
