# watch_and_train.ps1
# Polls until data.pickle upload completes on remote, then builds pickle and launches training.

$SSH  = "C:\WINDOWS\System32\OpenSSH\ssh.exe"
$KEY  = "C:\Users\Josep\.ssh\vastai_new_key"
$PORT = "19625"
$IP   = "142.127.68.223"
$RHOST = "root@${IP}"
$EXPECTED_SIZE = (Get-Item "c:\Users\Josep\Documents\GitHub\DiffusionSummer2026\data.pickle").Length
$LOG = "c:\Users\Josep\Documents\GitHub\DiffusionSummer2026\watch_and_train.log"

function Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $LOG -Value $line
}

function SSH-Run($cmd) {
    & $SSH -i $KEY -p $PORT -o StrictHostKeyChecking=no -o ConnectTimeout=15 $RHOST $cmd 2>&1
}

Log "Watcher started. Waiting for data.pickle upload to complete (expected $([math]::Round($EXPECTED_SIZE/1MB,1)) MB)..."

# Poll until remote file size matches local
while ($true) {
    $remoteSize = SSH-Run "stat -c '%s' /root/ocean_ddpm/data.pickle 2>/dev/null || echo 0"
    $remoteSize = [long]($remoteSize -replace '[^0-9]','')
    $pct = if ($EXPECTED_SIZE -gt 0) { [math]::Round(100 * $remoteSize / $EXPECTED_SIZE, 1) } else { 0 }
    Log "Upload progress: $([math]::Round($remoteSize/1MB,1)) / $([math]::Round($EXPECTED_SIZE/1MB,1)) MB ($pct%)"

    if ($remoteSize -ge $EXPECTED_SIZE) {
        Log "Upload complete!"
        break
    }
    Start-Sleep -Seconds 60
}

# Verify pickle is loadable and compute noise_std
Log "Verifying pickle..."
$verify = SSH-Run @"
python3 -W ignore -c "
import pickle, numpy as np
raw = pickle.load(open('/root/ocean_ddpm/data.pickle','rb'))
arr = raw[0]
ocean_mask = ~np.isnan(arr[:,:,0,0])
vals = arr[ocean_mask,:,:].flatten()
vals = vals[~np.isnan(vals)].astype(np.float64)
print('OK mean=%.6f std=%.6f shape=%s' % (vals.mean(), vals.std(), str(arr.shape)))
"
"@
Log "Pickle verify: $verify"

# Launch autoencoder training
Log "Launching autoencoder training..."
SSH-Run "mkdir -p /root/autoencoder_train/checkpoints && cd /root/autoencoder_train && nohup python3 -u train_autoencoder.py --pickle /root/ocean_ddpm/data.pickle --save_dir /root/autoencoder_train/checkpoints --epochs 2000 --batch 32 > /root/autoencoder_train/train.log 2>&1 &"
Log "Autoencoder training launched."

# Give it 5 seconds to start, then verify
Start-Sleep -Seconds 5
$ae_pid = SSH-Run "pgrep -f train_autoencoder.py | head -1"
Log "Autoencoder PID: $ae_pid"

# Launch sequential orchestrator for physics + AtmoDist
Log "Launching sequential orchestrator (physics then AtmoDist)..."
SSH-Run "cd /root/autoencoder_train && chmod +x train_sequential.sh && nohup bash train_sequential.sh > /root/autoencoder_train/train_sequential.log 2>&1 &"
Log "Sequential orchestrator launched."

Log "All jobs started. Monitor with:"
Log "  ssh -i C:\Users\Josep\.ssh\vastai_new_key -p 19625 root@142.127.68.223 'tail -5 /root/autoencoder_train/train.log'"
