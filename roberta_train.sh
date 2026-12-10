#!/usr/bin/env bash
# roberta_train.sh — run roberta.py on a Google Cloud
#
#   ./roberta_train.sh all test      # check setup, create/start VM, upload, install, train, fetch, stop
#   ./roberta_train.sh all full       # same, with the full-run settings
#

# Stop on any error and print the line that failed
set -euo pipefail
set -o errtrace
trap 'echo "Error on line $LINENO: $BASH_COMMAND" >&2' ERR

# VM and GPU settings
VM_NAME="spoiler-train"
MACHINE_TYPE="g2-standard-8"
GPU_NAME="nvidia-l4"
IMAGE_FAMILY="pytorch-2-9-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT="deeplearning-platform-release"
DISK_SIZE="100GB"

# Training script and data files to upload
TRAIN_SCRIPT="roberta.py"
MOVIE_FILE="data/IMDB_reviews.json"
BOOK_FILE="data/goodreads_reviews_spoiler.json.gz"

# Column names in each data file
MOVIE_TEXT_COL="review_text"
MOVIE_LABEL_COL="is_spoiler"
MOVIE_ITEM_COL="movie_id"
BOOK_TEXT_COL="review_sentences"
BOOK_LABEL_COL="has_spoiler"
BOOK_ITEM_COL="book_id"

# Training settings for the quick test run and the full run
TEST_ARGS="--max-per-domain 2000 --epochs 1 --eval-steps 50 --max-len 256"
FULL_ARGS="--max-per-domain 200000 --epochs 3 --eval-steps 2000 --max-len 512"

# Minutes the VM waits after training before shutting down, and the regions to try first
GRACE_MINUTES=20
REGION_PREFERENCE="us-east4 us-east1 us-east5 us-central1 us-south1 us-west1 us-west4 us-west2 us-west3"

# How often and how long to keep retrying when no GPU is available
RETRY_MINUTES=5
MAX_WAIT_HOURS=12
AUTO_MOVE="ask"

# Paths and the saved VM zone
HERE="$(cd "$(dirname "$0")" && pwd)"
ZONE_FILE="$HERE/.gcp_zone"
ZONE=""

# On a failed exit, stop the VM if this run started it so it does not keep billing
VM_UP_BY_US=0
LAUNCHED=0
on_exit() {
  rc=$?
  if [ "$rc" -ne 0 ] && [ "$VM_UP_BY_US" = 0 ] && [ "$LAUNCHED" = 0 ] && [ -n "$ZONE" ] \
     && [ "$(vm_status)" = "RUNNING" ]; then
    echo "VM is still running. Stop it with: $0 stop" >&2
  fi
  if [ "$rc" -ne 0 ] && [ "$VM_UP_BY_US" = 1 ] && [ "$LAUNCHED" = 0 ]; then
    echo "Stopping VM..." >&2
    gcloud compute instances stop "$VM_NAME" --zone="$ZONE" --quiet >/dev/null 2>&1 \
      && echo "VM stopped." >&2 \
      || echo "Could not stop VM. Run: $0 stop" >&2
  fi
}
trap on_exit EXIT

# Print a message, or print an error and exit
log() { echo "$*"; }
die() { echo "Error: $*" >&2; exit 1; }

# Find which zone the VM is in
load_zone() {
  if [ -s "$ZONE_FILE" ]; then ZONE="$(cat "$ZONE_FILE")"; return; fi
  ZONE="$(gcloud compute instances list --filter="name=$VM_NAME" \
          --format="value(zone.basename())" 2>/dev/null | head -n1 || true)"
  if [ -n "$ZONE" ]; then echo "$ZONE" > "$ZONE_FILE"; fi
  [ -n "$ZONE" ] || die "VM not found. Run: $0 create"
}

# Print the VM's status (RUNNING, TERMINATED, or empty if it does not exist)
vm_status() {
  gcloud compute instances list --filter="name=$VM_NAME" --format="value(status)" 2>/dev/null | head -n1 || true
}

# Run a command on the VM over SSH
remote() {
  _rc=0
  gcloud compute ssh "$VM_NAME" --zone="$ZONE" --quiet \
    --command="bash -lc $(printf '%q' "$1")" -- -o ConnectTimeout=20 -o ServerAliveInterval=30 || _rc=$?
  return $_rc
}

# Copy files to or from the VM
to_vm() {
  _rc=0
  gcloud compute scp --zone="$ZONE" --quiet "$@" || _rc=$?
  return $_rc
}

# Check that a data file has the expected columns
check_columns() {
  python3 - "$@" <<'PYEOF'
import sys
try:
    import pandas as pd
except ImportError:
    print("pandas not installed, skipping column check"); sys.exit(0)
path, *cols = sys.argv[1:]
base = path[:-3] if path.endswith(".gz") else path
if base.endswith((".json", ".jsonl")):
    try:
        df = pd.read_json(path, lines=True, nrows=5)
    except ValueError:
        df = pd.read_json(path).head()
else:
    df = pd.read_csv(path, nrows=5)
missing = [c for c in cols if c and c not in df.columns]
if missing:
    print(f"{path}: missing columns {missing}")
    sys.exit(1)
print(f"{path}: columns OK")
PYEOF
}

# Check gcloud, billing, files and columns before spending any money
cmd_preflight() {
  command -v gcloud >/dev/null || die "gcloud not found"
  PROJECT="$(gcloud config get-value project 2>/dev/null)"
  [ -n "$PROJECT" ] || die "No project set. Run: gcloud config set project PROJECT_ID"
  log "Project: $PROJECT"

  billing="$(gcloud billing projects describe "$PROJECT" --format='value(billingEnabled)' 2>/dev/null || true)"
  [ "$billing" = "True" ] || die "Billing not enabled for $PROJECT"
  log "Billing enabled"

  if ! gcloud services list --enabled --filter="config.name=compute.googleapis.com" \
        --format="value(config.name)" 2>/dev/null | grep -q compute; then
    log "Enabling Compute Engine API..."
    gcloud services enable compute.googleapis.com
  fi

  for v in MOVIE_FILE MOVIE_TEXT_COL MOVIE_LABEL_COL; do
    eval "val=\$$v"
    [ "$val" != "CHANGE_ME" ] || die "Set $v in $0"
  done
  for f in "$TRAIN_SCRIPT" "$MOVIE_FILE" "$BOOK_FILE"; do
    [ -f "$HERE/$f" ] || [ -f "$f" ] || die "File not found: $f"
  done
  grep -q -- "--max-per-domain" "$TRAIN_SCRIPT" || die "$TRAIN_SCRIPT is out of date"

  log "Checking columns..."
  check_columns "$MOVIE_FILE" "$MOVIE_TEXT_COL" "$MOVIE_LABEL_COL" "$MOVIE_ITEM_COL" \
    || die "Bad movie column names"
  check_columns "$BOOK_FILE" "$BOOK_TEXT_COL" "$BOOK_LABEL_COL" "$BOOK_ITEM_COL" \
    || die "Bad book column names"
  log "Preflight passed"
}

# List US zones that offer the GPU, preferred regions first
us_zones_in_order() {
  all="$(gcloud compute accelerator-types list --filter="name=$GPU_NAME" \
         --format="value(zone.basename())" | grep '^us-' | sort -u || true)"
  [ -n "$all" ] || die "No US zones have $GPU_NAME"
  ordered=""
  for r in $REGION_PREFERENCE; do
    for z in $all; do case "$z" in "$r"-*) ordered="$ordered $z";; esac; done
  done
  for z in $all; do case " $ordered " in *" $z "*) ;; *) ordered="$ordered $z";; esac; done
  echo $ordered
}

# Check whether an error means the zone is out of GPUs
is_stockout() { echo "$1" | grep -qiE "exhausted|unavailable|stockout|does not have enough resources"; }

# Start the clock for how long to keep retrying
deadline_init() { DEADLINE=$(( $(date +%s) + MAX_WAIT_HOURS * 3600 )); }

# Wait before retrying, or give up once the deadline passes
wait_or_give_up() {
  if [ $(( $(date +%s) + RETRY_MINUTES * 60 )) -gt "$DEADLINE" ]; then
    die "No GPU found after $MAX_WAIT_HOURS hours"
  fi
  log "$1 Retrying in $RETRY_MINUTES min."
  sleep $(( RETRY_MINUTES * 60 ))
}

# Create the VM in the first US zone with a free GPU, retrying until one is found
cmd_create() {
  st="$(vm_status)"
  if [ -n "$st" ]; then
    load_zone; log "VM already exists in $ZONE ($st)"; return 0
  fi
  zones="$(us_zones_in_order)"
  deadline_init
  round=1
  while :; do
  log "Round $round: searching for $GPU_NAME..."
  all_quota=1
  for z in $zones; do
    log "Trying $z..."
    if out="$(gcloud compute instances create "$VM_NAME" \
                --zone="$z" --machine-type="$MACHINE_TYPE" \
                --image-family="$IMAGE_FAMILY" --image-project="$IMAGE_PROJECT" \
                --boot-disk-size="$DISK_SIZE" --maintenance-policy=TERMINATE \
                --metadata="install-nvidia-driver=True" 2>&1)"; then
      echo "$z" > "$ZONE_FILE"; ZONE="$z"; VM_UP_BY_US=1
      log "Created VM in $z"
      return 0
    fi
    if echo "$out" | grep -qi "quota"; then
      log "$z: no quota"
    elif is_stockout "$out"; then
      log "$z: no capacity"; all_quota=0
    else
      echo "$out" | tail -n 8
      die "VM creation failed"
    fi
  done
  if [ "$all_quota" = 1 ]; then
    die "No $GPU_NAME quota in any US zone"
  fi
  wait_or_give_up "No GPU available."
  round=$((round + 1))
  done
}

# Start a stopped VM, waiting or moving zones if its zone has no GPU
cmd_start() {
  load_zone
  st="$(vm_status)"
  case "$st" in
    RUNNING) log "VM already running" ;;
    TERMINATED|STOPPED|SUSPENDED)
      log "Starting VM..."
      if out="$(gcloud compute instances start "$VM_NAME" --zone="$ZONE" 2>&1)"; then
        VM_UP_BY_US=1
      elif is_stockout "$out"; then
        log "No GPU available in $ZONE"
        choice="$AUTO_MOVE"
        if [ "$choice" = "ask" ]; then
          echo "m = move to another zone (deletes this VM)"
          echo "w = wait for $ZONE"
          printf 'Move or wait? [m/w] '
          read -r ans || ans=""
          case "$ans" in m|M) choice="yes" ;; *) choice="no" ;; esac
        fi
        if [ "$choice" = "yes" ]; then
          log "Deleting VM..."
          gcloud compute instances delete "$VM_NAME" --zone="$ZONE" --quiet
          rm -f "$ZONE_FILE"; ZONE=""
          cmd_create
        else
          deadline_init
          while :; do
            wait_or_give_up "$ZONE still has no GPU."
            log "Starting VM..."
            if out="$(gcloud compute instances start "$VM_NAME" --zone="$ZONE" 2>&1)"; then
              VM_UP_BY_US=1; break
            elif ! is_stockout "$out"; then
              echo "$out" | tail -n 15; die "Could not start VM"
            fi
          done
        fi
      else
        echo "$out" | tail -n 15
        die "Could not start VM"
      fi
      ;;
    "") die "VM not found. Run: $0 create" ;;
    *) log "VM status: $st" ;;
  esac
}

# Stop the VM
cmd_stop() {
  load_zone
  log "Stopping VM..."
  gcloud compute instances stop "$VM_NAME" --zone="$ZONE"
  log "VM stopped"
}

# Delete the VM and its disk after confirming
cmd_delete() {
  load_zone
  printf 'Delete VM and disk? [y/N] '
  read -r ans; [ "$ans" = "y" ] || [ "$ans" = "Y" ] || { log "Cancelled"; return 0; }
  gcloud compute instances delete "$VM_NAME" --zone="$ZONE" --quiet
  rm -f "$ZONE_FILE"; log "VM deleted"
}

# Show the VM's name, zone, status and machine type
cmd_status() {
  gcloud compute instances list --filter="name=$VM_NAME" \
    --format="table(name,zone.basename(),status,machineType.basename())"
}

# Wait until the VM accepts SSH and its GPU driver is loaded
wait_ready() {
  load_zone
  log "Waiting for SSH..."
  for i in $(seq 1 30); do
    if remote "true" >/dev/null 2>&1; then break; fi
    if [ "$i" -eq 30 ]; then die "SSH timed out"; fi
    sleep 10
  done
  log "Waiting for GPU..."
  for i in $(seq 1 40); do
    if remote "nvidia-smi >/dev/null 2>&1"; then log "GPU ready"; return 0; fi
    if [ "$i" -eq 40 ]; then die "GPU driver not found"; fi
    sleep 15
  done
}

# Upload a file unless the VM already has a copy of the same size
upload_if_needed() {
  f="$1"; name="$(basename "$f")"
  local_size="$(wc -c < "$f" | tr -d ' ')"
  remote_size="$(remote "wc -c < ~/$(printf '%q' "$name") 2>/dev/null || echo 0" 2>/dev/null | tr -d ' \r' | tail -n1 || true)"
  if [ "$local_size" = "$remote_size" ]; then
    log "$name already uploaded"
  else
    log "Uploading $name..."
    to_vm "$f" "$VM_NAME:~/"
  fi
}

# Upload the training script and both data files
cmd_upload() {
  load_zone
  log "Uploading files..."
  to_vm "$TRAIN_SCRIPT" "$VM_NAME:~/"
  upload_if_needed "$MOVIE_FILE"
  upload_if_needed "$BOOK_FILE"
}

# Install the Python packages training needs on the VM
cmd_setup() {
  load_zone
  log "Installing packages..."
  remote '
    if [ -f ~/.setup_done ]; then
      echo "already set up"
    else
      set -e
      PY=""
      for p in python python3 /opt/conda/bin/python3 /opt/conda/bin/python; do
        if command -v "$p" >/dev/null 2>&1 && "$p" -c "import torch" 2>/dev/null; then PY="$(command -v "$p")"; break; fi
      done
      if [ -z "$PY" ]; then echo "no python with torch found"; false; fi
      echo "$PY" > ~/.train_python
      PKGS="transformers datasets scikit-learn pandas accelerate"
      "$PY" -m pip install -q $PKGS || "$PY" -m pip install -q --break-system-packages $PKGS
      touch ~/.setup_done
    fi
    PY="$(cat ~/.train_python)"
    for m in torchaudio torchvision; do
      if ! "$PY" -c "import $m" >/dev/null 2>&1 && "$PY" -m pip show "$m" >/dev/null 2>&1; then
        echo "removing $m"
        sudo "$PY" -m pip uninstall -y -q "$m" --break-system-packages 2>/dev/null || sudo "$PY" -m pip uninstall -y -q "$m"
        "$PY" -m pip uninstall -y -q "$m" 2>/dev/null || true
      fi
    done
    "$PY" -c "import torch; from transformers import Trainer, AutoModelForSequenceClassification; print(\"imports OK\")"
  '
}

# Build the training command's arguments for test or full mode
train_args() {
  case "$1" in
    test) extra="$TEST_ARGS" ;;
    full) extra="$FULL_ARGS" ;;
    *) die "mode must be test or full" ;;
  esac
  args="--movie-file $(basename "$MOVIE_FILE") --movie-text-col $MOVIE_TEXT_COL --movie-label-col $MOVIE_LABEL_COL"
  if [ -n "$MOVIE_ITEM_COL" ]; then args="$args --movie-item-col $MOVIE_ITEM_COL"; fi
  args="$args --book-file $(basename "$BOOK_FILE") --book-text-col $BOOK_TEXT_COL --book-label-col $BOOK_LABEL_COL"
  if [ -n "$BOOK_ITEM_COL" ]; then args="$args --book-item-col $BOOK_ITEM_COL"; fi
  echo "$args $extra --out runs/$1"
}

# Launch training on the VM in the background, stream the log, then fetch results
cmd_run() {
  mode="${1:-}"; [ -n "$mode" ] || die "usage: $0 run test|full"
  load_zone
  if remote '[ -f ~/train.pid ] && [ ! -f ~/train.exit ] && kill -0 "$(cat ~/train.pid)" 2>/dev/null' >/dev/null 2>&1; then
    die "Training already running. Use: $0 logs"
  fi

  args="$(train_args "$mode")"
  hf_line=""
  if [ -n "${HF_TOKEN:-}" ]; then
    hf_line="export HF_TOKEN=$(printf '%q' "$HF_TOKEN")"
  fi
  wrapper="$(mktemp)"
  chmod 600 "$wrapper"
  cat > "$wrapper" <<EOF
#!/usr/bin/env bash
cd ~
$hf_line
PY="\$(cat ~/.train_python)"
rm -f train.exit train.pid
echo "=== started \$(date) — mode: $mode ===" > train.log
"\$PY" $(basename "$TRAIN_SCRIPT") $args >> train.log 2>&1 &
echo \$! > train.pid
wait \$!
code=\$?
echo \$code > train.exit
echo "=== finished \$(date), exit code \$code ===" >> train.log
sleep $((GRACE_MINUTES * 60))
sudo shutdown -h now
EOF
  to_vm "$wrapper" "$VM_NAME:~/run_train.sh"; rm -f "$wrapper"

  log "Starting training ($mode)..."
  remote 'chmod +x ~/run_train.sh; rm -f ~/train.pid ~/train.exit; setsid nohup ~/run_train.sh >/dev/null 2>&1 < /dev/null & sleep 3; [ -f ~/train.pid ]' \
    || die "Training did not start"
  LAUNCHED=1
  cmd_logs
  finish "$mode"
}

# Stream the training log from the VM
cmd_logs() {
  load_zone
  log "Streaming log (Ctrl-C to detach)..."
  remote 'tail -n +1 -f --pid="$(cat ~/train.pid)" ~/train.log' || true
}

# After training, fetch results on success or the log on failure, then stop the VM
finish() {
  code="$(remote 'cat ~/train.exit 2>/dev/null || echo running' 2>/dev/null | tr -d ' \r' | tail -n1 || true)"
  case "$code" in
    0) log "Training finished"; cmd_fetch "$1"; cmd_stop ;;
    running) log "Training still running. Reattach with: $0 logs" ;;
    *) log "Training failed (exit code $code)"
       mkdir -p "$HERE/runs/$1"; to_vm "$VM_NAME:~/train.log" "$HERE/runs/$1/" || true
       cmd_stop; die "See runs/$1/train.log" ;;
  esac
}

# Download the trained model and log into runs/<mode>/
cmd_fetch() {
  mode="${1:-}"; [ -n "$mode" ] || die "usage: $0 fetch test|full"
  load_zone
  started_here=0
  if [ "$(vm_status)" != "RUNNING" ]; then cmd_start; wait_ready; started_here=1; fi
  mkdir -p "$HERE/runs/$mode"
  log "Downloading results..."
  to_vm --recurse "$VM_NAME:~/runs/$mode/final" "$HERE/runs/$mode/"
  to_vm "$VM_NAME:~/train.log" "$HERE/runs/$mode/"
  log "Saved to runs/$mode/"
  if [ "$started_here" -eq 1 ]; then cmd_stop; fi
  return 0
}

# Run every step: preflight, create or start, upload, setup, train
cmd_all() {
  mode="${1:-}"; [ -n "$mode" ] || die "usage: $0 all test|full"
  cmd_preflight
  if [ -z "$(vm_status)" ]; then cmd_create; else cmd_start; fi
  wait_ready
  cmd_upload
  cmd_setup
  cmd_run "$mode"
}

# Run the command given on the command line
cd "$HERE"
case "${1:-}" in
  preflight) cmd_preflight ;;
  create)    cmd_preflight; cmd_create ;;
  start)     cmd_start ;;
  stop)      cmd_stop ;;
  upload)    cmd_upload ;;
  setup)     wait_ready; cmd_setup ;;
  run)       [ -n "${2:-}" ] || die "usage: $0 run test|full"
             cmd_start; wait_ready; cmd_upload; cmd_setup; cmd_run "$2" ;;
  logs)      cmd_logs ;;
  fetch)     cmd_fetch "${2:-}" ;;
  ssh)       load_zone; gcloud compute ssh "$VM_NAME" --zone="$ZONE" ;;
  status)    cmd_status ;;
  delete)    cmd_delete ;;
  all)       cmd_all "${2:-}" ;;
  *) sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
